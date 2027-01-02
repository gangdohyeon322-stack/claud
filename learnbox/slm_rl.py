"""자체 언어 모델 선호도 학습(DPO)과 검증 가능한 보상 강화학습(RLVR). 실험 기능.

- DPO: (질문, 좋은 답, 나쁜 답) 쌍으로 좋은 답의 확률을 기준 모델보다 더 올린다.
  쌍은 규칙 기반 수학·논리 문제(정답 풀이 vs 오답)와 datasets/preference.jsonl(직접 쓴 쌍)에서 온다.
- RLVR(GRPO 방식): 문제마다 답을 k개 뽑아 자동 채점(정답 1, 형식만 맞으면 0.1)하고, 그룹 평균보다 나은 답의
  확률을 올린다. 기준 모델과 멀어지지 않게 KL 벌점을 둔다.
외부 AI·보상 모델 없이 정답을 규칙으로 확인한다. 실제로 좋아지는지는 평가(slm_eval)로 확인해야 한다.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

from . import slm, slm_chat, slm_tasks

DPO_DEFAULTS = {"pairs": 2000, "epochs": 1.0, "lr": 5e-6, "beta": 0.1, "batch_size": 8}
RLVR_DEFAULTS = {"steps": 200, "tasks_per_step": 4, "samples": 4, "lr": 5e-6, "kl": 0.02, "max_new": 48}


def _noop(*a, **k):
    return None


def _load(base_dir):
    base = Path(base_dir)
    st = slm.load_weights(base)
    tok = slm.load_tokenizer(base / "tokenizer.json")
    model = slm.build_model(st["arch"])
    model.load_state_dict(st["model"])
    if model.arch["vocab_size"] < tok.get_vocab_size():
        model.resize_vocab(tok.get_vocab_size())
    info = json.loads((base / "info.json").read_text(encoding="utf-8")) if (base / "info.json").is_file() else {}
    return model, tok, info


def _seq_logprob(model, ids_list, tgt_list, pad_id, torch, dev):
    """배치의 각 줄: 답변 토큰(tgt != -100) 로그확률 합."""
    L = max(len(x) for x in ids_list) - 1
    x = torch.full((len(ids_list), L), pad_id, dtype=torch.long)
    y = torch.full((len(ids_list), L), -100, dtype=torch.long)
    for i, (ids, tgt) in enumerate(zip(ids_list, tgt_list)):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        y[i, :n] = torch.tensor(tgt[1:])
    x, y = x.to(dev), y.to(dev)
    lp = torch.log_softmax(model(x)[0].float(), -1)
    mask = (y != -100)
    g = lp.gather(2, y.clamp_min(0)[..., None])[..., 0] * mask
    return g.sum(1), mask.sum(1)


def load_pairs_file(path) -> list[dict]:
    out = []
    if not path or not Path(path).is_file():
        return out
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and isinstance(r.get("prompt"), str) and isinstance(r.get("chosen"), str) \
                and isinstance(r.get("rejected"), str) and r["chosen"].strip() and r["rejected"].strip():
            out.append({"prompt": [{"role": "user", "content": r["prompt"]}], "chosen": r["chosen"],
                        "rejected": r["rejected"]})
    return out


def _save(model, tok, out_dir, info):
    out = Path(out_dir)
    info["sha256"] = slm.save_model(model, out)
    tok.save(out / "tokenizer.json")
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def train_dpo(base_dir, out_dir, pairs: list[dict] | None = None, *, n_pairs: int = 2000, epochs: float = 1.0,
              lr: float = 5e-6, beta: float = 0.1, batch_size: int = 8, system: str | None = None,
              device: str | None = None, seed: int = 0, progress=_noop, check_cancel=_noop) -> dict:
    import torch
    from . import accel

    model, tok, base_info = _load(base_dir)
    pairs = list(pairs or []) + slm_tasks.preference_pairs(n_pairs, seed)
    T = model.arch["seq_len"]
    rows = []
    for p in pairs:
        c = slm_chat.encode_dialog(tok, p["prompt"] + [{"role": "assistant", "content": p["chosen"]}], system, max_len=T + 1)
        r = slm_chat.encode_dialog(tok, p["prompt"] + [{"role": "assistant", "content": p["rejected"]}], system, max_len=T + 1)
        if any(t != -100 for t in c[1][1:]) and any(t != -100 for t in r[1][1:]):
            rows.append((c, r))
    if len(rows) < 4:
        raise ValueError("선호도 쌍이 너무 적습니다.")
    rnd = random.Random(seed)
    rnd.shuffle(rows)
    n_val = max(2, len(rows) // 20)
    val, train = rows[:n_val], rows[n_val:]
    dev_name, dev, note = accel.pick(device)
    amp_dtype, use_scaler, prec = slm._precision(dev_name, dev)
    model = model.to(dev)
    ref = copy.deepcopy(model).eval()                # 기준 모델 (고정)
    for p in ref.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.0)
    pad = tok.token_to_id("<pad>")
    B = max(1, int(batch_size))
    total = max(1, int(math.ceil(len(train) * float(epochs) / B)))

    def batch_loss(batch, with_grad=True):
        ids = [b[0][0] for b in batch] + [b[1][0] for b in batch]
        tgt = [b[0][1] for b in batch] + [b[1][1] for b in batch]
        with accel.autocast(dev, amp_dtype):
            lp, _ = _seq_logprob(model, ids, tgt, pad, torch, dev)
            with torch.no_grad():
                rlp, _ = _seq_logprob(ref, ids, tgt, pad, torch, dev)
        n = len(batch)
        margin = beta * ((lp[:n] - rlp[:n]) - (lp[n:] - rlp[n:]))
        loss = -torch.nn.functional.logsigmoid(margin).mean()
        return loss, float((lp[:n] > lp[n:]).float().mean())

    def evaluate():
        model.eval()
        accs = []
        with torch.no_grad():
            for i in range(0, len(val), B):
                accs.append(batch_loss(val[i:i + B])[1])
        model.train()
        return sum(accs) / len(accs)

    acc_before = evaluate()
    progress(0.0, f"DPO 시작: 쌍 {len(train):,}개 · {total:,}단계 · 선호 정확도 {acc_before:.2f}")
    t0, oi, recent = time.time(), 0, []
    model.train()
    for step in range(1, total + 1):
        check_cancel()
        batch = [train[(oi + i) % len(train)] for i in range(B)]
        oi += B
        loss, _ = batch_loss(batch)
        opt.zero_grad(set_to_none=True)
        if math.isfinite(float(loss.detach())):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        accel.step_end(dev)
        recent = (recent + [float(loss.detach())])[-20:]
        if step % 5 == 0 or step == total:
            progress(step / total, f"DPO {step}/{total}단계 · loss {sum(recent) / len(recent):.4f}")
    acc_after = evaluate()
    model.eval()
    info = {**{k: base_info.get(k) for k in ("preset", "data_dir", "vocab_size", "system")}, "kind": "slm",
            "stage": "dpo", "parent": Path(base_dir).name, "parent_path": str(base_dir), "arch": dict(model.arch),
            "params": slm.count_params(model.arch), "device": dev_name, "precision": prec, "steps": total,
            "lr": float(lr), "beta": float(beta), "pairs": {"train": len(train), "val": len(val)},
            "pref_acc_before": round(acc_before, 4), "pref_acc_after": round(acc_after, 4),
            "seconds": round(time.time() - t0, 1), "notes": ([note] if note else []) + ["실험 기능: 평가로 효과를 확인하세요."],
            "init": {**(base_info.get("init") or {}), "dpo_from": Path(base_dir).name},
            "created_at": datetime.now().isoformat(timespec="seconds")}
    progress(1.0, f"DPO 완료 · 선호 정확도 {acc_before:.2f} → {acc_after:.2f}")
    return _save(model, tok, out_dir, info)


def reward(task: dict, text: str) -> float:
    """검증 가능한 보상: 정답 1.0, 정답은 아니지만 '답:' 형식 0.1, 그 밖 0."""
    if slm_tasks.check(task, text):
        return 1.0
    return 0.1 if "답" in text and ":" in text else 0.0


def task_accuracy(model, tok, tasks: list[dict], system=None, max_new: int = 48) -> float:
    ok = 0
    cfg = slm.GenConfig(temperature=0, max_new=max_new, repetition_penalty=1.0)
    stop = [tok.token_to_id(t) for t in (slm_chat.END, slm_chat.USER)]
    for t in tasks:
        ids, _ = slm_chat.encode_dialog(tok, [{"role": "user", "content": t["question"]}], system, for_generation=True)
        ok += slm_tasks.check(t, slm.generate_text(model, tok, ids, cfg, stop_token_ids=stop)["text"])
    return ok / max(1, len(tasks))


def train_rlvr(base_dir, out_dir, *, steps: int = 200, tasks_per_step: int = 4, samples: int = 4, lr: float = 5e-6,
               kl: float = 0.02, max_new: int = 48, system: str | None = None, device: str | None = None,
               seed: int = 0, max_seconds: float | None = None, progress=_noop, check_cancel=_noop) -> dict:
    import torch
    from . import accel

    model, tok, base_info = _load(base_dir)
    dev_name, dev, note = accel.pick(device)
    model = model.to(dev)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.0)
    pad = tok.token_to_id("<pad>")
    stop = [tok.token_to_id(t) for t in (slm_chat.END, slm_chat.USER)]
    eval_tasks = slm_tasks.make_tasks(40, seed + 999)
    acc_before = task_accuracy(model, tok, eval_tasks, system, max_new)
    progress(0.0, f"RLVR 시작: 정답률 {acc_before:.2f} · {steps}단계")
    t0, rewards, done = time.time(), [], 0
    for step in range(1, int(steps) + 1):
        check_cancel()
        tasks = slm_tasks.make_tasks(tasks_per_step, seed + step * 31)
        ids_l, tgt_l, adv_l = [], [], []
        model.eval()
        for ti, t in enumerate(tasks):
            prompt, _ = slm_chat.encode_dialog(tok, [{"role": "user", "content": t["question"]}], system,
                                               for_generation=True)
            group = []
            for k in range(int(samples)):
                cfg = slm.GenConfig(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0, max_new=max_new,
                                    seed=seed * 7 + step * 1000 + ti * 10 + k)
                out = slm.generate_text(model, tok, prompt, cfg, stop_token_ids=stop)["text"]
                ans_ids = tok.encode(out) + [tok.token_to_id(slm_chat.END)]
                group.append((ans_ids, reward(t, out)))
            rs = [g[1] for g in group]
            mean = sum(rs) / len(rs)
            std = (sum((r - mean) ** 2 for r in rs) / len(rs)) ** 0.5
            rewards.extend(rs)
            if std < 1e-6:                              # 모두 같은 보상이면 배울 것이 없다
                continue
            for ans_ids, r in group:
                ids = (prompt + ans_ids)[-(model.arch["seq_len"] + 1):]
                n_ans = min(len(ans_ids), len(ids) - 1)
                tgt = [-100] * (len(ids) - n_ans) + ids[len(ids) - n_ans:]
                ids_l.append(ids)
                tgt_l.append(tgt)
                adv_l.append((r - mean) / (std + 1e-6))
        model.train()
        if ids_l:
            lp, cnt = _seq_logprob(model, ids_l, tgt_l, pad, torch, dev)
            with torch.no_grad():
                rlp, _ = _seq_logprob(ref, ids_l, tgt_l, pad, torch, dev)
            adv = torch.tensor(adv_l, device=dev)
            n = cnt.clamp_min(1).float()
            loss = -(adv * lp / n).mean() + kl * ((lp - rlp) / n).mean()
            opt.zero_grad(set_to_none=True)
            if math.isfinite(float(loss.detach())):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                done += 1
        accel.step_end(dev)
        if step % 5 == 0 or step == steps:
            recent = rewards[-tasks_per_step * samples * 5:]
            progress(step / steps, f"RLVR {step}/{steps}단계 · 평균 보상 {sum(recent) / max(1, len(recent)):.3f}")
        if max_seconds and time.time() - t0 >= float(max_seconds):
            break
    model.eval()
    acc_after = task_accuracy(model, tok, eval_tasks, system, max_new)
    info = {**{k: base_info.get(k) for k in ("preset", "data_dir", "vocab_size", "system")}, "kind": "slm",
            "stage": "rlvr", "parent": Path(base_dir).name, "parent_path": str(base_dir), "arch": dict(model.arch),
            "params": slm.count_params(model.arch), "device": dev_name, "steps": step, "updates": done,
            "lr": float(lr), "kl": float(kl), "samples": int(samples), "task_acc_before": round(acc_before, 4),
            "task_acc_after": round(acc_after, 4), "mean_reward": round(sum(rewards) / max(1, len(rewards)), 4),
            "seconds": round(time.time() - t0, 1),
            "notes": ([note] if note else []) + ["실험 기능: 정답률이 오르지 않으면 SFT에 수학·논리 합성 데이터를 먼저 넣으세요."],
            "init": {**(base_info.get("init") or {}), "rlvr_from": Path(base_dir).name},
            "created_at": datetime.now().isoformat(timespec="seconds")}
    progress(1.0, f"RLVR 완료 · 정답률 {acc_before:.2f} → {acc_after:.2f}")
    return _save(model, tok, out_dir, info)
