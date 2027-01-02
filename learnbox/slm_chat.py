"""자체 언어 모델(SLM)의 대화: 대화 틀(chat template) · 지도 미세 조정(SFT) · 대화 답변.

외부 AI·웹 검색·RAG 없이 동작한다. 대화 틀 (특수 토큰은 learnbox.bpe.CHAT_SPECIALS):
    <|system|>시스템 메시지<|end|><|user|>질문<|end|><|assistant|>답변<|end|> ...
SFT는 답변(assistant) 부분과 그 뒤 <|end|>만 손실에 넣는다(사용자 말과 시스템 메시지는 가린다).

SFT 데이터(모두 자체 제작, 외부 모델 없음):
- chat.jsonl: build-chat의 정체성 대화(규칙 기반) + qa.jsonl이 있으면 그 Q&A
- sft.jsonl: 사용자가 직접 쓰거나 고친 대화 ({"messages":[{"role","content"}...], "system"?})
- 문서 기반 규칙 합성: 제목 → "…에 대해 알려 줘" / 첫 문단 요약 질문 (use_docs)
기존 지식 망각 방지: 사전 학습 데이터(train.bin)를 replay_ratio 비율로 섞어 복습한다.
"""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from . import slm

SYS, USER, ASSIST, END = "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"
SFT_DEFAULTS = {"epochs": 3.0, "lr": 1e-4, "batch_size": 8, "grad_accum": 2, "replay_ratio": 0.2,
                "train_layers": 0, "val_ratio": 0.05, "use_chat": True, "use_sft": True, "use_docs": True,
                "docs_limit": 3000, "early_stop_patience": 3}
FOLLOWUPS = ["더 자세히 알려 줘.", "그다음 내용은?", "조금 더 설명해 줄래?"]
TEMPLATES = ["{t}에 대해 알려 줘.", "{t}이(가) 뭐야?", "{t}에 대해 설명해 줄래?", "{t} 내용을 간단히 정리해 줘."]


def _noop(*a, **k):
    return None


# ---------------------------------------------------------------------------
# 대화 틀
# ---------------------------------------------------------------------------
def encode_dialog(tok, messages: list[dict], system: str | None = None, for_generation: bool = False,
                  max_len: int | None = None) -> tuple[list[int], list[int]]:
    """대화 -> (토큰, 손실 대상). 대상은 답변 토큰과 그 뒤 <|end|>만, 나머지는 -100.
    for_generation=True면 마지막에 <|assistant|>를 붙여 답변을 이어 쓰게 한다."""
    sid, uid, aid, eid = (tok.token_to_id(t) for t in (SYS, USER, ASSIST, END))
    ids, tgt = [], []

    def add(tokens, learn):
        ids.extend(tokens)
        tgt.extend(tokens if learn else [-100] * len(tokens))

    if system:
        add([sid] + tok.encode(system) + [eid], False)
    for m in messages:
        role, text = m.get("role"), str(m.get("content") or "")
        if role == "user":
            add([uid] + tok.encode(text) + [eid], False)
        elif role == "assistant":
            add([aid], False)
            add(tok.encode(text) + [eid], True)
    if for_generation:
        add([aid], False)
    if max_len and len(ids) > max_len:
        ids, tgt = ids[-max_len:], tgt[-max_len:]
    # 다음 토큰 예측: 입력 ids[:-1], 정답 tgt[1:]
    return ids, tgt


def fit_history(tok, messages: list[dict], system: str | None, budget: int) -> list[dict]:
    """대화 문맥 자동 압축: 토큰 예산을 넘으면 오래된 턴부터 뺀다 (마지막 사용자 말은 남김)."""
    msgs = list(messages)
    while len(msgs) > 1:
        ids, _ = encode_dialog(tok, msgs, system, for_generation=True)
        if len(ids) <= budget:
            break
        msgs = msgs[2:] if len(msgs) > 2 and msgs[0]["role"] == "user" else msgs[1:]
    return msgs


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def load_sft_file(path) -> list[dict]:
    from .chat import load_dialogs
    return load_dialogs(path, limit=200000)


def doc_dialogs(docs, limit: int = 3000, seed: int = 0) -> list[dict]:
    """문서 -> 규칙 기반 합성 대화 (제목 질문 → 첫 문단). docs: [{"title","text"}]."""
    rnd = random.Random(seed)
    out = []
    for d in docs:
        title = re.sub(r"\s+", " ", str(d.get("title") or "")).strip()
        text = slm.clean_text(d.get("text") or "")
        if not title or len(title) > 60 or len(text) < 80 or title.startswith(("http", "file:")):
            continue
        paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 40]
        if not paras:
            continue
        ans = paras[0][:600]
        if len(paras[0]) > 600:
            cut = ans.rfind(".")
            ans = ans[:cut + 1] if cut > 200 else ans
        q = rnd.choice(TEMPLATES).format(t=title)
        out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}],
                    "system": None, "source": "docs"})
        if len(paras) > 1 and len(out) < limit:          # 이어지는 질문: 다음 문단으로 다중 턴 대화
            more = paras[1][:600]
            out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans},
                                     {"role": "user", "content": rnd.choice(FOLLOWUPS)},
                                     {"role": "assistant", "content": more}], "system": None, "source": "docs"})
        if len(out) >= limit:
            break
    return out


def quality_filter(dialogs: list[dict]) -> tuple[list[dict], dict]:
    """합성·수집 대화 품질 검사: 빈 답변·너무 짧거나 긴 답변·질문 복사·깨진 글자·중복 제거."""
    seen, out = set(), []
    st = {"input": len(dialogs), "empty": 0, "broken": 0, "echo": 0, "duplicate": 0}
    for d in dialogs:
        msgs = d.get("messages") or []
        ans = " ".join(m["content"] for m in msgs if m.get("role") == "assistant").strip()
        q = " ".join(m["content"] for m in msgs if m.get("role") == "user").strip()
        if len(ans) < 2:
            st["empty"] += 1
            continue
        if "\ufffd" in ans or "\ufffd" in q:
            st["broken"] += 1
            continue
        if ans == q:
            st["echo"] += 1
            continue
        key = (q, ans[:200])
        if key in seen:
            st["duplicate"] += 1
            continue
        seen.add(key)
        out.append(d)
    st["kept"] = len(out)
    return out, st


# ---------------------------------------------------------------------------
# SFT
# ---------------------------------------------------------------------------
def _pad_batch(rows, pad_id, torch, dev):
    L = max(len(r[0]) for r in rows) - 1
    x = torch.full((len(rows), L), pad_id, dtype=torch.long)
    y = torch.full((len(rows), L), -100, dtype=torch.long)
    for i, (ids, tgt) in enumerate(rows):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        y[i, :n] = torch.tensor(tgt[1:])
    return x.to(dev), y.to(dev)


def _sft_loss(model, rows, B, pad_id, torch, dev, amp_dtype):
    from . import accel
    if not rows:
        return None
    was = model.training
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), B):
            x, y = _pad_batch(rows[i:i + B], pad_id, torch, dev)
            with accel.autocast(dev, amp_dtype):
                loss = model(x, y)[1]
            lv = float(loss.float().cpu())
            if math.isfinite(lv):
                tot, n = tot + lv, n + 1
            accel.step_end(dev)
    model.train(was)
    return tot / n if n else None


def train_sft(base_dir, dialogs: list[dict], out_dir, *, system: str | None = None, epochs: float = 3.0,
              lr: float = 1e-4, batch_size: int = 8, grad_accum: int = 2, replay_ratio: float = 0.2,
              train_layers: int = 0, val_ratio: float = 0.05, early_stop_patience: int = 3,
              device: str | None = None, threads: int | None = None, max_seconds: float | None = None,
              seed: int = 0, progress=_noop, check_cancel=_noop) -> dict:
    """자체 SLM 전체 가중치 미세 조정(SFT). train_layers>0이면 위쪽 N개 층(+출력 정규화)만 학습(선택적 레이어 학습).
    replay_ratio: 단계마다 사전 학습 데이터 배치를 이 비율로 섞어 기존 지식을 복습한다(망각 방지)."""
    import numpy as np
    import torch
    from . import accel

    base = Path(base_dir)
    st = slm.load_weights(base)
    tok = slm.load_tokenizer(base / "tokenizer.json")
    base_info = json.loads((base / "info.json").read_text(encoding="utf-8")) if (base / "info.json").is_file() else {}
    model = slm.build_model(st["arch"])
    model.load_state_dict(st["model"])
    notes = []
    if model.arch["vocab_size"] < tok.get_vocab_size():           # 예전 토크나이저: 대화 특수 토큰 자리를 늘린다
        notes.append(f"대화 특수 토큰을 위해 어휘를 {model.arch['vocab_size']:,} → {tok.get_vocab_size():,}개로 늘렸습니다.")
        model.resize_vocab(tok.get_vocab_size())
    T = model.arch["seq_len"]
    rows = []
    for d in dialogs:
        ids, tgt = encode_dialog(tok, d["messages"], d.get("system") or system, max_len=T + 1)
        if len(ids) >= 3 and any(t != -100 for t in tgt[1:]):
            rows.append((ids, tgt))
    if len(rows) < 2:
        raise ValueError("대화 학습 데이터가 너무 적습니다. [대화] 탭에서 대화 데이터를 만들거나 sft.jsonl을 쓰세요.")
    rnd = random.Random(seed)
    rnd.shuffle(rows)
    n_val = max(1, int(len(rows) * val_ratio))
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    if threads:
        torch.set_num_threads(max(1, int(threads)))
    dev_name, dev, dev_note = accel.pick(device)
    if dev_note:
        notes.append(dev_note)
    amp_dtype, use_scaler, prec = slm._precision(dev_name, dev)
    model = model.to(dev)
    L = model.arch["n_layer"]
    if train_layers and 0 < int(train_layers) < L:                 # 선택적 레이어 학습
        for p in model.parameters():
            p.requires_grad = False
        for b in model.blocks[L - int(train_layers):]:
            for p in b.parameters():
                p.requires_grad = True
        for p in model.norm.parameters():
            p.requires_grad = True
        notes.append(f"위쪽 {int(train_layers)}개 층만 학습했습니다 (나머지 고정).")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.05},
                             {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
                            lr=float(lr), betas=(0.9, 0.95))
    scaler = accel.make_scaler(dev, use_scaler)
    pad_id = tok.token_to_id("<pad>")
    B, accum = max(1, int(batch_size)), max(1, int(grad_accum))
    steps_per_epoch = max(1, math.ceil(len(train_rows) / (B * accum)))
    total = max(1, int(math.ceil(float(epochs) * steps_per_epoch)))
    warmup = max(1, total // 20)
    replay = None
    dd = base_info.get("data_dir")
    if replay_ratio and dd and (Path(dd) / "train.bin").is_file():
        replay = np.memmap(Path(dd) / "train.bin", dtype=np.uint16, mode="r")
        if len(replay) <= T + 1:
            replay = None
    if replay_ratio and replay is None:
        notes.append("사전 학습 데이터(train.bin)를 찾지 못해 복습 없이 학습했습니다.")
    gen = random.Random(seed)
    mon = slm.TrainMonitor(early_stop_patience)
    loss_before = _sft_loss(model, val_rows, B, pad_id, torch, dev, amp_dtype)
    mon.on_eval(0, loss_before, model)
    eval_every = max(1, steps_per_epoch // 2)
    progress(0.0, f"대화 학습(SFT) 시작: 대화 {len(train_rows):,}개 · {total:,}단계 · {dev_name} · {prec}")
    t0, step, order, oi = time.time(), 0, list(range(len(train_rows))), 0
    rnd.shuffle(order)
    history, stop_reason, recent = [], None, []
    model.train()
    while step < total:
        check_cancel()
        cur = lr * min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total)))
        for g in opt.param_groups:
            g["lr"] = cur
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = []
            for _ in range(B):
                if oi >= len(order):
                    rnd.shuffle(order)
                    oi = 0
                batch.append(train_rows[order[oi]])
                oi += 1
            x, y = _pad_batch(batch, pad_id, torch, dev)
            with accel.autocast(dev, amp_dtype):
                loss = model(x, y)[1]
            if replay is not None and gen.random() < replay_ratio:     # 기존 지식 복습
                rx, ry = slm._batch(replay, max(1, B // 2), T, gen, torch, dev)
                with accel.autocast(dev, amp_dtype):
                    loss = loss + 0.5 * model(rx, ry)[1]
            scaler.scale(loss / accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        lv = float(loss.detach().float().cpu())
        if mon.check_loss(lv) or use_scaler:
            scaler.step(opt)
        scaler.update()
        accel.step_end(dev)
        step += 1
        recent = (recent + [lv])[-20:]
        if step % 5 == 0 or step == total:
            progress(step / total, f"SFT {step:,}/{total:,}단계 · loss {sum(recent) / len(recent):.3f}")
        if step % eval_every == 0 and step < total:
            vl = _sft_loss(model, val_rows, B, pad_id, torch, dev, amp_dtype)
            history.append({"step": step, "val_loss": vl})
            if mon.on_eval(step, vl, model):
                stop_reason = f"검증 손실이 {mon.patience}번 연속 나아지지 않아 멈춤 (Early Stopping)"
                break
        if max_seconds and time.time() - t0 >= float(max_seconds):
            stop_reason = "최대 학습 시간에 도달"
            break
    final = _sft_loss(model, val_rows, B, pad_id, torch, dev, amp_dtype)
    mon.on_eval(step, final, model)
    if mon.best_state is not None and mon.best_step != step:
        model.load_state_dict(mon.best_state)
        notes.append(f"검증 손실이 가장 낮았던 {mon.best_step:,}단계 가중치를 저장했습니다.")
    if stop_reason:
        notes.append(stop_reason)
    if mon.nan_steps:
        notes.append(f"NaN/Inf 손실로 {mon.nan_steps}단계를 건너뛰었습니다.")
    notes += mon.notes
    for p in model.parameters():
        p.requires_grad = True
    out = Path(out_dir)
    hashes = slm.save_model(model, out)
    tok.save(out / "tokenizer.json")
    model.eval()
    samples = []
    for q in ("안녕하세요", "너는 누구야?", "오늘 뭐 배울까?"):
        r = chat_reply(model, tok, [{"role": "user", "content": q}], system, slm.GenConfig(max_new=60, temperature=0.7))
        samples.append({"prompt": q, "text": r["answer"]})
    info = {**{k: base_info.get(k) for k in ("preset", "tokens", "vocab_size", "data_dir")},
            "kind": "slm", "stage": "sft", "parent": base.name, "parent_path": str(base),
            "arch": dict(model.arch), "params": slm.count_params(model.arch), "device": dev_name, "precision": prec,
            "steps": step, "total_steps": total, "epochs": float(epochs), "lr": float(lr), "batch_size": B,
            "grad_accum": accum, "dialogs": {"train": len(train_rows), "val": len(val_rows)},
            "replay_ratio": float(replay_ratio) if replay is not None else 0.0, "train_layers": int(train_layers or 0),
            "val_loss_before": loss_before, "val_loss": mon.best_val, "val_loss_last": final,
            "val_ppl": slm._ppl(mon.best_val), "best_step": mon.best_step, "history": history,
            "seconds": round(time.time() - t0, 1), "notes": notes, "sha256": hashes, "samples": samples,
            "system": system, "init": {**(base_info.get("init") or {}), "sft_from": base.name},
            "created_at": datetime.now().isoformat(timespec="seconds")}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(1.0, f"대화 학습 완료 · 검증 loss {_r(loss_before)} → {_r(mon.best_val)}")
    return info


def _r(v):
    return None if v is None else round(v, 3)


# ---------------------------------------------------------------------------
# 대화 답변
# ---------------------------------------------------------------------------
def _prompt(model, tok, messages, system, cfg):
    budget = max(16, model.arch["seq_len"] - min(cfg.max_new, model.arch["seq_len"] // 2))
    msgs = fit_history(tok, messages, system, budget)
    ids, _ = encode_dialog(tok, msgs, system, for_generation=True)
    return ids[-budget:], len(msgs) < len(messages)


def chat_reply(model, tok, messages: list[dict], system: str | None = None, cfg=None) -> dict:
    cfg = cfg or slm.GenConfig()
    ids, trimmed = _prompt(model, tok, messages, system, cfg)
    stop = [tok.token_to_id(t) for t in (END, USER, SYS)]
    r = slm.generate_text(model, tok, ids, cfg, stop_token_ids=stop, draft=getattr(cfg, "draft", None))
    return {"answer": r["text"].strip(), "stats": r["stats"], "trimmed": trimmed}


def chat_stream(model, tok, messages: list[dict], system: str | None = None, cfg=None):
    """(조각, 상태) 생성기. 마지막 상태에 통계."""
    cfg = cfg or slm.GenConfig()
    ids, trimmed = _prompt(model, tok, messages, system, cfg)
    stop = [tok.token_to_id(t) for t in (END, USER, SYS)]
    for piece, st in slm.generate_stream(model, tok, ids, cfg, stop_token_ids=stop, draft=getattr(cfg, "draft", None)):
        if st.get("done"):
            st = {**st, "trimmed": trimmed}
        yield piece, st
