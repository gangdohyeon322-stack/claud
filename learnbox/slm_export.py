"""자체 언어 모델 내보내기: ONNX · FP16/BF16 · INT8/INT4 가중치 양자화 · 모델 카드 · ZIP · 독립 실행 코드.

결과는 모델 폴더의 export/ 아래에 만들고, 전체를 export.zip으로 묶는다.
- model.onnx: KV 캐시 없는 전체 문맥 forward (입력 input_ids → logits). onnxruntime이 있으면 결과를 PyTorch와 비교.
- model.fp16.pt / model.bf16.pt: 절반 정밀도 가중치.
- model.q8.pt / model.q4.pt: 가중치만 양자화 (채널·그룹별 스케일). 불러올 때 다시 실수로 바꾼다. 양자화 전후 손실을 비교.
- INT8 추론(CPU): load_int8()이 torch 동적 양자화(Linear → qint8)로 바꾼다.
- MODEL_CARD.md: 구조·학습 이력·평가·독립성 기록.
- standalone/: learnbox 없이 실행하는 코드 (bpe.py · slm.py · slm_chat.py 사본 + run.py).
"""
from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

from . import slm

FORMATS = ("onnx", "fp16", "bf16", "q8", "q4", "card", "standalone")


def _noop(*a, **k):
    return None


# ---------------------------------------------------------------------------
# 양자화
# ---------------------------------------------------------------------------
def quantize_state(sd: dict, bits: int = 8, group: int = 64) -> dict:
    """2차원 가중치를 bits(8 또는 4) 정수 + 스케일로. int4는 두 값을 한 바이트에 담는다."""
    import torch
    out = {}
    qmax = 127 if bits == 8 else 7
    for k, v in sd.items():
        if k == "head.weight":                       # emb와 공유 (불러올 때 다시 묶음)
            continue
        if v.dim() != 2 or v.numel() < 256:
            out[k] = {"raw": v.float().clone()}
            continue
        w = v.float()
        rows, cols = w.shape
        g = group if cols % group == 0 else cols
        wg = w.reshape(rows, cols // g, g)
        scale = (wg.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-8)
        q = torch.clamp(torch.round(wg / scale), -qmax - 1, qmax).to(torch.int8)
        if bits == 4:
            u = (q.reshape(-1) + 8).to(torch.uint8)
            if u.numel() % 2:
                u = torch.cat([u, torch.zeros(1, dtype=torch.uint8)])
            q = (u[0::2] | (u[1::2] << 4)).contiguous()
        out[k] = {"q": q, "scale": scale.half(), "shape": [rows, cols], "group": g, "bits": bits}
    return out


def dequantize_state(qsd: dict) -> dict:
    import torch
    sd = {}
    for k, v in qsd.items():
        if "raw" in v:
            sd[k] = v["raw"]
            continue
        rows, cols = v["shape"]
        g = v["group"]
        q = v["q"]
        if v["bits"] == 4:
            lo, hi = (q & 0x0F).to(torch.int16) - 8, (q >> 4).to(torch.int16) - 8
            q = torch.stack([lo, hi], 1).reshape(-1)[: rows * cols]
        w = q.float().reshape(rows, cols // g, g) * v["scale"].float()
        sd[k] = w.reshape(rows, cols)
    if "emb.weight" in sd:
        sd["head.weight"] = sd["emb.weight"]
    return sd


def load_quantized(path):
    """model.q8.pt / model.q4.pt -> (model, arch)."""
    import torch
    st = torch.load(path, map_location="cpu", weights_only=False)
    model = slm.build_model(st["arch"])
    model.load_state_dict(dequantize_state(st["q"]))
    return model.eval()


def load_int8(model_dir):
    """CPU INT8 추론용 모델 (Linear를 동적 양자화). 반환 (model, tok)."""
    import torch
    model, tok = slm.load(model_dir)
    import copy
    m = copy.deepcopy(model).cpu().eval()
    try:
        qd = torch.ao.quantization.quantize_dynamic
    except AttributeError:
        qd = torch.quantization.quantize_dynamic
    return qd(m, {torch.nn.Linear}, dtype=torch.qint8), tok


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------
def export_onnx(model, path: Path, seq_len: int) -> dict:
    import torch

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, idx):
            return self.m(idx)[0]

    w = Wrap(model.cpu().eval())
    x = torch.randint(0, model.arch["vocab_size"], (1, min(16, seq_len)))
    res = {"file": path.name, "verified": None, "error": None}
    try:
        torch.onnx.export(w, (x,), str(path), input_names=["input_ids"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
                          opset_version=17, dynamo=False)
    except TypeError:
        torch.onnx.export(w, (x,), str(path), input_names=["input_ids"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
                          opset_version=17)
    except Exception as e:                            # onnx 패키지가 없거나 변환 실패
        res["error"] = f"{type(e).__name__}: {e}"[:300]
        path.unlink(missing_ok=True)
        return res
    try:
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"input_ids": x.numpy()})[0]
        with torch.no_grad():
            want = w(x).numpy()
        res["max_diff"] = float(np.abs(got - want).max())
        res["verified"] = res["max_diff"] < 1e-3
    except ImportError:
        pass
    except Exception as e:
        res["error"] = f"검증 실패: {type(e).__name__}: {e}"[:300]
    return res


# ---------------------------------------------------------------------------
# 모델 카드 · 독립 실행 코드
# ---------------------------------------------------------------------------
def model_card(name: str, info: dict, ev: dict | None) -> str:
    a = info.get("arch") or {}
    lines = [f"# {name}", "", "LearnBox 자체 언어 모델 (처음부터 학습, 외부 사전 학습 가중치·토크나이저 없음).", "",
             "## 구조", "",
             "- Decoder-only Transformer · RoPE · RMSNorm · SwiGLU · GQA · Weight Tying"
             + (" · QK Norm" if a.get("qk_norm") else "") + (f" · Sliding Window {a['window']}" if a.get("window") else ""),
             f"- 레이어 {a.get('n_layer')} · 은닉 {a.get('d_model')} · 헤드 {a.get('n_head')} (KV {a.get('n_kv_head')}) · "
             f"문맥 {a.get('seq_len')} · 어휘 {a.get('vocab_size')}",
             f"- 파라미터 {info.get('params'):,}" if info.get("params") else "- 파라미터 -", "",
             "## 학습", "",
             f"- 단계: {info.get('stage') or 'pretrain'} (부모: {info.get('parent') or '없음'})",
             f"- 장치·정밀도: {info.get('device')} · {info.get('precision') or '-'}",
             f"- 학습 단계 수: {info.get('steps')}",
             f"- 검증 손실: {info.get('val_loss_before')} → {info.get('val_loss')}",
             f"- 테스트 손실: {info.get('test_loss')}", ""]
    if info.get("tokens"):
        t = info["tokens"]
        lines += [f"- 토큰 (학습/검증/테스트): {t.get('train')} / {t.get('val')} / {t.get('test')}", ""]
    if ev:
        lines += ["## 평가", ""] + [f"- {k}: {ev.get(k)}" for k in
                                     ("test_ppl", "math_acc", "logic_acc", "format_follow", "identity",
                                      "hangul_ratio", "repeat_rate", "memorization_rate", "tokens_per_sec",
                                      "pii_found") if k in ev] + [""]
    init = info.get("init") or {}
    lines += ["## 독립성 기록", "", f"- 무작위 초기화: {init.get('random_init')} · 시드 {init.get('seed')}",
              f"- 외부 가중치 사용: {init.get('external_weights', False)} · 외부 토크나이저 사용: "
              f"{init.get('external_tokenizer', False)}",
              f"- SHA-256: `{(info.get('sha256') or {}).get('model.pt', '-')}`", "",
              "## 한계", "", "소형 모델이라 사실과 다른 내용을 만들 수 있습니다. 중요한 내용은 확인하세요.", "",
              f"_만든 시각: {datetime.now().isoformat(timespec='seconds')}_", ""]
    return "\n".join(lines)


RUN_PY = '''"""LearnBox 자체 언어 모델 독립 실행 (필요: pip install torch numpy).

  python run.py "시작 문장"          # 이어 쓰기
  python run.py --chat               # 대화 (대화 학습한 모델)
  python run.py --chat --int8        # CPU INT8 추론
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from learnbox_slm import slm, slm_chat  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("prompt", nargs="?", default="")
p.add_argument("--chat", action="store_true")
p.add_argument("--int8", action="store_true")
p.add_argument("--temperature", type=float, default=0.7)
p.add_argument("--max-new", type=int, default=200)
a = p.parse_args()
model, tok = slm.load(HERE / "model")
if a.int8:
    import torch
    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
cfg = slm.GenConfig(temperature=a.temperature, max_new=a.max_new)
if not a.chat:
    print(a.prompt + slm.generate_text(model, tok, a.prompt, cfg)["text"])
    sys.exit(0)
hist = []
while True:
    try:
        q = input("나: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if q in ("", "q", "quit", "exit"):
        break
    hist.append({"role": "user", "content": q})
    print("AI: ", end="", flush=True)
    parts = []
    for piece, st in slm_chat.chat_stream(model, tok, hist, None, cfg):
        print(piece, end="", flush=True)
        parts.append(piece)
    print()
    hist.append({"role": "assistant", "content": "".join(parts)})
'''


def _standalone(model_dir: Path, out: Path) -> None:
    pkg = out / "learnbox_slm"
    pkg.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parent
    for f in ("bpe.py", "slm.py", "slm_chat.py", "accel.py", "chat.py"):
        shutil.copy2(src / f, pkg / f)
    (pkg / "__init__.py").write_text('"""LearnBox SLM 독립 실행 패키지 (learnbox에서 복사)."""\n', encoding="utf-8")
    (out / "run.py").write_text(RUN_PY, encoding="utf-8")
    m = out / "model"
    m.mkdir(exist_ok=True)
    for f in ("model.pt", "tokenizer.json", "info.json"):
        if (model_dir / f).is_file():
            shutil.copy2(model_dir / f, m / f)


# ---------------------------------------------------------------------------
def export(model_dir, formats=FORMATS, progress=_noop, check_cancel=_noop) -> dict:
    import torch

    d = Path(model_dir)
    info = json.loads((d / "info.json").read_text(encoding="utf-8")) if (d / "info.json").is_file() else {}
    ev = json.loads((d / "eval.json").read_text(encoding="utf-8")) if (d / "eval.json").is_file() else None
    out = d / "export"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    st = slm.load_weights(d)
    model = slm.build_model(st["arch"])
    model.load_state_dict(st["model"])
    model.eval()
    res = {"model": d.name, "files": {}, "notes": []}
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        raise ValueError(f"알 수 없는 형식: {', '.join(bad)} ({', '.join(FORMATS)} 중)")
    steps = max(1, len(formats))
    base_loss = _quick_loss(model, info)
    res["loss_fp32"] = base_loss
    for i, f in enumerate(formats):
        check_cancel()
        progress(i / steps, f"내보내는 중: {f}")
        if f == "onnx":
            r = export_onnx(model, out / "model.onnx", model.arch["seq_len"])
            res["onnx"] = r
            if r.get("error"):
                res["notes"].append(f"ONNX: {r['error']}")
        elif f in ("fp16", "bf16"):
            dt = torch.float16 if f == "fp16" else torch.bfloat16
            torch.save({"arch": model.arch, "model": {k: v.to(dt) for k, v in model.state_dict().items()}},
                       out / f"model.{f}.pt")
        elif f in ("q8", "q4"):
            bits = 8 if f == "q8" else 4
            q = quantize_state(model.state_dict(), bits)
            torch.save({"arch": model.arch, "q": q, "bits": bits}, out / f"model.{f}.pt")
            qm = load_quantized(out / f"model.{f}.pt")
            res[f"loss_{f}"] = _quick_loss(qm, info)          # 양자화 전후 성능 비교
        elif f == "card":
            (out / "MODEL_CARD.md").write_text(model_card(d.name, info, ev), encoding="utf-8")
        elif f == "standalone":
            _standalone(d, out / "standalone")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            res["files"][str(p.relative_to(out))] = p.stat().st_size
    zpath = d / "export.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, f"{d.name}/{p.relative_to(out)}")
    res["zip"] = str(zpath)
    res["zip_size"] = zpath.stat().st_size
    (out / "export.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(1.0, f"내보내기 완료 · {len(res['files'])}개 파일")
    return res


def _quick_loss(model, info) -> float | None:
    import numpy as np
    import torch
    dd = info.get("data_dir")
    p = Path(dd) / "test.bin" if dd else None
    if not p or not p.is_file():
        p = Path(dd) / "val.bin" if dd else None
    T = model.arch["seq_len"]
    if not p or not p.is_file() or p.stat().st_size < (T + 2) * 2:
        return None
    data = np.memmap(p, dtype=np.uint16, mode="r")
    if int(data.max()) >= model.arch["vocab_size"]:
        return None
    dev = torch.device("cpu")
    loss = slm._eval_loss(model.cpu(), data, 4, T, 5, torch, dev, None, "cpu", seed=77)
    return round(loss, 4) if loss is not None else None
