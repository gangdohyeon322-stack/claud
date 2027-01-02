"""자체 언어 모델(SLM): 자체 BPE 토크나이저 + Decoder-only Transformer.

LearnBox_training_plan 기준:
- 토크나이저: 자체 바이트 수준 BPE, 어휘 8,192개 (학습 분할로만 학습해 검증·테스트 누설을 막음)
- 모델: Decoder-only, RoPE, RMSNorm, SwiGLU, GQA(KV head < Attention head), 입력·출력 임베딩 공유
- 기본(slm-5m): 레이어 6, 은닉 256, 헤드 4, KV 헤드 2, 문맥 512
- 옵티마이저 AdamW, 초기 학습률 3e-4 (워밍업 후 코사인 감소), Epoch 단위 학습
- 데이터 분할 95% / 4% / 1% (문서 단위), 정제·중복 제거 후 분할
- 정밀도: CUDA(T4 등)는 FP16 혼합 정밀도(bf16 하드웨어면 BF16), TPU는 BF16, CPU·MPS는 FP32
- 외부 AI 모델·API를 쓰지 않는다 (토크나이저·모델 모두 내 자료로 처음부터 학습)

무거운 패키지(torch, numpy)는 함수 안에서 불러온다.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
EOS, BOS = "<eos>", "<bos>"
MIN_DOC_CHARS = 20
SPLIT = (0.95, 0.04, 0.01)   # 학습 / 검증 / 테스트

# 파라미터 수는 count_params()로 계산한다 (FFN = 8/3·d를 64 배수로 올림, 임베딩 공유).
PRESETS = {
    "slm-5m": {"d_model": 256, "n_layer": 6, "n_head": 4, "n_kv_head": 2, "seq_len": 512, "vocab_size": 8192},
    "slm-10m": {"d_model": 320, "n_layer": 6, "n_head": 4, "n_kv_head": 2, "seq_len": 512, "vocab_size": 8192},
    "slm-20m": {"d_model": 512, "n_layer": 6, "n_head": 8, "n_kv_head": 2, "seq_len": 512, "vocab_size": 8192},
}
PRESET_LABELS = {"slm-5m": "약 650만 (시험 학습)", "slm-10m": "약 960만 (소형 언어 모델)",
                 "slm-20m": "약 2,100만 (성능 비교)"}
ARCH_KEYS = ("d_model", "n_layer", "n_head", "n_kv_head", "seq_len", "vocab_size")
LIMITS = {"d_model": (64, 2048), "n_layer": (1, 48), "n_head": (1, 32), "n_kv_head": (1, 32),
          "seq_len": (32, 4096), "vocab_size": (260, 65535)}
TRAIN_DEFAULTS = {"preset": "slm-5m", "vocab_size": 8192, "epochs": 1.0, "batch_size": 16, "grad_accum": 4,
                  "lr": 3e-4, "weight_decay": 0.1, "warmup_ratio": 0.02, "eval_every": 500, "eval_batches": 20,
                  "checkpoint_minutes": 10, "seed": 0}
SAMPLE_PROMPTS = ("대한민국의", "인공지능은", "오늘은")


def _noop(*a, **k):
    return None


# ---------------------------------------------------------------------------
# 구조·크기
# ---------------------------------------------------------------------------
def ffn_dim(d_model: int) -> int:
    return int(math.ceil(d_model * 8 / 3 / 64) * 64)


def resolve_arch(preset: str | None = None, overrides: dict | None = None) -> dict:
    name = (preset or TRAIN_DEFAULTS["preset"]).strip().lower()
    if name not in PRESETS:
        raise ValueError(f"알 수 없는 크기 '{preset}' (slm-5m, slm-10m, slm-20m 중 하나)")
    arch = dict(PRESETS[name])
    for k, v in (overrides or {}).items():
        if k in ARCH_KEYS and v not in (None, ""):
            try:
                arch[k] = int(v)
            except (TypeError, ValueError):
                raise ValueError(f"'{k}' 값이 올바르지 않습니다: {v!r}") from None
    check_arch(arch)
    arch["preset"] = name if all(arch[k] == PRESETS[name][k] for k in ARCH_KEYS) else "custom"
    return arch


def check_arch(arch: dict) -> None:
    for k, (lo, hi) in LIMITS.items():
        if not lo <= int(arch[k]) <= hi:
            raise ValueError(f"'{k}'는 {lo}~{hi} 사이여야 합니다 (지금 {arch[k]}).")
    d, h, kv = int(arch["d_model"]), int(arch["n_head"]), int(arch["n_kv_head"])
    if d % h:
        raise ValueError(f"은닉 차원({d})은 헤드 수({h})로 나누어떨어져야 합니다.")
    if h % kv:
        raise ValueError(f"헤드 수({h})는 KV 헤드 수({kv})로 나누어떨어져야 합니다.")
    if (d // h) % 2:
        raise ValueError(f"헤드 차원({d // h})은 짝수여야 합니다 (RoPE).")


def count_params(arch: dict) -> int:
    d, L, h, kv, V = (int(arch[k]) for k in ("d_model", "n_layer", "n_head", "n_kv_head", "vocab_size"))
    hd = d // h
    attn = d * h * hd + 2 * d * kv * hd + h * hd * d
    mlp = 3 * d * ffn_dim(d)
    return V * d + L * (attn + mlp + 2 * d) + d


def estimate(arch: dict, batch_size: int = 16) -> dict:
    p = count_params(arch)
    T, d, L = int(arch["seq_len"]), int(arch["d_model"]), int(arch["n_layer"])
    act = batch_size * T * (d * L * 34 + int(arch["vocab_size"]) * 2) * 2   # 대략적인 활성값(fp16)
    train_gb = (p * 16 + act) / 1024 ** 3                                     # 가중치·기울기·AdamW(fp32) + 활성값
    return {"params": p, "params_label": f"{p / 1e6:.1f}M", "file_mb": round(p * 4 / 1024 ** 2, 1),
            "train_mem_gb": round(train_gb, 2), "ffn_dim": ffn_dim(d), "head_dim": d // int(arch["n_head"])}


# ---------------------------------------------------------------------------
# 정제·분할·토크나이저
# ---------------------------------------------------------------------------
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES = re.compile(r"[ \t\u00a0\u3000]+")
_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text or ""))
    t = _CTRL.sub("", t.replace("\r\n", "\n").replace("\r", "\n"))
    t = _SPACES.sub(" ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return _NEWLINES.sub("\n\n", t).strip()


SECTION_CHARS = 20_000


def sections(text: str, max_chars: int = SECTION_CHARS) -> list[str]:
    """아주 긴 문서(책 한 권 등)는 문단 경계에서 max_chars 안팎으로 나눈다 (분할·중복 제거 단위를 고르게)."""
    if len(text) <= max_chars:
        return [text]
    out, cur, n = [], [], 0
    for para in text.split("\n"):
        while len(para) > max_chars:                     # 문단 하나가 너무 길면 그냥 자른다
            if cur:
                out.append("\n".join(cur))
                cur, n = [], 0
            out.append(para[:max_chars])
            para = para[max_chars:]
        if n + len(para) > max_chars and cur:
            out.append("\n".join(cur))
            cur, n = [], 0
        cur.append(para)
        n += len(para) + 1
    if cur:
        out.append("\n".join(cur))
    return [x for x in (o.strip() for o in out) if x]


def clean_and_dedupe(texts) -> tuple[list[str], dict]:
    """정제 → 긴 문서는 구간으로 나눔 → 정확히 같은 구간 제거(공백 차이 무시) → 너무 짧은 구간 제거."""
    out, seen = [], set()
    stats = {"input_docs": 0, "short": 0, "duplicates": 0}
    for raw in texts:
        stats["input_docs"] += 1
        for t in sections(clean_text(raw)):
            if len(t) < MIN_DOC_CHARS:
                stats["short"] += 1
                continue
            key = hashlib.sha1(" ".join(t.split()).encode("utf-8")).digest()
            if key in seen:
                stats["duplicates"] += 1
                continue
            seen.add(key)
            out.append(t)
    stats["docs"] = len(out)
    stats["chars"] = sum(len(t) for t in out)
    return out, stats


def split_docs(docs: list[str], seed: int = 0, split=SPLIT) -> tuple[list[str], list[str], list[str]]:
    """문서 단위로 섞어서 95/4/1로 나눈다. 문서가 적어도 검증·테스트에 최소 1개씩 (3개 이상일 때)."""
    idx = list(range(len(docs)))
    random.Random(seed).shuffle(idx)
    n = len(idx)
    n_val = max(1, round(n * split[1])) if n >= 3 else 0
    n_test = max(1, round(n * split[2])) if n >= 3 else 0
    val = [docs[i] for i in idx[:n_val]]
    test = [docs[i] for i in idx[n_val:n_val + n_test]]
    train = [docs[i] for i in idx[n_val + n_test:]]
    return train, val, test


def train_tokenizer(texts: list[str], vocab_size: int = 8192, progress=None, check_cancel=None):
    """자체 바이트 수준 BPE 학습 (learnbox.bpe, 외부 패키지 없음)."""
    from . import bpe
    return bpe.train(texts, vocab_size, progress=progress, check_cancel=check_cancel)


def load_tokenizer(path):
    from . import bpe
    return bpe.BPETokenizer.from_file(path)


def _encode_to_file(tok, docs: list[str], path: Path, check_cancel=_noop, report=_noop) -> int:
    """문서마다 토큰 + <eos>를 이어 uint16 파일로 저장. 반환: 토큰 수."""
    import numpy as np

    eos = tok.token_to_id(EOS)
    n = 0
    with open(path, "wb") as f:
        for i in range(0, len(docs), 512):
            check_cancel()
            ids = []
            for enc in tok.encode_batch(docs[i:i + 512]):
                ids.extend(enc)
                ids.append(eos)
            np.asarray(ids, dtype=np.uint16).tofile(f)
            n += len(ids)
            report(min(1.0, (i + 512) / max(1, len(docs))))
    return n


def prepare(texts, out_root, vocab_size: int = 8192, seed: int = 0, progress=_noop, check_cancel=_noop) -> dict:
    """정제·중복 제거 → 95/4/1 분할 → 자체 BPE 학습(학습 분할만) → 토큰화(uint16 .bin) → 토큰 수 측정."""
    progress(0.02, "자료 정제·중복 제거 중")
    docs, stats = clean_and_dedupe(texts)
    if len(docs) < 3:
        raise ValueError("학습할 자료가 너무 적습니다 (정제 후 문서 3개 이상 필요). 먼저 자료를 가져오세요.")
    train, val, test = split_docs(docs, seed)
    check_cancel()
    progress(0.1, f"토크나이저 학습 중 (어휘 {int(vocab_size):,}개, 학습 문서 {len(train):,}개)")
    tok = train_tokenizer(train, vocab_size, lambda f: progress(0.1 + 0.3 * f, f"토크나이저 학습 중 ({f:.0%})"),
                          check_cancel)
    out = Path(out_root) / ("slm-data-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    counts = {}
    spans = {"train": (0.4, 0.9), "val": (0.9, 0.96), "test": (0.96, 0.99)}
    for name, part in (("train", train), ("val", val), ("test", test)):
        lo, hi = spans[name]
        progress(lo, f"토큰화 중: {name}")
        counts[name] = _encode_to_file(tok, part, out / f"{name}.bin", check_cancel,
                                       lambda f, lo=lo, hi=hi, name=name: progress(lo + (hi - lo) * f, f"토큰화 중: {name}"))
    chars = {"train": sum(map(len, train)), "val": sum(map(len, val)), "test": sum(map(len, test))}
    meta = {"created_at": datetime.now().isoformat(timespec="seconds"), "vocab_size": tok.get_vocab_size(),
            "requested_vocab_size": int(vocab_size), "seed": seed, "split": list(SPLIT),
            "docs": {"train": len(train), "val": len(val), "test": len(test)}, "chars": chars, "tokens": counts,
            "chars_per_token": round(sum(chars.values()) / max(1, sum(counts.values())), 3), "cleaning": stats}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(1.0, "데이터 준비 완료")
    return {"dir": str(out), **meta}


def latest_dataset(datasets_dir) -> Path | None:
    d = Path(datasets_dir)
    found = sorted(p for p in d.glob("slm-data-*") if (p / "meta.json").is_file() and (p / "train.bin").is_file())
    return found[-1] if found else None


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
_CLS = None


def _model_cls():
    global _CLS
    if _CLS is not None:
        return _CLS
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(d))

        def forward(self, x):
            xf = x.float()
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return xf.type_as(x) * self.weight

    def rope_cache(T, hd, base=10000.0):
        inv = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
        f = torch.outer(torch.arange(T).float(), inv)
        return f.cos(), f.sin()

    def apply_rope(x, cos, sin):  # x: (B, h, T, hd)
        T = x.shape[-2]
        c, s = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

    class Attention(nn.Module):
        def __init__(self, d, h, kv):
            super().__init__()
            self.h, self.kv, self.hd = h, kv, d // h
            self.wq = nn.Linear(d, h * self.hd, bias=False)
            self.wk = nn.Linear(d, kv * self.hd, bias=False)
            self.wv = nn.Linear(d, kv * self.hd, bias=False)
            self.wo = nn.Linear(h * self.hd, d, bias=False)

        def forward(self, x, cos, sin):
            B, T, _ = x.shape
            q = self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2)
            k = self.wk(x).view(B, T, self.kv, self.hd).transpose(1, 2)
            v = self.wv(x).view(B, T, self.kv, self.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            if self.kv != self.h:                      # GQA: KV 헤드를 나눠 쓴다
                rep = self.h // self.kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.wo(y.transpose(1, 2).reshape(B, T, self.h * self.hd))

    class SwiGLU(nn.Module):
        def __init__(self, d):
            super().__init__()
            f = ffn_dim(d)
            self.w1 = nn.Linear(d, f, bias=False)
            self.w3 = nn.Linear(d, f, bias=False)
            self.w2 = nn.Linear(f, d, bias=False)

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class Block(nn.Module):
        def __init__(self, d, h, kv):
            super().__init__()
            self.n1, self.attn = RMSNorm(d), Attention(d, h, kv)
            self.n2, self.mlp = RMSNorm(d), SwiGLU(d)

        def forward(self, x, cos, sin):
            x = x + self.attn(self.n1(x), cos, sin)
            return x + self.mlp(self.n2(x))

    class SLM(nn.Module):
        def __init__(self, arch):
            super().__init__()
            d, L = int(arch["d_model"]), int(arch["n_layer"])
            self.arch = {k: int(arch[k]) for k in ARCH_KEYS}
            self.emb = nn.Embedding(int(arch["vocab_size"]), d)
            self.blocks = nn.ModuleList(Block(d, int(arch["n_head"]), int(arch["n_kv_head"])) for _ in range(L))
            self.norm = RMSNorm(d)
            self.head = nn.Linear(d, int(arch["vocab_size"]), bias=False)
            self.head.weight = self.emb.weight          # 입력·출력 임베딩 공유
            cos, sin = rope_cache(int(arch["seq_len"]), d // int(arch["n_head"]))
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
            self.apply(self._init)
            for n, p in self.named_parameters():        # 잔차로 더해지는 출력층은 깊이에 맞춰 작게
                if n.endswith("wo.weight") or n.endswith("w2.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * L))

        @staticmethod
        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx, targets=None):
            x = self.emb(idx)
            for b in self.blocks:
                x = b(x, self.cos, self.sin)
            logits = self.head(self.norm(x))
            if targets is None:
                return logits, None
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss

    _CLS = SLM
    return SLM


def build_model(arch: dict):
    check_arch(arch)
    return _model_cls()(arch)


# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------
def _precision(dev_name: str, dev):
    """(autocast dtype 또는 None, GradScaler 사용, 이름). T4=FP16, bf16 GPU=BF16, TPU=BF16, CPU/MPS=FP32."""
    import torch
    from . import accel

    if dev_name == "tpu":
        return torch.bfloat16, False, "bf16"
    if dev_name in ("cuda", "xpu"):
        if accel.native_bf16(dev):
            return torch.bfloat16, False, "bf16"
        return torch.float16, True, "fp16"
    return None, False, "fp32"


def _lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


def _batch(data, B: int, T: int, gen: random.Random, torch, dev):
    import numpy as np

    hi = len(data) - T - 1
    starts = [gen.randrange(0, hi) for _ in range(B)] if hi > 0 else [0] * B
    x = np.stack([data[s:s + T].astype(np.int64) for s in starts])
    y = np.stack([data[s + 1:s + T + 1].astype(np.int64) for s in starts])
    return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)


def _eval_loss(model, data, B, T, n_batches, torch, dev, amp_dtype, dev_name, seed=1234) -> float | None:
    from . import accel

    if data is None or len(data) <= T + 1:
        return None
    gen = random.Random(seed)   # 같은 구간으로 평가해 단계별 비교가 가능하도록
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = _batch(data, B, T, gen, torch, dev)
            with accel.autocast(dev, amp_dtype):
                _, loss = model(x, y)
            tot += float(loss.detach().float().cpu())
            accel.step_end(dev)
    model.train()
    return tot / n_batches


def _save_ckpt(path: Path, model, opt, scaler, step: int, meta: dict, dev) -> None:
    import torch
    from . import accel

    path.mkdir(parents=True, exist_ok=True)
    state = {"model": accel.to_cpu(model.state_dict(), dev), "opt": accel.to_cpu(opt.state_dict(), dev),
             "scaler": scaler.state_dict() if scaler is not None else None, "step": step, "meta": meta}
    tmp = path / "checkpoint.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path / "checkpoint.pt")
    (path / "checkpoint.json").write_text(json.dumps({**meta, "step": step}, ensure_ascii=False, indent=2),
                                          encoding="utf-8")


def read_checkpoint_meta(ckpt_dir) -> dict | None:
    p = Path(ckpt_dir) / "checkpoint.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def train(data_dir, out_dir, arch: dict | None = None, *, epochs: float = 1.0, batch_size: int = 16,
          grad_accum: int = 4, lr: float = 3e-4, weight_decay: float = 0.1, warmup_ratio: float = 0.02,
          eval_every: int = 500, eval_batches: int = 20, device: str | None = None, threads: int | None = None,
          checkpoint_dir=None, checkpoint_minutes: float = 10, resume: bool = False, max_seconds: float | None = None,
          seed: int = 0, progress=_noop, check_cancel=_noop) -> dict:
    """데이터 폴더(prepare 결과)로 SLM을 학습해 out_dir에 저장한다.

    checkpoint_dir가 있으면 checkpoint_minutes마다 중간 저장하고, resume=True면 거기서 이어서 한다
    (이때는 체크포인트에 기록된 데이터·구조·설정을 그대로 쓴다). 실패·중단 시 마지막 중간 저장을 남긴다.
    """
    import numpy as np
    import torch
    from . import accel

    ck_dir = Path(checkpoint_dir) if checkpoint_dir else None
    start_state = None
    if resume:
        if not ck_dir or not (ck_dir / "checkpoint.pt").is_file():
            raise ValueError("이어서 할 SLM 체크포인트가 없습니다.")
        start_state = torch.load(ck_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        m = start_state["meta"]
        data_dir, arch = m["data_dir"], m["arch"]
        epochs, batch_size, grad_accum, lr = m["epochs"], m["batch_size"], m["grad_accum"], m["lr"]
        weight_decay, warmup_ratio, seed = m["weight_decay"], m["warmup_ratio"], m["seed"]
    data_dir = Path(data_dir)
    meta_ds = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    arch = dict(arch or resolve_arch())
    notes = []
    if int(arch["vocab_size"]) < int(meta_ds["vocab_size"]):
        raise ValueError(f"모델 어휘({arch['vocab_size']})가 토크나이저 어휘({meta_ds['vocab_size']})보다 작습니다.")
    if int(arch["vocab_size"]) > int(meta_ds["vocab_size"]) and start_state is None:
        notes.append(f"자료가 적어 토크나이저 어휘가 {meta_ds['vocab_size']:,}개라 모델 어휘도 맞췄습니다 "
                     f"(요청 {int(arch['vocab_size']):,}).")
        arch["vocab_size"] = int(meta_ds["vocab_size"])
    check_arch(arch)

    if threads:
        torch.set_num_threads(max(1, int(threads)))
    dev_name, dev, dev_note = accel.pick(device)
    amp_dtype, use_scaler, prec = _precision(dev_name, dev)

    def load_bin(name):
        p = data_dir / f"{name}.bin"
        return np.memmap(p, dtype=np.uint16, mode="r") if p.is_file() and p.stat().st_size > 0 else None

    train_data, val_data, test_data = load_bin("train"), load_bin("val"), load_bin("test")
    T = int(arch["seq_len"])
    if train_data is None or len(train_data) <= T + 1:
        raise ValueError(f"학습 토큰이 너무 적습니다 (문맥 {T}보다 많아야 함). 자료를 더 가져오세요.")
    B, accum = max(1, int(batch_size)), max(1, int(grad_accum))
    tokens_per_step = B * T * accum
    total = max(1, int(math.ceil(float(epochs) * len(train_data) / tokens_per_step)))
    warmup = max(1, int(total * float(warmup_ratio)))

    torch.manual_seed(seed)
    model = build_model(arch).to(dev)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": float(weight_decay)},
                             {"params": no_decay, "weight_decay": 0.0}], lr=float(lr), betas=(0.9, 0.95), eps=1e-8)
    scaler = accel.make_scaler(dev, use_scaler)
    step = 0
    gen = random.Random(seed)
    if start_state is not None:
        model.load_state_dict(start_state["model"])
        opt.load_state_dict(start_state["opt"])
        if start_state.get("scaler") and use_scaler:
            scaler.load_state_dict(start_state["scaler"])
        step = int(start_state["step"])
        gen = random.Random(seed + step)
    run_meta = {"kind": "slm", "data_dir": str(data_dir), "arch": {k: int(arch[k]) for k in ARCH_KEYS},
                "epochs": float(epochs), "batch_size": B, "grad_accum": accum, "lr": float(lr),
                "weight_decay": float(weight_decay), "warmup_ratio": float(warmup_ratio), "seed": seed,
                "total_steps": total}

    params = count_params(arch)
    notes += [n for n in (dev_note,) if n]
    progress(0.0, f"SLM 학습 시작: {params / 1e6:.1f}M 파라미터 · {dev_name} · {prec} · {total:,}단계"
                  + (f" ({step:,}단계부터 이어서)" if step else ""))
    loss_before = _eval_loss(model, val_data, B, T, eval_batches, torch, dev, amp_dtype, dev_name) if not step else None
    history = []
    t0 = last_ck = time.time()
    recent = []
    stopped_early = False
    model.train()
    try:
        while step < total:
            check_cancel()
            cur_lr = _lr_at(step, total, float(lr), warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                x, y = _batch(train_data, B, T, gen, torch, dev)
                with accel.autocast(dev, amp_dtype):
                    _, loss = model(x, y)
                scaler.scale(loss / accum).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            accel.step_end(dev)
            step += 1
            if step % 10 == 0 or step == total:
                recent.append(float(loss.detach().float().cpu()))
                recent = recent[-20:]
                el = time.time() - t0
                eta = el / max(1, step - (int(start_state["step"]) if start_state else 0)) * (total - step)
                progress(step / total, f"{step:,}/{total:,}단계 · loss {sum(recent) / len(recent):.3f} · "
                                       f"epoch {step * tokens_per_step / len(train_data):.2f} · 남은 시간 약 {int(eta // 60)}분")
            if eval_every and step % int(eval_every) == 0 and step < total:
                vl = _eval_loss(model, val_data, B, T, eval_batches, torch, dev, amp_dtype, dev_name)
                history.append({"step": step, "val_loss": vl})
            if ck_dir and checkpoint_minutes and time.time() - last_ck >= float(checkpoint_minutes) * 60:
                _save_ckpt(ck_dir, model, opt, scaler, step, run_meta, dev)
                last_ck = time.time()
            if max_seconds and time.time() - t0 >= float(max_seconds):
                stopped_early = True
                break
    except BaseException:
        if ck_dir and step:
            try:
                _save_ckpt(ck_dir, model, opt, scaler, step, run_meta, dev)
            except Exception:
                pass
        raise

    val_loss = _eval_loss(model, val_data, B, T, eval_batches, torch, dev, amp_dtype, dev_name)
    test_loss = _eval_loss(model, test_data, B, T, eval_batches, torch, dev, amp_dtype, dev_name, seed=4321)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": run_meta["arch"], "model": accel.to_cpu(model.state_dict(), dev)}, out / "model.pt")
    shutil.copy2(data_dir / "tokenizer.json", out / "tokenizer.json")
    info = {"kind": "slm", "arch": run_meta["arch"], "preset": arch.get("preset") or "custom", "params": params,
            "device": dev_name, "precision": prec, "steps": step, "total_steps": total,
            "epochs_done": round(step * tokens_per_step / len(train_data), 3), "epochs": float(epochs),
            "batch_size": B, "grad_accum": accum, "lr": float(lr), "data_dir": str(data_dir),
            "tokens": meta_ds.get("tokens"), "vocab_size": meta_ds.get("vocab_size"),
            "val_loss_before": loss_before, "val_loss": val_loss, "test_loss": test_loss,
            "val_ppl": round(math.exp(val_loss), 2) if val_loss is not None and val_loss < 20 else None,
            "test_ppl": round(math.exp(test_loss), 2) if test_loss is not None and test_loss < 20 else None,
            "history": history, "seconds": round(time.time() - t0, 1), "stopped_early": stopped_early,
            "notes": notes, "created_at": datetime.now().isoformat(timespec="seconds")}
    model.eval()
    tok = load_tokenizer(out / "tokenizer.json")
    info["samples"] = [{"prompt": p, "text": _generate_with(model, tok, p, 60, 0.8, 40, dev)} for p in SAMPLE_PROMPTS]
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if ck_dir and (ck_dir / "checkpoint.pt").is_file() and not stopped_early:
        shutil.rmtree(ck_dir, ignore_errors=True)
    progress(1.0, f"SLM 학습 완료 · 검증 loss {val_loss if val_loss is None else round(val_loss, 3)}")
    return info


# ---------------------------------------------------------------------------
# 생성
# ---------------------------------------------------------------------------
_CACHE: dict = {}
_LOCK = threading.Lock()


def load(model_dir):
    import torch

    key = str(Path(model_dir).resolve())
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        st = torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=False)
        model = build_model(st["arch"])
        model.load_state_dict(st["model"])
        model.eval()
        tok = load_tokenizer(Path(model_dir) / "tokenizer.json")
        if len(_CACHE) >= 2:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = (model, tok)
        return model, tok


def _generate_with(model, tok, prompt: str, max_new: int, temperature: float, top_k: int, dev=None) -> str:
    import torch

    dev = dev or next(model.parameters()).device
    T = model.arch["seq_len"]
    eos = tok.token_to_id(EOS)
    ids = tok.encode(prompt) or [tok.token_to_id(BOS)]
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    new = []
    with torch.no_grad():
        for _ in range(int(max_new)):
            logits, _ = model(x[:, -T:])
            logits = logits[0, -1].float() / max(1e-5, float(temperature))
            if top_k:
                v, _ = torch.topk(logits, min(int(top_k), logits.size(-1)))
                logits[logits < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, -1), 1))
            if nxt == eos:
                break
            new.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=dev)], dim=1)
    return tok.decode(new)


def generate(model_dir, prompt: str, max_new: int = 120, temperature: float = 0.8, top_k: int = 40) -> str:
    model, tok = load(model_dir)
    return _generate_with(model, tok, prompt, max_new, temperature, top_k)
