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
# 선택 구조(OPT_ARCH): qk_norm(QK 정규화, 1=켬) · window(Sliding Window 크기, 0=전체) · rope_base(RoPE 기준값)
OPT_ARCH = {"qk_norm": 0, "window": 0, "rope_base": 10000}
PRESETS = {
    "slm-5m": {"d_model": 256, "n_layer": 6, "n_head": 4, "n_kv_head": 2, "seq_len": 512, "vocab_size": 8192,
               "qk_norm": 1},
    "slm-10m": {"d_model": 320, "n_layer": 6, "n_head": 4, "n_kv_head": 2, "seq_len": 512, "vocab_size": 8192,
                "qk_norm": 1},
    "slm-20m": {"d_model": 512, "n_layer": 6, "n_head": 8, "n_kv_head": 2, "seq_len": 512, "vocab_size": 8192,
                "qk_norm": 1},
}
PRESET_LABELS = {"slm-5m": "약 650만 (시험 학습)", "slm-10m": "약 960만 (소형 언어 모델)",
                 "slm-20m": "약 2,100만 (성능 비교)"}
ARCH_KEYS = ("d_model", "n_layer", "n_head", "n_kv_head", "seq_len", "vocab_size")
ALL_ARCH_KEYS = ARCH_KEYS + tuple(OPT_ARCH)
LIMITS = {"d_model": (64, 2048), "n_layer": (1, 48), "n_head": (1, 32), "n_kv_head": (1, 32),
          "seq_len": (32, 4096), "vocab_size": (264, 65535)}
TRAIN_DEFAULTS = {"preset": "slm-5m", "vocab_size": 8192, "epochs": 1.0, "batch_size": 16, "grad_accum": 4,
                  "lr": 3e-4, "weight_decay": 0.1, "warmup_ratio": 0.02, "eval_every": 500, "eval_batches": 20,
                  "checkpoint_minutes": 10, "checkpoint_steps": 0, "early_stop_patience": 0, "seed": 0}
SAMPLE_PROMPTS = ("대한민국의", "인공지능은", "오늘은")


def _noop(*a, **k):
    return None


# ---------------------------------------------------------------------------
# 구조·크기
# ---------------------------------------------------------------------------
def ffn_dim(d_model: int) -> int:
    return int(math.ceil(d_model * 8 / 3 / 64) * 64)


def full_arch(arch: dict) -> dict:
    """구조 dict -> 필수 + 선택 키를 모두 가진 정수 dict (예전 모델은 선택 키가 없어서 기본값으로 채운다)."""
    out = {k: int(arch[k]) for k in ARCH_KEYS}
    for k, v in OPT_ARCH.items():
        out[k] = int(arch.get(k, v) if arch.get(k) not in (None, "") else v)
    return out


def resolve_arch(preset: str | None = None, overrides: dict | None = None) -> dict:
    name = (preset or TRAIN_DEFAULTS["preset"]).strip().lower()
    if name not in PRESETS:
        raise ValueError(f"알 수 없는 크기 '{preset}' (slm-5m, slm-10m, slm-20m 중 하나)")
    arch = full_arch(PRESETS[name])
    for k, v in (overrides or {}).items():
        if k in ALL_ARCH_KEYS and v not in (None, ""):
            try:
                arch[k] = int(v)
            except (TypeError, ValueError):
                raise ValueError(f"'{k}' 값이 올바르지 않습니다: {v!r}") from None
    check_arch(arch)
    base = full_arch(PRESETS[name])
    arch["preset"] = name if all(arch[k] == base[k] for k in ALL_ARCH_KEYS) else "custom"
    return arch


def auto_arch(target_params: int, vocab_size: int = 8192, seq_len: int = 512) -> dict:
    """목표 파라미터 수 -> 알맞은 구조 (은닉은 64 배수, 헤드 차원 64, KV 헤드 = 헤드/2, 깊이:너비 비율 유지)."""
    target = max(200_000, int(target_params))
    best = None
    for L in range(2, 33):
        for d in range(64, 2049, 64):
            h = max(1, d // 64)
            kv = max(1, h // 2)
            if h % kv:
                kv = 1
            a = {"d_model": d, "n_layer": L, "n_head": h, "n_kv_head": kv, "seq_len": seq_len,
                 "vocab_size": vocab_size, "qk_norm": 1, "window": 0, "rope_base": 10000}
            p = count_params(a)
            ratio = d / L                                  # 작은 모델에서 흔히 쓰는 너비/깊이 = 40~80
            score = abs(math.log(p / target)) + 0.15 * abs(math.log(ratio / 50))
            if best is None or score < best[0]:
                best = (score, a)
    a = best[1]
    a["preset"] = "custom"
    return a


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
    if int(arch.get("window") or 0) < 0:
        raise ValueError("window는 0(전체) 이상이어야 합니다.")
    if int(arch.get("qk_norm") or 0) not in (0, 1):
        raise ValueError("qk_norm은 0 또는 1이어야 합니다.")
    if int(arch.get("rope_base") or 10000) < 100:
        raise ValueError("rope_base는 100 이상이어야 합니다.")


def count_params(arch: dict) -> int:
    d, L, h, kv, V = (int(arch[k]) for k in ("d_model", "n_layer", "n_head", "n_kv_head", "vocab_size"))
    hd = d // h
    attn = d * h * hd + 2 * d * kv * hd + h * hd * d + (2 * hd if int(arch.get("qk_norm") or 0) else 0)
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
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060\ufeff\ue000-\uf8ff]")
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


def prepare(texts, out_root, vocab_size: int = 8192, seed: int = 0, progress=_noop, check_cancel=_noop,
            tokenizer_from=None, quality: bool = True, near_dup: bool = True, near_dup_threshold: float = 0.8) -> dict:
    """정제·중복 제거 → 95/4/1 분할 → 자체 BPE 학습(학습 분할만) → 토큰화(uint16 .bin) → 토큰 수 측정.
    tokenizer_from: 기존 tokenizer.json(또는 그 폴더)을 그대로 쓴다 (지속 사전 학습용: 어휘가 같아야 함)."""
    progress(0.02, "자료 정제·중복 제거 중")
    docs, stats = clean_and_dedupe(texts)
    if quality or near_dup:                      # 저품질·유사 문서 제거 (learnbox.slm_quality)
        from . import slm_quality
        progress(0.05, "저품질·유사 문서 제거 중")
        kept, qst = slm_quality.filter_docs(docs, quality, near_dup, near_dup_threshold, check_cancel)
        if len(kept) >= 3:
            docs = kept
        stats["quality"] = qst
        stats["docs"], stats["chars"] = len(docs), sum(len(t) for t in docs)
    if len(docs) < 3:
        raise ValueError("학습할 자료가 너무 적습니다 (정제 후 문서 3개 이상 필요). 먼저 자료를 가져오세요.")
    train, val, test = split_docs(docs, seed)
    check_cancel()
    if tokenizer_from:
        tp = Path(tokenizer_from)
        tok = load_tokenizer(tp / "tokenizer.json" if tp.is_dir() else tp)
        progress(0.4, "기존 토크나이저 사용")
    else:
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
_FAST_RMS = False
_SDPA_GQA = False


def _model_cls():
    global _CLS
    if _CLS is not None:
        return _CLS
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    global _FAST_RMS, _SDPA_GQA
    _FAST_RMS = hasattr(F, "rms_norm")
    try:                                          # enable_gqa 지원 확인 (torch 2.5+)
        _q = torch.zeros(1, 2, 1, 4)
        _k = torch.zeros(1, 1, 1, 4)
        F.scaled_dot_product_attention(_q, _k, _k, enable_gqa=True)
        _SDPA_GQA = True
    except (TypeError, RuntimeError):
        _SDPA_GQA = False

    class RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(d))

        def forward(self, x):
            if _FAST_RMS and x.dtype == self.weight.dtype:      # 합쳐진 커널 (torch 2.4+)
                return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
            xf = x.float()
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return xf.type_as(x) * self.weight

    def rope_table(n, hd, base, device=None):
        inv = 1.0 / (float(base) ** (torch.arange(0, hd, 2, device=device).float() / hd))
        f = torch.outer(torch.arange(n, device=device).float(), inv)
        return f.cos(), f.sin()

    def apply_rope(x, cos, sin):  # x: (B, h, T, hd), cos/sin: (T, hd/2)
        c, s = cos.to(x.dtype), sin.to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

    class Attention(nn.Module):
        def __init__(self, d, h, kv, qk_norm, window):
            super().__init__()
            self.h, self.kv, self.hd, self.window = h, kv, d // h, int(window)
            self.wq = nn.Linear(d, h * self.hd, bias=False)
            self.wk = nn.Linear(d, kv * self.hd, bias=False)
            self.wv = nn.Linear(d, kv * self.hd, bias=False)
            self.wo = nn.Linear(h * self.hd, d, bias=False)
            self.q_norm = RMSNorm(self.hd) if qk_norm else None   # QK Normalization (학습 안정)
            self.k_norm = RMSNorm(self.hd) if qk_norm else None

        def _qkv_weight(self):
            """추론 때 Q·K·V를 한 번의 곱으로 (가중치가 바뀌면 다시 합친다)."""
            ver = (self.wq.weight._version, self.wk.weight._version, self.wv.weight._version,
                   self.wq.weight.data_ptr(), self.wq.weight.dtype, self.wq.weight.device)
            if getattr(self, "_fused_ver", None) != ver:
                self._fused = torch.cat([self.wq.weight, self.wk.weight, self.wv.weight], 0).detach()
                self._fused_ver = ver
            return self._fused

        def forward(self, x, cos, sin, cache=None):
            """cache: None(학습·처음 입력) 또는 (k, v) — 이전 토큰의 KV (생성할 때 한 토큰씩)."""
            B, T, _ = x.shape
            if not self.training and not torch.is_grad_enabled() and isinstance(self.wq, nn.Linear) \
                    and type(self.wq) is nn.Linear:
                qkv = F.linear(x, self._qkv_weight())
                nq, nk = self.h * self.hd, self.kv * self.hd
                q = qkv[..., :nq].view(B, T, self.h, self.hd).transpose(1, 2)
                k = qkv[..., nq:nq + nk].view(B, T, self.kv, self.hd).transpose(1, 2)
                v = qkv[..., nq + nk:].view(B, T, self.kv, self.hd).transpose(1, 2)
            else:
                q = self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2)
                k = self.wk(x).view(B, T, self.kv, self.hd).transpose(1, 2)
                v = self.wv(x).view(B, T, self.kv, self.hd).transpose(1, 2)
            if self.q_norm is not None:
                q, k = self.q_norm(q), self.k_norm(k)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            if cache is not None:
                k = torch.cat([cache[0], k], dim=2)
                v = torch.cat([cache[1], v], dim=2)
            if self.window and k.shape[2] > self.window and cache is not None:
                k, v = k[:, :, -self.window:], v[:, :, -self.window:]
            new_cache = (k, v)
            gqa = {}
            if self.kv != self.h:                      # GQA: KV 헤드를 나눠 쓴다
                if _SDPA_GQA and x.device.type != "xla":
                    gqa = {"enable_gqa": True}         # 복사 없이 (torch 2.5+)
                else:
                    rep = self.h // self.kv
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)
            S = k.shape[2]
            if cache is None and self.window and T > self.window:      # Sliding Window: 띠 모양 마스크
                i = torch.arange(T, device=x.device)
                mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.window)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **gqa)
            elif cache is None or T > 1:
                if cache is not None:                  # 캐시 + 여러 토큰: 앞 토큰은 모두 보고 새 토큰끼리는 인과
                    i = torch.arange(T, device=x.device)[:, None] + (S - T)
                    mask = torch.arange(S, device=x.device)[None, :] <= i
                    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **gqa)
                else:
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True, **gqa)   # SDPA (Flash/메모리 효율 커널)
            else:
                y = F.scaled_dot_product_attention(q, k, v, **gqa)
            return self.wo(y.transpose(1, 2).reshape(B, T, self.h * self.hd)), new_cache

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
        def __init__(self, d, h, kv, qk_norm, window):
            super().__init__()
            self.n1, self.attn = RMSNorm(d), Attention(d, h, kv, qk_norm, window)
            self.n2, self.mlp = RMSNorm(d), SwiGLU(d)

        def forward(self, x, cos, sin, cache=None):
            a, c = self.attn(self.n1(x), cos, sin, cache)
            x = x + a
            return x + self.mlp(self.n2(x)), c

    class SLM(nn.Module):
        def __init__(self, arch):
            super().__init__()
            a = full_arch(arch)
            d, L = a["d_model"], a["n_layer"]
            self.arch = a
            self.grad_ckpt = False                      # Gradient Checkpointing (메모리 절약, 느려짐)
            self.emb = nn.Embedding(a["vocab_size"], d)
            self.blocks = nn.ModuleList(Block(d, a["n_head"], a["n_kv_head"], a["qk_norm"], a["window"])
                                        for _ in range(L))
            self.norm = RMSNorm(d)
            self.head = nn.Linear(d, a["vocab_size"], bias=False)
            self.head.weight = self.emb.weight          # Weight Tying (입력·출력 임베딩 공유)
            self._rope_n = 0
            self._ensure_rope(a["seq_len"])
            self.apply(self._init)
            for n, p in self.named_parameters():        # 잔차로 더해지는 출력층은 깊이에 맞춰 작게
                if n.endswith("wo.weight") or n.endswith("w2.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * L))

        def _ensure_rope(self, n):
            """RoPE 표를 n 위치까지 만든다 (생성 중 문맥 길이를 넘어가면 늘린다)."""
            if n <= self._rope_n:
                return
            dev = self.emb.weight.device if hasattr(self, "emb") else None
            cos, sin = rope_table(int(n), self.arch["d_model"] // self.arch["n_head"], self.arch["rope_base"], dev)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
            self._rope_n = int(n)

        @staticmethod
        def _init(m):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx, targets=None, cache=None, pos: int = 0):
            """idx (B, T). targets: -100은 손실에서 뺀다(SFT에서 사용자 말 가리기).
            cache: 층마다 (k, v) 목록 또는 None. 반환 (logits, loss, new_cache)."""
            T = idx.shape[1]
            self._ensure_rope(pos + T)
            cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
            x = self.emb(idx)
            new_cache = []
            for i, b in enumerate(self.blocks):
                c = cache[i] if cache is not None else None
                if self.grad_ckpt and self.training and c is None:
                    import torch.utils.checkpoint as ckpt
                    x, nc = ckpt.checkpoint(b, x, cos, sin, None, use_reentrant=False)
                else:
                    x, nc = b(x, cos, sin, c)
                new_cache.append(nc)
            logits = self.head(self.norm(x))
            if targets is None:
                return logits, None, new_cache
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            return logits, loss, new_cache

        def resize_vocab(self, n: int) -> None:
            """어휘를 n개로 늘린다 (대화 특수 토큰 추가). 기존 가중치는 그대로, 새 줄은 평균 근처로 초기화."""
            old = self.emb.weight.data
            if n <= old.shape[0]:
                return
            emb = nn.Embedding(n, old.shape[1]).to(old.device, old.dtype)
            emb.weight.data[:old.shape[0]] = old
            emb.weight.data[old.shape[0]:] = old.mean(0, keepdim=True) + 0.02 * torch.randn(
                n - old.shape[0], old.shape[1], device=old.device, dtype=old.dtype)
            self.emb = emb
            self.head = nn.Linear(old.shape[1], n, bias=False).to(old.device, old.dtype)
            self.head.weight = self.emb.weight
            self.arch["vocab_size"] = int(n)

    _CLS = SLM
    return SLM


def build_model(arch: dict):
    check_arch(full_arch(arch))
    return _model_cls()(arch)


def save_model(model, out_dir, extra: dict | None = None) -> dict:
    """model.pt(+ 있으면 model.safetensors)와 SHA-256을 저장한다. 반환: {파일: sha256}."""
    import torch
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": dict(model.arch), "model": sd, **(extra or {})}, out / "model.pt")
    hashes = {"model.pt": sha256_file(out / "model.pt")}
    try:                                           # Safetensors: 공유 가중치(head=emb)는 한 번만 저장
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in sd.items() if k != "head.weight"}, str(out / "model.safetensors"),
                  metadata={"arch": json.dumps(model.arch), "format": "learnbox-slm"})
        hashes["model.safetensors"] = sha256_file(out / "model.safetensors")
    except ImportError:
        pass
    return hashes


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_weights(model_dir, verify: bool = True) -> dict:
    """model.pt 읽기 (info.json에 SHA-256이 있으면 확인)."""
    import torch
    d = Path(model_dir)
    if verify:
        try:
            want = (json.loads((d / "info.json").read_text(encoding="utf-8")).get("sha256") or {}).get("model.pt")
        except (OSError, ValueError):
            want = None
        if want and sha256_file(d / "model.pt") != want:
            raise ValueError(f"모델 파일이 손상되었습니다 (SHA-256 불일치): {d / 'model.pt'}")
    return torch.load(d / "model.pt", map_location="cpu", weights_only=False)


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
    pin = dev.type == "cuda"                     # Pinned Memory + 비동기 전송 (CUDA)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    if pin:
        xt, yt = xt.pin_memory(), yt.pin_memory()
    return xt.to(dev, non_blocking=pin), yt.to(dev, non_blocking=pin)


def _eval_loss(model, data, B, T, n_batches, torch, dev, amp_dtype, dev_name, seed=1234) -> float | None:
    from . import accel

    if data is None or len(data) <= T + 1:
        return None
    gen = random.Random(seed)   # 같은 구간으로 평가해 단계별 비교가 가능하도록
    was = model.training
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = _batch(data, B, T, gen, torch, dev)
            with accel.autocast(dev, amp_dtype):
                loss = model(x, y)[1]
            tot += float(loss.detach().float().cpu())
            accel.step_end(dev)
    model.train(was)
    return tot / n_batches


def _save_ckpt(path: Path, model, opt, scaler, step: int, meta: dict, dev, gen=None, extra=None) -> None:
    """중간 저장: 가중치·옵티마이저(학습률 포함)·스케일러·난수 상태. 이전 저장은 checkpoint.prev.pt로 남기고
    SHA-256을 checkpoint.json에 적는다 (손상되면 이전 저장으로 복구)."""
    import torch
    from . import accel

    path.mkdir(parents=True, exist_ok=True)
    state = {"model": accel.to_cpu(model.state_dict(), dev), "opt": accel.to_cpu(opt.state_dict(), dev),
             "scaler": scaler.state_dict() if scaler is not None else None, "step": step, "meta": meta,
             "py_rng": gen.getstate() if gen is not None else None, "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "extra": extra or {}}
    tmp = path / "checkpoint.pt.tmp"
    torch.save(state, tmp)
    cur, prev = path / "checkpoint.pt", path / "checkpoint.prev.pt"
    info_old = read_checkpoint_meta(path) or {}
    if cur.is_file():
        os.replace(cur, prev)
    os.replace(tmp, cur)
    info = {**meta, "step": step, "sha256": sha256_file(cur), "saved_at": datetime.now().isoformat(timespec="seconds")}
    if prev.is_file() and info_old.get("sha256"):
        info["prev"] = {"step": info_old.get("step"), "sha256": info_old.get("sha256")}
    tmpj = path / "checkpoint.json.tmp"
    tmpj.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmpj, path / "checkpoint.json")


def read_checkpoint_meta(ckpt_dir) -> dict | None:
    p = Path(ckpt_dir) / "checkpoint.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_checkpoint(ckpt_dir) -> tuple[dict, str | None]:
    """체크포인트 읽기 + SHA-256 확인. 손상됐으면 이전 저장(checkpoint.prev.pt)으로. 반환 (state, 안내)."""
    import torch
    d = Path(ckpt_dir)
    meta = read_checkpoint_meta(d) or {}
    cur = d / "checkpoint.pt"
    if cur.is_file() and (not meta.get("sha256") or sha256_file(cur) == meta["sha256"]):
        try:
            return torch.load(cur, map_location="cpu", weights_only=False), None
        except Exception:
            pass
    prev = d / "checkpoint.prev.pt"
    want = (meta.get("prev") or {}).get("sha256")
    if prev.is_file() and (not want or sha256_file(prev) == want):
        st = torch.load(prev, map_location="cpu", weights_only=False)
        return st, f"최근 체크포인트가 손상되어 이전 저장({st.get('step')}단계)에서 이어서 합니다."
    raise ValueError(f"이어서 할 SLM 체크포인트가 없거나 손상되었습니다: {d}")


def _restore_rng(st: dict, gen: random.Random) -> None:
    import torch
    try:
        if st.get("py_rng") is not None:
            gen.setstate(st["py_rng"])
        if st.get("torch_rng") is not None:
            torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
    except (TypeError, ValueError, RuntimeError):
        pass


class TrainMonitor:
    """NaN/Inf · 기울기 폭주/소실 감지, 초당 토큰, 최적 가중치, Early Stopping."""

    def __init__(self, patience: int = 0, max_bad: int = 20):
        self.patience, self.max_bad = int(patience or 0), max_bad
        self.bad_streak = self.nan_steps = self.explode = self.vanish = 0
        self.best_val, self.best_step, self.best_state, self.no_improve = None, None, None, 0
        self.notes: list[str] = []

    def check_loss(self, loss_value: float) -> bool:
        """유한하면 True. 연속으로 max_bad번 NaN/Inf면 오류."""
        if math.isfinite(loss_value):
            self.bad_streak = 0
            return True
        self.bad_streak += 1
        self.nan_steps += 1
        if self.bad_streak >= self.max_bad:
            raise RuntimeError(f"손실이 {self.bad_streak}단계 연속 NaN/Inf입니다. 학습률을 낮추거나(예: 절반) "
                               "정밀도를 바꿔(T4면 CPU나 bf16 장치) 체크포인트에서 이어서 하세요.")
        return False

    def check_grad(self, norm: float) -> None:
        if not math.isfinite(norm):
            return
        if norm > 100:
            self.explode += 1
            if self.explode == 10:
                self.notes.append("기울기 폭주가 자주 보였습니다 (기울기 크기 > 100). 학습률을 낮춰 보세요.")
        elif norm < 1e-7:
            self.vanish += 1
            if self.vanish == 50:
                self.notes.append("기울기 소실이 보였습니다 (기울기 크기 ≈ 0). 학습이 멈췄을 수 있습니다.")

    def on_eval(self, step: int, val: float | None, model) -> bool:
        """검증 손실 기록. 가장 좋으면 가중치를 CPU에 복사해 둔다. Early Stopping이면 True."""
        if val is None or not math.isfinite(val):
            return False
        if self.best_val is None or val < self.best_val - 1e-4:
            self.best_val, self.best_step, self.no_improve = val, step, 0
            self.best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            return False
        self.no_improve += 1
        return bool(self.patience) and self.no_improve >= self.patience


def probe_batch(model, T: int, B: int, accum: int, dev, amp_dtype, torch, max_batch: int = 512):
    """CUDA VRAM에 맞는 가장 큰 배치 찾기 (단계당 토큰 = B × 누적은 그대로). 반환 (배치, 누적, 안내)."""
    from . import accel
    total_tokens = B * accum
    best = B
    cand = B
    vocab = model.arch["vocab_size"]
    try:
        cap = torch.cuda.get_device_properties(dev).total_memory
    except Exception:
        return B, accum, ""
    while cand * 2 <= min(max_batch, total_tokens):
        cand *= 2
        try:
            torch.cuda.reset_peak_memory_stats(dev)
            x = torch.randint(0, vocab, (cand, T), device=dev)
            with accel.autocast(dev, amp_dtype):
                loss = model(x, x)[1]
            loss.backward()
            torch.cuda.synchronize(dev)
            peak = torch.cuda.max_memory_allocated(dev)
            model.zero_grad(set_to_none=True)
            del x, loss
            if peak > cap * 0.8:                       # 여유 20% (옵티마이저 상태·단편화)
                break
            best = cand
        except Exception as e:
            model.zero_grad(set_to_none=True)
            accel.empty_cache(dev)
            if accel.is_oom(e):
                break
            raise
    accel.empty_cache(dev)
    if best == B:
        return B, accum, ""
    na = max(1, total_tokens // best)
    return best, na, f"VRAM에 맞춰 배치를 {B}×누적{accum} → {best}×누적{na}로 바꿨습니다 (단계당 토큰 같음)."


def search_lr(arch, train_data, val_data, dev, dev_name, amp_dtype, use_scaler, B, T, seed, init_state=None,
              candidates=(3e-4, 6e-4, 1e-3, 2e-3), steps: int = 60, check_cancel=_noop) -> dict:
    """학습률 후보마다 짧게(steps단계) 학습해 검증 손실 비교 -> {"lr", "trials"}."""
    import torch
    from . import accel
    trials = {}
    vdata = val_data if val_data is not None and len(val_data) > T + 1 else train_data
    for lr in candidates:
        check_cancel()
        torch.manual_seed(seed)
        m = build_model(arch)
        if init_state is not None:
            m.load_state_dict(init_state["model"])
        m = m.to(dev).train()
        opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
        sc = accel.make_scaler(dev, use_scaler)
        g = random.Random(seed)
        ok = True
        for st in range(steps):
            for gp in opt.param_groups:
                gp["lr"] = lr * min(1.0, (st + 1) / 10)
            x, y = _batch(train_data, min(B, 16), T, g, torch, dev)
            with accel.autocast(dev, amp_dtype):
                loss = m(x, y)[1]
            opt.zero_grad(set_to_none=True)
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(opt)
            sc.update()
            accel.step_end(dev)
        v = _eval_loss(m, vdata, min(B, 16), T, 5, torch, dev, amp_dtype, dev_name, seed=99)
        trials[lr] = v if (v is not None and math.isfinite(v)) else float("inf")
        del m, opt
        accel.empty_cache(dev)
    best = min(trials, key=lambda k: trials[k])
    return {"lr": best, "trials": trials}


def train(data_dir, out_dir, arch: dict | None = None, *, epochs: float = 1.0, batch_size: int = 16,
          grad_accum: int = 4, lr: float = 3e-4, weight_decay: float = 0.1, warmup_ratio: float = 0.02,
          eval_every: int = 500, eval_batches: int = 20, device: str | None = None, threads: int | None = None,
          checkpoint_dir=None, checkpoint_minutes: float = 10, checkpoint_steps: int = 0, resume: bool = False,
          max_seconds: float | None = None, max_tokens: int | None = None, early_stop_patience: int = 0,
          grad_checkpointing: bool = False, init_from=None, seed: int = 0, progress=_noop,
          check_cancel=_noop, compile_model: str | bool = "auto", auto_batch: bool = True,
          ctx_schedule: bool | str = "auto", lr_search: bool = False) -> dict:
    """데이터 폴더(prepare 결과)로 SLM을 학습해 out_dir에 저장한다.

    속도·정확성 옵션:
    - compile_model: torch.compile ("auto" = CUDA에서만, 실패하면 일반 실행으로 돌아감)
    - auto_batch: CUDA에서 VRAM에 맞춰 배치를 키우고 누적 단계를 줄인다 (단계당 토큰 수는 그대로).
      학습 중 메모리가 부족하면 배치를 절반으로 줄이고 누적을 두 배로 해서 계속한다.
    - ctx_schedule: 문맥 길이 점진 확장 (앞 25%는 1/4, 다음 25%는 1/2, 나머지는 전체 문맥; "auto" = TPU 제외)
    - lr_search: 학습 전에 학습률 후보를 짧게 시험해 검증 손실이 가장 낮은 값을 쓴다.

    - init_from: 기존 SLM 모델 폴더에서 이어서 사전 학습(지속 사전 학습). 데이터는 같은 토크나이저여야 한다.
    - checkpoint_dir: checkpoint_minutes(시간) 또는 checkpoint_steps(단계)마다 중간 저장, resume=True면 이어서.
    - 검증 손실이 가장 낮았던 가중치를 model.pt로 저장한다(최적 가중치). early_stop_patience번 연속 나아지지
      않으면 멈춘다(0이면 끔). max_tokens: 학습할 최대 토큰 수.
    """
    import numpy as np
    import torch
    from . import accel

    ck_dir = Path(checkpoint_dir) if checkpoint_dir else None
    start_state, notes = None, []
    if resume:
        if not ck_dir:
            raise ValueError("이어서 할 SLM 체크포인트가 없습니다.")
        start_state, note = load_checkpoint(ck_dir)
        if note:
            notes.append(note)
        m = start_state["meta"]
        data_dir, arch = m["data_dir"], m["arch"]
        epochs, batch_size, grad_accum, lr = m["epochs"], m["batch_size"], m["grad_accum"], m["lr"]
        weight_decay, warmup_ratio, seed = m["weight_decay"], m["warmup_ratio"], m["seed"]
        init_from = None
    data_dir = Path(data_dir)
    meta_ds = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    init_state = None
    if init_from:
        init_state = load_weights(init_from)
        arch = dict(init_state["arch"])
        if int(arch["vocab_size"]) < int(meta_ds["vocab_size"]):
            raise ValueError("이어서 학습할 모델과 데이터의 토크나이저가 다릅니다. --tokenizer-from으로 데이터를 다시 만드세요.")
        notes.append(f"지속 사전 학습: {Path(init_from).name}에서 시작")
    arch = full_arch(arch or resolve_arch())
    if int(arch["vocab_size"]) < int(meta_ds["vocab_size"]):
        raise ValueError(f"모델 어휘({arch['vocab_size']})가 토크나이저 어휘({meta_ds['vocab_size']})보다 작습니다.")
    if int(arch["vocab_size"]) > int(meta_ds["vocab_size"]) and start_state is None and init_state is None:
        notes.append(f"자료가 적어 토크나이저 어휘가 {meta_ds['vocab_size']:,}개라 모델 어휘도 맞췄습니다 "
                     f"(요청 {int(arch['vocab_size']):,}).")
        arch["vocab_size"] = int(meta_ds["vocab_size"])
    check_arch(arch)

    if threads:
        torch.set_num_threads(max(1, int(threads)))
    dev_name, dev, dev_note = accel.pick(device)
    amp_dtype, use_scaler, prec = _precision(dev_name, dev)
    if dev_name == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True     # Ampere 이상에서 Tensor Core (T4는 fp16 Tensor Core)
        torch.backends.cudnn.allow_tf32 = True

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
    if max_tokens:
        total = max(1, min(total, int(max_tokens) // tokens_per_step))
    warmup = max(1, int(total * float(warmup_ratio)))

    if lr_search and start_state is None:                # 학습률 자동 탐색
        progress(0.0, "학습률 자동 탐색 중")
        found = search_lr(arch, train_data, val_data, dev, dev_name, amp_dtype, use_scaler, B, T, seed,
                          init_state=init_state, check_cancel=check_cancel)
        notes.append("학습률 자동 탐색: " + ", ".join(f"{k:g}→{v:.3f}" for k, v in found["trials"].items())
                     + f" · {found['lr']:g} 선택")
        lr = found["lr"]

    torch.manual_seed(seed)
    model = build_model(arch)
    if init_state is not None:
        model.load_state_dict(init_state["model"])
    model = model.to(dev)
    model.grad_ckpt = bool(grad_checkpointing)
    if auto_batch and dev_name == "cuda" and start_state is None:     # VRAM 기반 배치 자동 설정
        nb, na, bnote = probe_batch(model, T, B, accum, dev, amp_dtype, torch)
        if (nb, na) != (B, accum):
            notes.append(bnote)
            B, accum = nb, na
    use_compile = (compile_model is True or (compile_model == "auto" and dev_name == "cuda")) \
        and hasattr(torch, "compile")
    fwd = model
    if use_compile:
        try:
            fwd = torch.compile(model)
        except Exception as e:                           # 컴파일 준비 실패 → 일반 실행
            notes.append(f"torch.compile을 쓰지 못해 일반 실행으로 학습했습니다 ({type(e).__name__}).")
            use_compile, fwd = False, model
    sched = (ctx_schedule is True or (ctx_schedule == "auto" and dev_name != "tpu")) and T >= 128 \
        and start_state is None
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": float(weight_decay)}, {"params": no_decay, "weight_decay": 0.0}]
    fused = dev_name == "cuda"                    # Fused AdamW: CUDA에서만, 안 되면 일반 AdamW
    try:
        opt = torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, 0.95), eps=1e-8, fused=fused)
    except (TypeError, RuntimeError, ValueError):
        opt = torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, 0.95), eps=1e-8)
        fused = False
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
        _restore_rng(start_state, gen)
    run_meta = {"kind": "slm", "data_dir": str(data_dir), "arch": dict(arch), "epochs": float(epochs),
                "batch_size": B, "grad_accum": accum, "lr": float(lr), "weight_decay": float(weight_decay),
                "warmup_ratio": float(warmup_ratio), "seed": seed, "total_steps": total}

    params = count_params(arch)
    notes += [n for n in (dev_note,) if n]
    mon = TrainMonitor(early_stop_patience)
    progress(0.0, f"SLM 학습 시작: {params / 1e6:.1f}M 파라미터 · {dev_name} · {prec} · {total:,}단계"
                  + (f" ({step:,}단계부터 이어서)" if step else ""))
    loss_before = None
    if not step:
        loss_before = _eval_loss(model, val_data, min(B, 16), T, eval_batches, torch, dev, amp_dtype, dev_name)
        mon.on_eval(0, loss_before, model) if init_state is not None else None
    history, recent = [], []
    t0 = last_ck = time.time()
    step0, stopped_early, stop_reason = step, False, None
    saved_step = step
    tok_done = 0
    model.train()
    try:
        while step < total:
            check_cancel()
            cur_lr = _lr_at(step, total, float(lr), warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            frac = step / total
            T_cur = T if not sched else (max(32, T // 4) if frac < 0.25 else max(32, T // 2) if frac < 0.5 else T)
            B_cur = max(1, B * T // T_cur)                  # 짧은 문맥에서는 배치를 늘려 토큰 수를 맞춤
            opt.zero_grad(set_to_none=True)
            try:
                for _ in range(accum):
                    x, y = _batch(train_data, B_cur, T_cur, gen, torch, dev)
                    with accel.autocast(dev, amp_dtype):
                        loss = fwd(x, y)[1]
                    scaler.scale(loss / accum).backward()
            except Exception as e:
                if accel.is_oom(e) and B > 1:               # 메모리 부족 자동 대응
                    opt.zero_grad(set_to_none=True)
                    loss = None
                    accel.empty_cache(dev)
                    B, accum = max(1, B // 2), accum * 2
                    notes.append(f"메모리가 부족해 {step:,}단계에서 배치를 {B}(누적 {accum})로 줄였습니다.")
                    continue
                if use_compile and not getattr(train, "_compile_failed", False) and step == step0:
                    notes.append(f"torch.compile 실행 실패로 일반 실행으로 바꿨습니다 ({type(e).__name__}).")
                    use_compile, fwd = False, model
                    opt.zero_grad(set_to_none=True)
                    continue
                raise
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # GPU·TPU는 값을 읽을 때마다 동기화가 일어나 느려지므로 10단계마다만 읽는다
            sync = dev_name == "cpu" or step % 10 == 0 or step + 1 == total
            lv = float(loss.detach().float().cpu()) if sync else (recent[-1] if recent else 0.0)
            if mon.check_loss(lv) or use_scaler:      # fp16 스케일러는 inf 기울기 단계를 스스로 건너뛴다
                scaler.step(opt)
            scaler.update()
            accel.step_end(dev)
            if step % 10 == 0:
                mon.check_grad(float(gnorm))
            step += 1
            tok_done += tokens_per_step
            if step % 10 == 0 or step == total:
                recent.append(lv)
                recent = recent[-20:]
                el = max(1e-6, time.time() - t0)
                tps = tok_done / el
                eta = el / max(1, step - step0) * (total - step)
                progress(step / total, f"{step:,}/{total:,}단계 · loss {sum(recent) / len(recent):.3f} · "
                                       f"epoch {step * tokens_per_step / len(train_data):.2f} · "
                                       f"{tps:,.0f} 토큰/초 · 남은 시간 약 {int(eta // 60)}분")
            if eval_every and step % int(eval_every) == 0 and step < total:
                vl = _eval_loss(model, val_data, min(B, 16), T, eval_batches, torch, dev, amp_dtype, dev_name)
                history.append({"step": step, "val_loss": vl, "train_loss": sum(recent) / max(1, len(recent))})
                if mon.on_eval(step, vl, model):
                    stopped_early, stop_reason = True, f"검증 손실이 {mon.patience}번 연속 나아지지 않아 멈춤 (Early Stopping)"
                    break
            due_time = checkpoint_minutes and time.time() - last_ck >= float(checkpoint_minutes) * 60
            due_step = checkpoint_steps and step % int(checkpoint_steps) == 0
            if ck_dir and (due_time or due_step):
                _save_ckpt(ck_dir, model, opt, scaler, step, run_meta, dev, gen)
                last_ck, saved_step = time.time(), step
            if max_seconds and time.time() - t0 >= float(max_seconds):
                stopped_early, stop_reason = True, "최대 학습 시간에 도달"
                break
    except BaseException:
        if ck_dir and step > saved_step:
            try:
                _save_ckpt(ck_dir, model, opt, scaler, step, run_meta, dev, gen)
            except Exception:
                pass
        raise
    if stopped_early and ck_dir and stop_reason == "최대 학습 시간에 도달" and step > saved_step:
        _save_ckpt(ck_dir, model, opt, scaler, step, run_meta, dev, gen)

    final_val = _eval_loss(model, val_data, B, T, eval_batches, torch, dev, amp_dtype, dev_name)
    mon.on_eval(step, final_val, model)
    used_best = mon.best_state is not None and mon.best_step != step
    if used_best:                                   # 최적 가중치 자동 선택
        model.load_state_dict(mon.best_state)
        notes.append(f"검증 손실이 가장 낮았던 {mon.best_step:,}단계 가중치를 저장했습니다 "
                     f"({mon.best_val:.4f}, 마지막 {final_val:.4f}).")
    val_loss = mon.best_val if mon.best_val is not None else final_val
    test_loss = _eval_loss(model, test_data, B, T, eval_batches, torch, dev, amp_dtype, dev_name, seed=4321)
    if mon.nan_steps:
        notes.append(f"NaN/Inf 손실로 {mon.nan_steps}단계를 건너뛰었습니다.")
    notes += mon.notes
    if stop_reason:
        notes.append(stop_reason)
    el = max(1e-6, time.time() - t0)
    out = Path(out_dir)
    hashes = save_model(model, out)
    shutil.copy2(data_dir / "tokenizer.json", out / "tokenizer.json")
    info = {"kind": "slm", "stage": "pretrain", "arch": dict(arch), "preset": arch.get("preset") or "custom",
            "params": params, "device": dev_name, "precision": prec, "fused_adamw": fused, "compiled": use_compile,
            "ctx_schedule": bool(sched), "steps": step,
            "total_steps": total, "epochs_done": round(step * tokens_per_step / len(train_data), 3),
            "epochs": float(epochs), "batch_size": B, "grad_accum": accum, "lr": float(lr),
            "data_dir": str(data_dir), "tokens": meta_ds.get("tokens"), "vocab_size": meta_ds.get("vocab_size"),
            "val_loss_before": loss_before, "val_loss": val_loss, "val_loss_last": final_val, "test_loss": test_loss,
            "best_step": mon.best_step, "val_ppl": _ppl(val_loss), "test_ppl": _ppl(test_loss),
            "tokens_per_sec": round(tok_done / el, 1), "history": history, "seconds": round(el, 1),
            "stopped_early": stopped_early, "notes": notes, "sha256": hashes,
            "init": {"random_init": init_state is None, "seed": seed, "from": str(init_from) if init_from else None,
                     "external_weights": False, "external_tokenizer": False},
            "created_at": datetime.now().isoformat(timespec="seconds")}
    model.eval()
    tok = load_tokenizer(out / "tokenizer.json")
    info["samples"] = [{"prompt": p, "text": generate_text(model, tok, p, GenConfig(max_new=60), dev)["text"]}
                       for p in SAMPLE_PROMPTS]
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if ck_dir and (ck_dir / "checkpoint.pt").is_file() and stop_reason != "최대 학습 시간에 도달":
        shutil.rmtree(ck_dir, ignore_errors=True)
    progress(1.0, f"SLM 학습 완료 · 검증 loss {val_loss if val_loss is None else round(val_loss, 3)}")
    return info


def _ppl(loss):
    return round(math.exp(loss), 2) if loss is not None and loss < 20 else None


# ---------------------------------------------------------------------------
# 생성 엔진
# ---------------------------------------------------------------------------
class GenConfig:
    """생성 설정. temperature 0이면 Greedy. num_beams > 1이면 Beam Search(샘플링 설정 무시)."""
    FIELDS = {"max_new": (120, 1, 4096), "min_new": (0, 0, 4096), "temperature": (0.8, 0.0, 5.0),
              "top_k": (40, 0, 100000), "top_p": (0.95, 0.0, 1.0), "min_p": (0.0, 0.0, 1.0),
              "typical_p": (1.0, 0.0, 1.0), "repetition_penalty": (1.1, 1.0, 3.0),
              "frequency_penalty": (0.0, 0.0, 2.0), "presence_penalty": (0.0, 0.0, 2.0),
              "num_beams": (1, 1, 8), "no_repeat_ngram": (0, 0, 20), "seed": (None, None, None)}

    # 생성 프리셋: 사실 위주(정확) · 균형 · 창의. 프리셋 위에 따로 준 값이 우선한다.
    PRESETS = {"factual": {"temperature": 0.3, "top_p": 0.85, "top_k": 30, "repetition_penalty": 1.15},
               "balanced": {"temperature": 0.7, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.1},
               "creative": {"temperature": 1.0, "top_p": 0.95, "top_k": 80, "repetition_penalty": 1.05}}

    def __init__(self, **kw):
        preset = kw.pop("preset", None)
        if preset:
            if preset not in self.PRESETS:
                raise ValueError(f"알 수 없는 생성 프리셋: {preset} (factual, balanced, creative)")
            kw = {**self.PRESETS[preset], **{k: v for k, v in kw.items() if v not in (None, "")}}
        self.preset = preset
        for k, (default, lo, hi) in self.FIELDS.items():
            v = kw.get(k, default)
            if v in (None, "") and k != "seed":
                v = default
            if k != "seed":
                v = float(v) if isinstance(default, float) else int(float(v))
                v = max(lo, min(hi, v))
            setattr(self, k, v)
        stop = kw.get("stop") or []
        self.stop = [str(s) for s in (stop if isinstance(stop, (list, tuple)) else [stop]) if str(s)][:8]
        self.stop_ids = set(int(i) for i in (kw.get("stop_ids") or []))
        self.complete_sentence = bool(kw.get("complete_sentence", False))

    def to_dict(self):
        return {k: getattr(self, k) for k in self.FIELDS} | {"stop": self.stop}


def _apply_penalties(logits, counts: dict, cfg: GenConfig):
    import torch
    if not counts:
        return logits
    ids = torch.tensor(list(counts), device=logits.device)
    cnt = torch.tensor([counts[i] for i in counts], device=logits.device, dtype=logits.dtype)
    if cfg.repetition_penalty != 1.0:                # Repetition Penalty (곱셈)
        sel = logits[ids]
        logits[ids] = torch.where(sel > 0, sel / cfg.repetition_penalty, sel * cfg.repetition_penalty)
    if cfg.frequency_penalty:                        # Frequency Penalty (나온 횟수에 비례)
        logits[ids] -= cfg.frequency_penalty * cnt
    if cfg.presence_penalty:                         # Presence Penalty (나온 적 있으면 한 번)
        logits[ids] -= cfg.presence_penalty
    return logits


def _banned_ngram(seq: list[int], n: int) -> set:
    if n <= 0 or len(seq) < n:
        return set()
    prefix = tuple(seq[-(n - 1):]) if n > 1 else ()
    out = set()
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == prefix:
            out.add(seq[i + n - 1])
    return out


def token_dist(logits, cfg: GenConfig, counts: dict, banned=()):
    """마지막 위치 logits(1차원) -> 다음 토큰 확률 (Greedy면 가장 높은 토큰 1.0).
    Temperature · Top-K · Top-P · Min-P · Typical · 벌점 · 금지 토큰."""
    import torch
    logits = logits.float().clone()
    logits = _apply_penalties(logits, counts, cfg)
    for b in banned:
        if 0 <= b < logits.numel():
            logits[b] = -float("inf")
    if cfg.temperature <= 0:                         # Greedy Decoding
        out = torch.zeros_like(logits)
        out[int(torch.argmax(logits))] = 1.0
        return out
    logits = logits / cfg.temperature
    if cfg.top_k and cfg.top_k < logits.numel() and cfg.typical_p >= 1.0:
        # 빠른 길: Top-K 후보(수십 개)만으로 Min-P·Top-P 계산 (어휘 전체를 정렬하지 않음)
        v, idx = torch.topk(logits, cfg.top_k)              # 내림차순
        sp = torch.softmax(v, -1)
        if cfg.min_p > 0:
            sp = torch.where(sp < sp[0] * cfg.min_p, torch.zeros_like(sp), sp)
        if cfg.top_p < 1.0:
            cum = torch.cumsum(sp, 0) / sp.sum().clamp_min(1e-12)
            sp = torch.where(cum - sp / sp.sum().clamp_min(1e-12) > cfg.top_p, torch.zeros_like(sp), sp)
        out = torch.zeros_like(logits)
        tot = sp.sum()
        if float(tot) <= 0:
            out[int(idx[0])] = 1.0
            return out
        return out.scatter(0, idx, sp / tot)
    if cfg.top_k and cfg.top_k < logits.numel():
        v = torch.topk(logits, cfg.top_k).values[-1]
        logits[logits < v] = -float("inf")
    probs = torch.softmax(logits, -1)
    if cfg.min_p > 0:                                # Min-P: 가장 높은 확률 × min_p 미만 제거
        probs[probs < probs.max() * cfg.min_p] = 0
    if cfg.typical_p < 1.0:                          # Typical Sampling
        lp = torch.log(probs.clamp_min(1e-12))
        ent = -(probs * lp).sum()
        dev_ = (-lp - ent).abs()
        order = torch.argsort(dev_)
        cum = torch.cumsum(probs[order], 0)
        cut = int(torch.searchsorted(cum, torch.tensor(cfg.typical_p, device=cum.device))) + 1
        keep = torch.zeros_like(probs, dtype=torch.bool)
        keep[order[:cut]] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
    if cfg.top_p < 1.0:                              # Top-P (nucleus)
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, 0) / sp.sum().clamp_min(1e-12)
        drop = cum - sp / sp.sum().clamp_min(1e-12) > cfg.top_p
        sp[drop] = 0
        probs = torch.zeros_like(probs).scatter(0, si, sp)
    tot = probs.sum()
    if float(tot) <= 0:
        out = torch.zeros_like(probs)
        out[int(torch.argmax(logits))] = 1.0
        return out
    return probs / tot


def sample_next(logits, cfg: GenConfig, counts: dict, banned=(), gen=None) -> int:
    """마지막 위치 logits(1차원) -> 다음 토큰."""
    import torch
    p = token_dist(logits, cfg, counts, banned)
    if cfg.temperature <= 0:
        return int(torch.argmax(p))
    return int(torch.multinomial(p, 1, generator=gen))


_SENT_END = ("." , "?", "!", "。", "다.", "요.", "\n")


def _repeating(seq: list[int], min_len: int = 6, times: int = 3) -> bool:
    """같은 토큰 묶음이 끝에서 times번 연달아 반복되면 True (반복 문장 감지)."""
    n = len(seq)
    for L in range(min_len, min(64, n // times) + 1):
        tail = seq[-L:]
        if all(seq[n - L * (k + 1): n - L * k] == tail for k in range(1, times)):
            return True
    return False


def _prefill(model, ids: list[int], dev):
    """입력 전체를 한 번에 넣고 KV 캐시를 만든다. 문맥 길이를 넘으면 뒤쪽만."""
    import torch
    T = model.arch["seq_len"]
    ids = ids[-T:]
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    logits, _, cache = model(x)
    return logits[0, -1], cache, len(ids), ids


def _decode(tok, ids) -> str:
    try:
        return tok.decode(ids, errors="ignore")
    except TypeError:                                  # 다른 토크나이저
        return tok.decode(ids).replace("\ufffd", "")


def generate_stream(model, tok, prompt_ids: list[int], cfg: GenConfig, dev=None, stop_token_ids=(), draft=None):
    """토큰을 하나씩 만들며 (새 글 조각, 상태) 를 내보낸다. KV Cache 사용. 마지막에 ("", 통계)."""
    import torch
    dev = dev or next(model.parameters()).device
    if cfg.num_beams > 1:
        r = beam_search(model, tok, prompt_ids, cfg, dev, stop_token_ids)
        yield r["text"], {"done": True, **r["stats"]}
        return
    if draft is not None and not model.arch.get("window") and not draft.arch.get("window") \
            and draft.arch["vocab_size"] >= model.arch["vocab_size"] - 8:
        yield from generate_speculative(model, draft, tok, prompt_ids, cfg, dev, stop_token_ids)
        return
    eos = tok.token_to_id(EOS)
    stops = {eos, *stop_token_ids, *cfg.stop_ids}
    gen = None
    if cfg.seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed))
    T = model.arch["seq_len"]
    t0 = time.time()
    first = None
    new: list[int] = []
    counts: dict[int, int] = {}
    emitted = ""
    reason = "length"
    with torch.inference_mode():
        logits, cache, pos, ctx = _prefill(model, list(prompt_ids) or [tok.token_to_id(BOS)], dev)
        for i in range(cfg.max_new):
            banned = set(stops) if i < cfg.min_new else set()
            banned |= _banned_ngram(ctx + new, cfg.no_repeat_ngram)
            nxt = sample_next(logits.cpu() if logits.device.type != "cpu" else logits, cfg, counts, banned, gen)
            if first is None:
                first = time.time() - t0
            if nxt in stops:
                reason = "stop"
                break
            new.append(nxt)
            counts[nxt] = counts.get(nxt, 0) + 1
            text = _decode(tok, new)          # 깨진 바이트는 버리고, 반쯤 만든 글자는 다음 토큰에서 완성
            hit = next((s for s in cfg.stop if s in text), None)
            if hit:
                text = text[:text.index(hit)]
                reason = "stop_string"
            safe = text
            if len(safe) > len(emitted) and safe.startswith(emitted):
                yield safe[len(emitted):], {"done": False}
                emitted = safe
            if hit:
                break
            if _repeating(new):                     # 무한 반복 방지
                reason = "repeat"
                break
            if pos + 1 >= T:                        # 문맥이 가득 차면 뒤쪽 절반으로 다시 시작
                keep = (ctx + new)[-(T // 2):]
                logits, cache, pos, _ = _prefill(model, keep, dev)
                continue
            x = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            out, _, cache = model(x, cache=cache, pos=pos)
            logits = out[0, -1]
            pos += 1
        if cfg.complete_sentence and reason == "length":          # 문장 중간 종료 방지: 문장 끝까지 잘라냄
            text = _decode(tok, new)
            cut = max(text.rfind(e) + len(e) for e in _SENT_END if e in text) if any(e in text for e in _SENT_END) else -1
            if cut > 0 and cut < len(text):
                emitted = text[:cut]
    el = max(1e-6, time.time() - t0)
    yield "", {"done": True, "text": emitted, "tokens": len(new), "finish_reason": reason,
               "tokens_per_sec": round(len(new) / el, 1), "first_token_sec": round(first or el, 3),
               "seconds": round(el, 3)}


def generate_text(model, tok, prompt, cfg: GenConfig | None = None, dev=None, stop_token_ids=(), draft=None) -> dict:
    """한 번에 생성 -> {"text", "stats"}. prompt는 글 또는 토큰 목록."""
    cfg = cfg or GenConfig()
    ids = tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
    parts, stats = [], {}
    for piece, st in generate_stream(model, tok, ids, cfg, dev, stop_token_ids, draft):
        if st.get("done"):
            stats = st
        else:
            parts.append(piece)
    text = stats.pop("text", None)
    return {"text": text if text is not None else "".join(parts), "stats": stats}


def _trim_cache(cache, n: int):
    return [(k[:, :, :n], v[:, :, :n]) for k, v in cache] if cache is not None else None


def generate_speculative(model, draft, tok, prompt_ids: list[int], cfg: GenConfig, dev=None, stop_token_ids=(),
                         k: int = 4):
    """Speculative Decoding: 작은 보조 모델(draft)이 k개를 먼저 추측하고 본 모델이 한 번에 확인한다.
    받아들이기/다시 뽑기 규칙으로 본 모델이 혼자 만든 것과 같은 분포를 유지한다 (Greedy면 결과가 똑같다).
    generate_stream과 같은 (조각, 상태)를 내보내고, 마지막 상태에 수락률(accept_rate)을 넣는다."""
    import torch
    dev = dev or next(model.parameters()).device
    ddev = next(draft.parameters()).device
    eos = tok.token_to_id(EOS)
    stops = {eos, *stop_token_ids, *cfg.stop_ids}
    gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed)) if cfg.seed is not None else None
    T = min(model.arch["seq_len"], draft.arch["seq_len"])
    t0 = time.time()
    first = None
    new: list[int] = []
    counts: dict[int, int] = {}
    emitted, reason = "", "length"
    proposed = accepted = 0

    def prefill(ids):
        ids = ids[-(T - k - 2):] if len(ids) > T - k - 2 else ids
        head, last = ids[:-1], ids[-1]
        tc = dc = None
        if head:
            with torch.no_grad():
                tc = model(torch.tensor([head], device=dev))[2]
                dc = draft(torch.tensor([head], device=ddev))[2]
        return tc, dc, len(head), last

    def rand():
        return float(torch.rand(1, generator=gen)) if gen is not None else float(torch.rand(1))

    def pick(p):
        if cfg.temperature <= 0:
            return int(torch.argmax(p))
        return int(torch.multinomial(p, 1, generator=gen))

    ctx = list(prompt_ids) or [tok.token_to_id(BOS)]
    tc, dc, pos, last = prefill(ctx)
    done = False
    with torch.no_grad():
        while not done and len(new) < cfg.max_new:
            if pos + k + 2 >= T:                          # 문맥이 차면 뒤쪽으로 다시 채움
                tc, dc, pos, last = prefill((ctx + new)[-(T // 2):])
            n_prop = min(k, cfg.max_new - len(new))
            # 1) 보조 모델이 n_prop개 추측
            xs, qs = [], []
            cnt_d = dict(counts)                              # 벌점 횟수는 한 토큰씩 갱신 (보통 생성과 같게)
            out, _, dc = draft(torch.tensor([[last]], device=ddev), cache=dc, pos=pos)
            lg = out[0, -1]
            for i in range(n_prop):
                banned = set(stops) if len(new) + i < cfg.min_new else set()
                banned |= _banned_ngram(ctx[-T:] + new + xs, cfg.no_repeat_ngram)
                q = token_dist(lg.cpu(), cfg, cnt_d, banned)
                x = pick(q)
                xs.append(x)
                qs.append(q)
                cnt_d[x] = cnt_d.get(x, 0) + 1
                if i < n_prop - 1:
                    out, _, dc = draft(torch.tensor([[x]], device=ddev), cache=dc, pos=pos + 1 + i)
                    lg = out[0, -1]
            # 2) 본 모델이 [last, x1..xn]을 한 번에 확인
            out, _, tc_new = model(torch.tensor([[last] + xs], device=dev), cache=tc, pos=pos)
            L = out[0]
            n_acc, extra = 0, None
            cnt_v = dict(counts)
            for i, x in enumerate(xs):
                banned = set(stops) if len(new) + i < cfg.min_new else set()
                banned |= _banned_ngram(ctx[-T:] + new + xs[:i], cfg.no_repeat_ngram)
                p = token_dist(L[i].cpu(), cfg, cnt_v, banned)
                q = qs[i]
                if rand() < min(1.0, float(p[x]) / max(1e-12, float(q[x]))):
                    n_acc += 1
                    cnt_v[x] = cnt_v.get(x, 0) + 1
                    continue
                resid = (p - q).clamp_min(0)                 # 거절: 차이 분포에서 다시 뽑기
                extra = pick(resid / resid.sum()) if float(resid.sum()) > 0 else pick(p)
                break
            if extra is None:                                # 모두 받아들임: 본 모델로 하나 더
                banned = set(stops) if len(new) + n_acc < cfg.min_new else set()
                banned |= _banned_ngram(ctx[-T:] + new + xs, cfg.no_repeat_ngram)
                extra = pick(token_dist(L[n_acc].cpu(), cfg, cnt_v, banned))
            proposed += len(xs)
            accepted += n_acc
            block = xs[:n_acc] + [extra]
            # 캐시 되돌리기: 본 모델·보조 모델 모두 last + 받아들인 토큰까지
            keep = pos + 1 + n_acc
            tc = _trim_cache(tc_new, keep)
            if n_acc == n_prop and n_prop > 0:               # 보조 모델은 마지막 추측을 아직 안 넣었다
                _, _, dc = draft(torch.tensor([[xs[-1]]], device=ddev), cache=dc, pos=pos + n_prop)
            dc = _trim_cache(dc, keep)
            pos = keep
            for t in block:
                if first is None:
                    first = time.time() - t0
                if t in stops:
                    reason, done = "stop", True
                    break
                new.append(t)
                counts[t] = counts.get(t, 0) + 1
                if len(new) >= cfg.max_new:
                    done = True
                    break
                if _repeating(new):                          # 한 토큰씩 확인해 보통 생성과 같은 곳에서 멈춤
                    reason, done = "repeat", True
                    break
            last = block[-1]
            text = _decode(tok, new)
            hit = next((s_ for s_ in cfg.stop if s_ in text), None)
            if hit:
                text, reason, done = text[:text.index(hit)], "stop_string", True
            if len(text) > len(emitted) and text.startswith(emitted):
                yield text[len(emitted):], {"done": False}
                emitted = text
    el = max(1e-6, time.time() - t0)
    yield "", {"done": True, "text": emitted, "tokens": len(new), "finish_reason": reason,
               "tokens_per_sec": round(len(new) / el, 1), "first_token_sec": round(first or el, 3),
               "seconds": round(el, 3), "speculative": True,
               "accept_rate": round(accepted / max(1, proposed), 3)}


def beam_search(model, tok, prompt_ids, cfg: GenConfig, dev, stop_token_ids=()) -> dict:
    """Beam Search (캐시 없이, 작은 모델용). 길이로 나눈 로그확률이 가장 높은 후보."""
    import torch
    t0 = time.time()
    T = model.arch["seq_len"]
    eos = tok.token_to_id(EOS)
    stops = {eos, *stop_token_ids, *cfg.stop_ids}
    beams = [(0.0, list(prompt_ids) or [tok.token_to_id(BOS)], [])]
    done = []
    with torch.no_grad():
        for i in range(cfg.max_new):
            cand = []
            for score, ctx, new in beams:
                x = torch.tensor([(ctx + new)[-T:]], dtype=torch.long, device=dev)
                lp = torch.log_softmax(model(x)[0][0, -1].float(), -1)
                if cfg.repetition_penalty != 1.0 and new:
                    for t in set(new):
                        lp[t] -= math.log(cfg.repetition_penalty)
                for b in _banned_ngram(ctx + new, cfg.no_repeat_ngram):
                    lp[b] = -float("inf")
                if i < cfg.min_new:
                    for s in stops:
                        if 0 <= s < lp.numel():
                            lp[s] = -float("inf")
                v, ix = torch.topk(lp, cfg.num_beams)
                for val, t in zip(v.tolist(), ix.tolist()):
                    if t in stops:
                        done.append(((score + val) / max(1, len(new)), new))
                    else:
                        cand.append((score + val, ctx, new + [t]))
            if not cand:
                break
            cand.sort(key=lambda c: c[0] / len(c[2]), reverse=True)
            beams = cand[:cfg.num_beams]
            if len(done) >= cfg.num_beams:
                break
    done += [(s / max(1, len(n)), n) for s, _, n in beams]
    best = max(done, key=lambda d: d[0])[1] if done else []
    el = max(1e-6, time.time() - t0)
    return {"text": _decode(tok, best), "stats": {"tokens": len(best), "finish_reason": "beam", "seconds": round(el, 3),
                                                "tokens_per_sec": round(len(best) / el, 1)}}


_CACHE: dict = {}
_LOCK = threading.Lock()


def load(model_dir, int8: bool = False):
    """모델 불러오기 (최근 것 캐시). int8=True면 CPU 동적 양자화(Linear → qint8) 모델."""
    key = str(Path(model_dir).resolve()) + ("#int8" if int8 else "")
    if int8:
        with _LOCK:
            if key in _CACHE:
                return _CACHE[key]
        import copy
        import torch
        m, tok = load(model_dir)
        try:
            import warnings
            qd = getattr(getattr(torch, "ao", torch), "quantization").quantize_dynamic
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                qm = qd(copy.deepcopy(m).cpu().eval(), {torch.nn.Linear}, dtype=torch.qint8)
        except (AttributeError, RuntimeError, ImportError, NotImplementedError):   # INT8을 못 쓰는 torch → FP32
            qm = m
        with _LOCK:
            if len(_CACHE) >= 4:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = (qm, tok)
        return qm, tok
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        st = load_weights(model_dir)
        model = build_model(st["arch"])
        model.load_state_dict(st["model"])
        model.eval()
        tok = load_tokenizer(Path(model_dir) / "tokenizer.json")
        if len(_CACHE) >= 4:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = (model, tok)
        return model, tok


def generate(model_dir, prompt: str, max_new: int = 120, temperature: float = 0.8, top_k: int = 40, **kw) -> str:
    model, tok = load(model_dir)
    return generate_text(model, tok, prompt, GenConfig(max_new=max_new, temperature=temperature, top_k=top_k, **kw))["text"]
