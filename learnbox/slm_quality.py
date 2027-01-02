"""사전 학습 자료 품질 관리: 저품질 문서 제거 · 유사 문서(거의 같은 글) 제거 · 언어 감지.

- 저품질: 글자(한글·라틴) 비율이 낮음(기호·숫자 덩어리), 숫자 표, 목차·표처럼 짧은 줄만 있음,
  같은 줄 반복, 같은 글자 연속 반복, 깨진 글자(�)가 많음.
- 유사 문서: 낱말 3-gram MinHash(64개) + LSH(16밴드 × 4)로 후보를 찾고, 추정 Jaccard가 threshold 이상이면
  뒤에 나온 문서를 뺀다. numpy가 없으면 건너뛴다.
- 언어 감지: 글자 중 한글 비율로 ko / en / mixed / other.
"""
from __future__ import annotations

import re
import zlib
from collections import Counter

_LETTER = re.compile(r"[A-Za-z가-힣]")
_HANGUL = re.compile(r"[가-힣]")
_LATIN = re.compile(r"[A-Za-z]")
_DIGIT = re.compile(r"\d")
_RUN = re.compile(r"(.)\1{9,}")
_WORD = re.compile(r"\w+")


def language(text: str) -> str:
    h, l = len(_HANGUL.findall(text)), len(_LATIN.findall(text))
    if h + l == 0:
        return "other"
    r = h / (h + l)
    return "ko" if r >= 0.7 else "en" if r <= 0.1 else "mixed"


def quality_issues(text: str) -> list[str]:
    """문서의 품질 문제 목록 (빈 목록이면 통과)."""
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return ["빈 문서"]
    out = []
    letters = len(_LETTER.findall(text))
    if letters / n < 0.5:
        out.append("기호·숫자 많음")
    if len(_DIGIT.findall(text)) / n > 0.3:
        out.append("숫자 표")
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 8 and sum(len(ln) for ln in lines) / len(lines) < 12:
        out.append("목차·표 모양")
    if len(lines) >= 6:
        top = Counter(lines).most_common(1)[0][1]
        if top / len(lines) > 0.3:
            out.append("같은 줄 반복")
    if len(_RUN.findall(text)) >= 3:
        out.append("같은 글자 반복")
    if text.count("\ufffd") / n > 0.001:
        out.append("깨진 글자")
    return out


def _shingles(text: str, n: int = 3, cap: int = 3000) -> list[int]:
    w = _WORD.findall(text.lower())
    if len(w) < n:
        w = w + [""] * (n - len(w))
    return list({zlib.crc32(" ".join(w[i:i + n]).encode("utf-8")) for i in range(min(len(w) - n + 1, cap))})


def near_duplicates(docs: list[str], threshold: float = 0.8, num_perm: int = 64, bands: int = 16,
                    seed: int = 1, check_cancel=None) -> set[int]:
    """거의 같은 문서의 번호(뒤에 나온 쪽) 집합."""
    try:
        import numpy as np
    except ImportError:
        return set()
    rows = num_perm // bands
    rng = np.random.default_rng(seed)
    a = rng.integers(1, np.iinfo(np.uint64).max, num_perm, dtype=np.uint64) | np.uint64(1)   # 홀수 곱
    b = rng.integers(0, np.iinfo(np.uint64).max, num_perm, dtype=np.uint64)
    shift = np.uint64(32)
    sigs = np.empty((len(docs), num_perm), dtype=np.uint64)
    for i, d in enumerate(docs):
        if check_cancel and i % 2000 == 0:
            check_cancel()
        h = np.asarray(_shingles(d), dtype=np.uint64)
        # multiply-shift 해시: (a·h + b) mod 2^64 의 위쪽 32비트 (uint64 곱은 2^64에서 자연히 돌아감)
        with np.errstate(over="ignore"):
            v = (a[:, None] * h[None, :] + b[:, None]) >> shift
        sigs[i] = v.min(axis=1)
    buckets: dict = {}
    dup: set[int] = set()
    for i in range(len(docs)):
        if i in dup:
            continue
        cands = set()
        for bi in range(bands):
            key = (bi, sigs[i, bi * rows:(bi + 1) * rows].tobytes())
            if key in buckets:
                cands.update(buckets[key])
            buckets.setdefault(key, []).append(i)
        for j in cands:
            if j != i and j not in dup and float((sigs[i] == sigs[j]).mean()) >= threshold:
                dup.add(i)                 # i가 뒤에 나왔다
                break
    return dup


def filter_docs(docs: list[str], quality: bool = True, near_dup: bool = True, threshold: float = 0.8,
                check_cancel=None) -> tuple[list[str], dict]:
    """품질 필터 + 유사 문서 제거 -> (남은 문서, 통계)."""
    st = {"low_quality": 0, "near_duplicates": 0, "reasons": {}, "languages": {}}
    kept = []
    for d in docs:
        issues = quality_issues(d) if quality else []
        if issues:
            st["low_quality"] += 1
            for r in issues:
                st["reasons"][r] = st["reasons"].get(r, 0) + 1
            continue
        kept.append(d)
    if near_dup and len(kept) > 1:
        dup = near_duplicates(kept, threshold, check_cancel=check_cancel)
        st["near_duplicates"] = len(dup)
        kept = [d for i, d in enumerate(kept) if i not in dup]
    for d in kept:
        lg = language(d)
        st["languages"][lg] = st["languages"].get(lg, 0) + 1
    return kept, st
