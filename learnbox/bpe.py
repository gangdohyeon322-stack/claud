"""자체 바이트 수준 BPE 토크나이저 (외부 패키지 없이 순수 파이썬).

- 기본 어휘: 특수 토큰 4개(<pad> <unk> <bos> <eos>) + 바이트 256개, 그 뒤로 학습한 병합(merge)
- 사전 분할: 한글·라틴 문자·숫자(최대 3자리)·기호 묶음 단위, 앞 공백은 낱말에 붙인다 (GPT-2 방식과 비슷)
- 학습: 낱말 빈도를 센 뒤 가장 잦은 바이트 쌍을 차례로 병합 (힙 + 증분 갱신)
- 인코딩: 낱말별 결과를 캐시해 큰 말뭉치도 빠르게 처리
저장 형식(tokenizer.json): {"type": "learnbox-bpe", "version": 1, "specials": [...], "merges": [[a, b], ...]}
"""
from __future__ import annotations

import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
N_SPECIAL = len(SPECIALS)
# 대화(SFT)용 특수 토큰: 병합 뒤, 어휘 맨 끝에 붙는다 (예전 토크나이저 파일을 읽을 때도 자동으로 붙임)
CHAT_SPECIALS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
BYTE0 = N_SPECIAL                       # 바이트 b의 id = BYTE0 + b
FIRST_MERGE = BYTE0 + 256

_PAT = re.compile(r" ?[가-힣ㄱ-ㅎㅏ-ㅣ]+| ?[A-Za-zÀ-ÿ]+| ?[0-9]{1,3}| ?[^\sA-Za-zÀ-ÿ0-9가-힣ㄱ-ㅎㅏ-ㅣ]+|\s+(?!\S)|\s+")


def pre_tokenize(text: str) -> list[str]:
    return _PAT.findall(text)


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None, specials: list[str] | None = None,
                 extras: list[str] | None = None):
        self.specials = list(specials or SPECIALS)
        self.merges = [tuple(m) for m in (merges or [])]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.vocab: list[bytes] = [b""] * N_SPECIAL + [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.extras = list(CHAT_SPECIALS if extras is None else extras)
        self.extra_ids = {t: len(self.vocab) + i for i, t in enumerate(self.extras)}
        self._extra_re = re.compile("(" + "|".join(re.escape(t) for t in self.extras) + ")") if self.extras else None
        self._cache: dict[str, list[int]] = {}

    # --- 정보 ---
    def get_vocab_size(self) -> int:
        return len(self.vocab) + len(self.extras)

    def token_to_id(self, token: str) -> int | None:
        if token in self.extra_ids:
            return self.extra_ids[token]
        return self.specials.index(token) if token in self.specials else None

    # --- 인코딩/디코딩 ---
    def _bpe(self, word: str) -> list[int]:
        got = self._cache.get(word)
        if got is not None:
            return got
        ids = [BYTE0 + b for b in word.encode("utf-8")]
        ranks = self.ranks
        while len(ids) > 1:
            best, best_i = None, -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            new_id = FIRST_MERGE + best
            pair = self.merges[best]
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self._cache) < 2_000_000:
            self._cache[word] = ids
        return ids

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """글 -> 토큰 번호. allow_special=True면 '<|user|>' 같은 대화 특수 토큰 글자를 특수 토큰으로 바꾼다
        (사전 학습 자료에서는 끄고, 대화 틀을 만들 때만 켠다)."""
        text = unicodedata.normalize("NFC", str(text or ""))
        out: list[int] = []
        parts = self._extra_re.split(text) if (allow_special and self._extra_re) else [text]
        for part in parts:
            if allow_special and part in self.extra_ids:
                out.append(self.extra_ids[part])
                continue
            for w in pre_tokenize(part):
                out.extend(self._bpe(w))
        return out

    def encode_batch(self, texts) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def decode(self, ids, keep_special: bool = False, errors: str = "replace") -> str:
        parts, n = [], len(self.vocab)
        for i in ids:
            i = int(i)
            if N_SPECIAL <= i < n:
                parts.append(self.vocab[i])
            elif keep_special and n <= i < n + len(self.extras):
                parts.append(self.extras[i - n].encode())
        return b"".join(parts).decode("utf-8", errors=errors)

    # --- 저장/불러오기 ---
    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"type": "learnbox-bpe", "version": 2, "specials": self.specials,
                                          "extras": self.extras, "merges": [list(m) for m in self.merges]}),
                              encoding="utf-8")

    @classmethod
    def from_file(cls, path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("type") != "learnbox-bpe":
            raise ValueError(f"LearnBox BPE 토크나이저 파일이 아닙니다: {path}")
        return cls(d["merges"], d.get("specials"), d.get("extras"))


def train(texts, vocab_size: int = 8192, min_frequency: int = 2, max_words: int = 600_000,
          progress=None, check_cancel=None) -> BPETokenizer:
    """texts로 BPE 병합을 학습한다. vocab_size = 특수 4 + 바이트 256 + 병합 수 + 대화 특수 토큰 4."""
    n_merges = int(vocab_size) - FIRST_MERGE - len(CHAT_SPECIALS)
    if n_merges < 0:
        raise ValueError(f"어휘 크기는 {FIRST_MERGE + len(CHAT_SPECIALS)} 이상이어야 합니다.")
    freq = Counter()
    for t in texts:
        freq.update(pre_tokenize(unicodedata.normalize("NFC", str(t or ""))))
    if len(freq) > max_words:                          # 드문 낱말은 병합 학습에 거의 영향이 없다
        freq = Counter(dict(freq.most_common(max_words)))
    words = [[BYTE0 + b for b in w.encode("utf-8")] for w in freq]
    counts = list(freq.values())
    del freq

    pair_count: dict[tuple[int, int], int] = defaultdict(int)
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, sym in enumerate(words):
        c = counts[wi]
        for i in range(len(sym) - 1):
            p = (sym[i], sym[i + 1])
            pair_count[p] += c
            where[p].add(wi)
    heap = [(-c, p) for p, c in pair_count.items()]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    while len(merges) < n_merges and heap:
        negc, pair = heapq.heappop(heap)
        cur = pair_count.get(pair, 0)
        if cur <= 0:
            continue
        if -negc != cur:                              # 낡은 항목: 지금 값으로 다시 넣는다
            heapq.heappush(heap, (-cur, pair))
            continue
        if cur < min_frequency:
            break
        new_id = FIRST_MERGE + len(merges)
        merges.append(pair)
        a, b = pair
        changed = set()
        for wi in list(where.get(pair, ())):
            sym = words[wi]
            c = counts[wi]
            if len(sym) < 2:
                continue
            for i in range(len(sym) - 1):             # 이 낱말의 기존 쌍을 모두 뺀다
                p = (sym[i], sym[i + 1])
                pair_count[p] -= c
                changed.add(p)
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            words[wi] = out
            for i in range(len(out) - 1):             # 새 쌍을 더한다
                p = (out[i], out[i + 1])
                pair_count[p] += c
                where[p].add(wi)
                changed.add(p)
        pair_count.pop(pair, None)
        where.pop(pair, None)
        for p in changed:
            c = pair_count.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                pair_count.pop(p, None)
        if len(merges) % 200 == 0:
            if check_cancel:
                check_cancel()
            if progress:
                progress(len(merges) / max(1, n_merges))
    return BPETokenizer(merges)
