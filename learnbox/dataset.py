"""수집 자료 -> 학습용 말뭉치(JSONL)."""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path


def build_corpus(db, out_dir: Path, holdout: float = 0.05, seed: int = 0) -> dict:
    rows = [r for r in db.iter_chunks() if len(r["content"]) >= 50]
    if not rows:
        raise ValueError("학습할 자료가 없습니다. 먼저 수집하세요.")
    rnd = random.Random(seed)
    # 한 문서의 조각이 학습과 평가 양쪽에 들어가면 독립 평가가 아니다.
    # 내용이 정확히 같은 조각을 공유하는 문서도 같은 그룹으로 묶는다.
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        parent[find(a)] = find(b)
    docs, texts = {}, {}
    for i, row in enumerate(rows):
        for index, key in ((docs, row.get("doc_id")), (texts, " ".join(row["content"].split()))):
            if key is not None:
                if key in index:
                    union(i, index[key])
                else:
                    index[key] = i
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row)
    groups = list(groups.values())
    rnd.shuffle(groups)
    n_groups = min(len(groups) - 1, max(1, round(len(groups) * holdout))) if len(groups) > 1 else 0
    evaluation = [r for g in groups[:n_groups] for r in g]
    training = [r for g in groups[n_groups:] for r in g]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"corpus-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train.jsonl", training), ("eval.jsonl", evaluation)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"text": r["content"], "title": r["title"], "url": r["url"]}, ensure_ascii=False) + "\n")
    return {"dir": str(out), "train": len(training), "eval": len(evaluation),
            "eval_independent": bool(evaluation), "chars": sum(len(r["content"]) for r in rows)}


def load_texts(path: str | Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f if line.strip()]

