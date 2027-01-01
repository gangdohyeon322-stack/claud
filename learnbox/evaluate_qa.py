"""고정된 질문과 근거로 기반 모델과 LoRA 답변을 나란히 기록한다.

JSONL 행: {"question": "...", "contexts": [{"title": "...", "content": "..."}],
           "reference": "..."}. 정답 평가는 사람이 결과를 보고 수행한다.
"""
import argparse
import json
from pathlib import Path


def compare(rows, generate, base_model, adapter_dir):
    results = []
    for row in rows:
        question = row.get("question", "").strip()
        contexts = row.get("contexts")
        if not question or not isinstance(contexts, list) or not contexts:
            raise ValueError("각 질문에는 question과 비어 있지 않은 contexts 목록이 필요합니다.")
        before = generate(question, contexts, base_model=base_model, adapter_dir=None)
        after = generate(question, contexts, base_model=base_model, adapter_dir=adapter_dir)
        results.append({"question": question, "contexts": contexts, "reference": row.get("reference", ""),
                        "before": before, "after": after})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", help="독립 평가 질문 JSONL")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from .train_pc import answer
    with open(args.questions, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("평가 질문이 없습니다.")
    results = compare(rows, answer, args.base_model, args.adapter)
    with open(args.output, "x", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
