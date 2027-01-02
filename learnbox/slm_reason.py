"""자체 언어 모델의 추론 모드 (실험 기능). 외부 AI 없이 모델 혼자 여러 번 생각해 고른다.

모드별 후보 수: Instant 1 · Thinking Low 2 · Medium 4 · High 8 · Extra High 12 · Auto(난이도 자동 판단).
과정:
1) 서로 다른 난수로 답변 후보를 만든다 (추론 토큰 예산 · 최대 시간 · 반복 횟수 제한).
2) 각 후보를 점수 매긴다: 모델 자신의 평균 로그확률(자신감) + 최종 답 다수결(자기 일관성)
   - 자체 오류 감지(반복·빈 답·깨진 글자·답 표시 없음) 감점 + 계산식 질문은 직접 계산해 맞는 후보 가점(자체 검증).
3) 앞의 후보들이 같은 답으로 모이면 나머지를 만들지 않는다 (불필요한 추론 조기 종료).
4) 표가 갈리고 자신감이 낮으면 '확실하지 않다'고 표시하고, 아주 낮으면 답을 보류할 수 있다.
"""
from __future__ import annotations

import math
import re
import time

from . import slm, slm_chat, slm_tasks

MODES = {"instant": {"n": 1, "label": "Instant"},
         "low": {"n": 2, "label": "Thinking Low"},
         "medium": {"n": 4, "label": "Thinking Medium"},
         "high": {"n": 8, "label": "Thinking High"},
         "xhigh": {"n": 12, "label": "Thinking Extra High"}}
MODE_NAMES = tuple(MODES) + ("auto",)
_HARD = ("왜", "어떻게", "비교", "증명", "계산", "단계", "코드", "알고리즘", "원인", "분석", "차이", "만약", "설명")
_EXPR = re.compile(r"^[\d\s+\-*/().]+$")


def difficulty(question: str) -> dict:
    """문제 난이도 자동 판단 (0~1): 길이 · 숫자·연산 기호 · 추론 낱말 · 조건 수."""
    q = str(question or "")
    s = min(1.0, len(q) / 300) * 0.3
    s += min(0.3, len(re.findall(r"\d+", q)) * 0.06)
    s += min(0.2, len(re.findall(r"[+\-*/×÷=]", q)) * 0.05)
    s += min(0.3, sum(q.count(k) for k in _HARD) * 0.1)
    s += min(0.2, (q.count(",") + q.count("그리고") + q.count("면")) * 0.04)
    s = round(min(1.0, s), 3)
    mode = "instant" if s < 0.15 else "low" if s < 0.3 else "medium" if s < 0.5 else "high"
    return {"score": s, "mode": mode}


def score_sequence(model, prompt_ids: list[int], cand_ids: list[int]) -> float:
    """후보 토큰의 평균 로그확률 (모델 자신감)."""
    import torch
    if not cand_ids:
        return -99.0
    T = model.arch["seq_len"]
    ids = (list(prompt_ids) + list(cand_ids))[-(T + 1):]
    n = min(len(cand_ids), len(ids) - 1)
    dev = next(model.parameters()).device
    x = torch.tensor([ids[:-1]], device=dev)
    with torch.no_grad():
        lp = torch.log_softmax(model(x)[0][0].float(), -1)
    tgt = torch.tensor(ids[1:], device=dev)
    tok_lp = lp.gather(1, tgt[:, None])[:, 0][-n:]
    return float(tok_lp.mean())


def _expr_answer(question: str) -> str | None:
    """'12 * 3 + 4 는 얼마야?' 같은 계산식 질문이면 직접 계산한 값 (숫자·+-*/()만 허용)."""
    q = re.sub(r"(는|은)?\s*(얼마|몇)[^\d]*$", "", str(question or "")).strip().rstrip("=?").strip()
    q = q.replace("×", "*").replace("÷", "/")
    if not q or not _EXPR.match(q) or len(q) > 80 or "**" in q:
        return None
    try:
        v = eval(q, {"__builtins__": {}}, {})       # 위 정규식으로 숫자와 사칙연산 기호만 남은 식
    except Exception:
        return None
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        v = int(v) if v == int(v) else round(v, 6)
    return str(v)


def _problems(text: str, stats: dict) -> list[str]:
    out = []
    if not text.strip():
        out.append("빈 답변")
    if "\ufffd" in text:
        out.append("깨진 글자")
    if stats.get("finish_reason") == "repeat":
        out.append("반복")
    return out


def _norm(text: str) -> str:
    a = slm_tasks.extract_answer(text) if "답" in text else None
    return a if a is not None else re.sub(r"\s+", " ", text.strip())[:80]


def reason(model, tok, messages: list[dict], system: str | None, cfg=None, mode: str = "auto",
           max_seconds: float = 60.0, token_budget: int | None = None, show_process: bool = False,
           abstain: bool = False, on_event=None) -> dict:
    """추론 모드로 답한다 -> {"answer","mode","uncertain","abstained","candidates"(show_process),"stats"}."""
    cfg = cfg or slm.GenConfig()
    q = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    diff = difficulty(q)
    chosen = diff["mode"] if mode in (None, "", "auto") else mode
    if chosen not in MODES:
        raise ValueError(f"알 수 없는 추론 모드입니다: {mode} ({', '.join(MODE_NAMES)} 중 하나)")
    n = MODES[chosen]["n"]
    t0 = time.time()
    if n == 1:
        r = slm_chat.chat_reply(model, tok, messages, system, cfg)
        return {"answer": r["answer"], "mode": chosen, "uncertain": False, "abstained": False,
                "candidates": [], "stats": {**r["stats"], "difficulty": diff, "candidates": 1, "seconds": round(time.time() - t0, 3)}}
    ids, _ = slm_chat._prompt(model, tok, messages, system, cfg)
    stop = [tok.token_to_id(t) for t in (slm_chat.END, slm_chat.USER, slm_chat.SYS)]
    budget = int(token_budget or cfg.max_new * n)
    exact = _expr_answer(q)
    cands, used, early = [], 0, False
    base_seed = int(cfg.seed) if cfg.seed is not None else int(time.time() * 1000) % 100000
    for i in range(n):
        if time.time() - t0 > max_seconds or used >= budget:
            break
        c = slm.GenConfig(**{**cfg.to_dict(), "seed": base_seed + i * 7919,
                             "temperature": max(0.6, cfg.temperature or 0.0),
                             "max_new": max(1, min(cfg.max_new, budget - used))})
        if on_event:
            on_event({"thinking": f"후보 {i + 1}/{n} 만드는 중"})
        r = slm.generate_text(model, tok, ids, c, stop_token_ids=stop)
        text = r["text"].strip()
        used += int(r["stats"].get("tokens") or 0)
        cands.append({"text": text, "answer_key": _norm(text), "problems": _problems(text, r["stats"]),
                      "tokens": r["stats"].get("tokens")})
        keys = [x["answer_key"] for x in cands if not x["problems"]]
        if len(keys) >= 3 and len(set(keys[:3])) == 1 and i + 1 < n:      # 앞 3개가 같은 답 → 조기 종료
            early = True
            break
    if not cands:
        return reason(model, tok, messages, system, cfg, "instant")
    votes: dict[str, int] = {}
    for c in cands:
        if not c["problems"]:
            votes[c["answer_key"]] = votes.get(c["answer_key"], 0) + 1
    total_votes = max(1, sum(votes.values()))
    for c in cands:
        enc = tok.encode(c["text"]) if c["text"] else []
        c["logprob"] = round(score_sequence(model, ids, enc), 4)
        c["vote"] = round(votes.get(c["answer_key"], 0) / total_votes, 3)
        c["verified"] = None
        score = c["logprob"] + 2.0 * c["vote"] - 1.5 * len(c["problems"])
        if exact is not None:                          # 자체 검증 (계산식)
            c["verified"] = slm_tasks.extract_answer(c["text"]) == exact
            score += 3.0 if c["verified"] else -1.0
        c["score"] = round(score, 4)
    best = max(cands, key=lambda c: c["score"])
    conf = math.exp(best["logprob"]) if best["logprob"] > -50 else 0.0
    uncertain = best["vote"] < 0.5 or conf < 0.2
    abstained = bool(abstain) and best["vote"] < 0.34 and conf < 0.1 and not best.get("verified")
    answer = best["text"]
    if abstained:
        answer = "잘 모르겠습니다. 이 질문에는 확실한 답을 드리기 어렵습니다."
    elif uncertain and answer:
        answer += "\n\n(확실하지 않은 답변입니다.)"
    if exact is not None and not any(c["verified"] for c in cands):
        answer += f"\n\n(검토: 식을 직접 계산하면 {exact}입니다.)"
    out = {"answer": answer, "mode": chosen, "uncertain": uncertain, "abstained": abstained,
           "stats": {"difficulty": diff, "candidates": len(cands), "early_stop": early, "tokens_used": used,
                     "token_budget": budget, "seconds": round(time.time() - t0, 3), "best_vote": best["vote"],
                     "confidence": round(conf, 4)}}
    out["candidates"] = [{k: c[k] for k in ("text", "score", "logprob", "vote", "verified", "problems")}
                         for c in cands] if show_process else []
    return out
