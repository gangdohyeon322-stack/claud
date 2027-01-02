"""자동 검증 가능한 문제 만들기 (외부 AI 없음, 규칙 기반).

- 수학: 사칙연산 · 괄호 · 한국어 문장제 (정답은 정수)
- 논리: 크기 비교 · 수열 다음 수 · 참/거짓 판단
정답 추출(extract_answer)과 채점(check)은 SFT 데이터 · DPO 선호도 쌍 · RLVR 보상 · 평가에서 같이 쓴다.
답변 형식: 풀이 뒤 마지막 줄에 "답: <값>".
"""
from __future__ import annotations

import random
import re

from .chat import josa


def _e(w):      # 은/는
    return josa(w, "은", "는")


def _r(w):      # 을/를
    return josa(w, "을", "를")


def _ya(w):     # 이야/야
    return josa(w, "이야", "야")

NAMES = ["민수", "지영", "서준", "하은", "도윤", "수아"]
ITEMS = [("사과", "개"), ("연필", "자루"), ("책", "권"), ("공", "개"), ("사탕", "개")]


def _arith(r: random.Random, level: int):
    if level <= 1:
        a, b = r.randint(1, 50), r.randint(1, 50)
        op = r.choice("+-")
        expr = f"{a} {op} {b}"
    elif level == 2:
        a, b, c = r.randint(2, 20), r.randint(2, 12), r.randint(1, 50)
        expr = r.choice([f"{a} * {b} + {c}", f"{a} * {b} - {c}", f"({a} + {c}) * {b}"])
    else:
        a, b, c, d = r.randint(2, 30), r.randint(2, 9), r.randint(2, 9), r.randint(1, 99)
        expr = r.choice([f"({a} + {b}) * {c} - {d}", f"{a} * {b} * {c} + {d}", f"({a} - {b}) * ({c} + {d})"])
    ans = int(eval(expr, {"__builtins__": {}}, {}))   # 숫자와 + - * ( )만 있는 식 (위에서 직접 만든 것)
    steps = _steps(expr, ans)
    return {"question": f"{expr} 는 얼마야?", "answer": str(ans), "solution": steps, "kind": "math",
            "level": level}


def _steps(expr: str, ans: int) -> str:
    inner = re.findall(r"\(([^()]+)\)", expr)
    lines = []
    for part in inner:
        v = int(eval(part, {"__builtins__": {}}, {}))
        lines.append(f"괄호 안 {part} = {v}")
    lines.append(f"{expr} = {ans}")
    return "\n".join(lines)


def _word(r: random.Random, level: int):
    n1, n2 = r.sample(NAMES, 2)
    item, unit = r.choice(ITEMS)
    a, b = r.randint(3, 30), r.randint(1, 20)
    kind = r.choice(["more", "give", "times"] if level >= 2 else ["more", "give"])
    if kind == "more":
        q = (f"{_e(n1)} {_r(item)} {a}{unit} 가지고 있고, {_e(n2)} {n1}보다 {b}{unit} 더 많이 가지고 있어. "
             f"두 사람이 가진 {_e(item)} 모두 몇 {_ya(unit)}?")
        ans = a + (a + b)
        sol = f"{n2}: {a} + {b} = {a + b}{unit}\n합계: {a} + {a + b} = {ans}{unit}"
    elif kind == "give":
        a = max(a, b + 1)
        q = (f"{_e(n1)} {_r(item)} {a}{unit} 가지고 있었는데 {n2}에게 {b}{_r(unit)} 주었어. "
             f"{n1}에게 남은 {_e(item)} 몇 {_ya(unit)}?")
        ans = a - b
        sol = f"{a} - {b} = {ans}{unit}"
    else:
        k = r.randint(2, 6)
        q = f"{item} 한 상자에 {a}{unit}씩 들어 있어. {k}상자에서 {b}{_r(unit)} 빼면 몇 {josa(unit, '이', '가')} 남아?"
        ans = a * k - b
        sol = f"{a} × {k} = {a * k}{unit}\n{a * k} - {b} = {ans}{unit}"
    return {"question": q, "answer": str(ans), "solution": sol, "kind": "math", "level": level}


def _logic(r: random.Random, level: int):
    t = r.choice(["compare", "sequence", "truth"])
    if t == "compare":
        a, b, c = r.sample(NAMES, 3)
        q = f"{_e(a)} {b}보다 키가 크고, {_e(b)} {c}보다 키가 커. 세 사람 중 키가 가장 작은 사람은 누구야?"
        return {"question": q, "answer": c, "solution": f"{a} > {b} > {c} 이므로 가장 작은 사람은 {c}", "kind": "logic",
                "level": level}
    if t == "sequence":
        start, step = r.randint(1, 20), r.randint(2, 9)
        if level >= 2 and r.random() < 0.5:
            seq = [start * (2 ** i) for i in range(4)]
            nxt, rule = seq[-1] * 2, "앞 수에 2를 곱함"
        else:
            seq = [start + step * i for i in range(4)]
            nxt, rule = seq[-1] + step, f"앞 수에 {step}을 더함"
        q = f"수열 {', '.join(map(str, seq))} 다음에 올 수는?"
        return {"question": q, "answer": str(nxt), "solution": f"규칙: {rule}\n{seq[-1]} → {nxt}", "kind": "logic",
                "level": level}
    a, b = r.randint(1, 99), r.randint(1, 99)
    claim = r.choice(["크다", "작다"])
    truth = (a > b) if claim == "크다" else (a < b)
    q = f"'{a}은(는) {b}보다 {claim}'는 말은 참이야 거짓이야?"
    return {"question": q, "answer": "참" if truth else "거짓", "solution": f"{a}와 {b}를 비교하면 {'참' if truth else '거짓'}",
            "kind": "logic", "level": level}


def make_tasks(n: int, seed: int = 0, kinds=("math", "word", "logic"), level: int | None = None) -> list[dict]:
    r = random.Random(seed)
    gens = {"math": _arith, "word": _word, "logic": _logic}
    out = []
    for i in range(int(n)):
        k = kinds[i % len(kinds)]
        lv = level or r.choice([1, 1, 2, 2, 3])
        out.append(gens[k](r, lv))
    return out


def format_answer(task: dict, with_solution: bool = True) -> str:
    return (task["solution"] + "\n" if with_solution else "") + f"답: {task['answer']}"


def to_dialog(task: dict, with_solution: bool = True) -> dict:
    return {"messages": [{"role": "user", "content": task["question"]},
                         {"role": "assistant", "content": format_answer(task, with_solution)}],
            "system": None, "source": f"synthetic-{task['kind']}"}


_ANS_RE = re.compile(r"답\s*[:：]\s*([^\n]+)")


def extract_answer(text: str) -> str | None:
    """답변에서 최종 답 꺼내기: '답: X'가 있으면 그것, 없으면 마지막 정수."""
    m = _ANS_RE.findall(text or "")
    if m:
        v = m[-1].strip().rstrip(".。")
        num = re.search(r"-?\d+", v)
        return num.group(0) if num and re.fullmatch(r"-?\d+\s*\D{0,3}", v) else v.split()[0] if v else None
    nums = re.findall(r"-?\d+", text or "")
    return nums[-1] if nums else None


def check(task: dict, text: str) -> bool:
    """정답 자동 검증."""
    got = extract_answer(text)
    return got is not None and got.strip() == str(task["answer"]).strip()


def wrong_answer(task: dict, r: random.Random) -> str:
    """선호도 학습용 오답 (정답과 다른 그럴듯한 값)."""
    a = str(task["answer"])
    if re.fullmatch(r"-?\d+", a):
        v = int(a) + r.choice([-10, -2, -1, 1, 2, 10])
        return f"답: {v}"
    if a in ("참", "거짓"):
        return f"답: {'거짓' if a == '참' else '참'}"
    others = [n for n in NAMES if n != a]
    return f"답: {r.choice(others)}"


def preference_pairs(n: int, seed: int = 0) -> list[dict]:
    """DPO용 선호도 쌍: chosen=풀이+정답, rejected=오답."""
    r = random.Random(seed + 7)
    return [{"prompt": [{"role": "user", "content": t["question"]}], "chosen": format_answer(t),
             "rejected": wrong_answer(t, r), "task": t} for t in make_tasks(n, seed)]
