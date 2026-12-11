import re

from app.domain import topics as topic_rules

MAX_CONTEXT_MESSAGES = 20


def flatten_conversation(messages) -> str:
    recent = messages[-MAX_CONTEXT_MESSAGES:]
    return "\n".join(f"{m.type}: {m.content if isinstance(m.content, str) else str(m.content)}" for m in recent)


def _flat(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def retrospective_lines(messages, said: str = "") -> str:
    """주제 추출에 넣을 말 — 사용자가 한 말 중 인출 세션에서 한 **설명이 아닌** 것만.

    봇 발화·도구 결과까지 넣으면 봇이 되돌려준 인용이 다시 주제가 되고, 앞선 세션에서 한
    설명을 넣으면 그 설명의 한 조각이 주제가 된다("문장 안에서 토큰 간 관계성"). 주제는
    "오늘 이걸 공부했다"고 **말한 것**이지, 그걸 어떻게 설명했는지가 아니다.
    """
    pool = _flat(said)
    lines = []
    for m in messages[-MAX_CONTEXT_MESSAGES:]:
        if getattr(m, "type", "") != "human":
            continue
        text = m.content if isinstance(m.content, str) else str(m.content)
        flat = _flat(text)
        if flat and pool and flat in pool:   # 이 세션에서 한 설명 그 자체
            continue
        lines.append(f"human: {text}")
    return "\n".join(lines)


def learner_said(state: dict) -> str:
    """이번 세션에서 학습자가 설명으로 쓴 말 전부 — 주제 후보를 거를 때의 기준."""
    return " ".join(
        [a["explanation"] for a in state.get("answered") or []]
        + [s["user_wording"] for s in state.get("seedlings") or []]
        + [state.get("current_explanation") or ""]
    ).strip()


def serialize_for_daily_note(state: dict) -> str:
    lines = [f"[{item['topic']}] {item['explanation']}" for item in state["answered"]]
    if state["seedlings"]:
        lines.append("")
        lines.append("설명하지 못한 것 (다시 꺼내볼 것):")
        for item in state["seedlings"]:
            helped = " (자료를 보고 설명함)" if item.get("assisted") else ""
            lines.append(f"- {item['topic']}{helped}: {item['user_wording']}")
            if item.get("weak"):
                lines.append(f"  약한 부분: {', '.join(DIM_LABELS.get(d, d) for d in item['weak'])}")
            for path in item.get("source_paths", []):
                lines.append(f"  다시 볼 근거: {path}")
    return "\n".join(lines)


def new_session(topics: list, umbrella: str = "") -> dict:
    return {"pending": [topic_rules.canonical(t) for t in topics], "answered": [], "seedlings": [], "umbrella": umbrella}


DIM_LABELS = {"definition": "정의", "mechanism": "원리", "application": "적용", "connection": "연결"}


def apply_verdict(state: dict, topic: str, verdict: str, wording: str, weak: list[str] | None = None) -> dict:
    """`assisted`(자료를 보고 설명해서 통과)는 answered와 🌱에 **둘 다** 들어간다.

    설명은 실제로 했으니 노트에는 남아야 하고, 자료 없이도 나오는지는 아직 모르니 복습에서
    다시 물어야 한다. 맨 통과와 같은 칸에 넣으면 그 구분이 사라진다.
    """
    answered = list(state["answered"])
    seedlings = list(state["seedlings"])

    if verdict in ("explained", "assisted"):
        answered.append({"topic": topic_rules.canonical(topic), "explanation": wording})
    if verdict != "explained":
        seedling = {"topic": topic_rules.canonical(topic), "user_wording": wording}
        if verdict == "assisted":
            seedling["assisted"] = True
        if weak:
            seedling["weak"] = list(weak)  # 복습 때 이 항목부터 묻는다
        seedlings.append(seedling)

    return {
        "pending": [t for t in state["pending"] if t != topic],
        "answered": answered,
        "seedlings": seedlings,
    }


def is_complete(state: dict) -> bool:
    return not state["pending"]
