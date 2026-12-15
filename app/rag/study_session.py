from app.domain import topics as topic_rules

MAX_CONTEXT_MESSAGES = 20


def flatten_conversation(messages) -> str:
    recent = messages[-MAX_CONTEXT_MESSAGES:]
    return "\n".join(f"{m.type}: {m.content if isinstance(m.content, str) else str(m.content)}" for m in recent)


def build_report(state: dict, excerpts: dict | None = None) -> tuple[str, str, str]:
    """끝난 세션의 🌱 리포트를 코드로 만든다 — (제목, 마크다운 본문, 설명한 것 요약). LLM은 없다.

    설명은 학습자 원문 그대로, 빠진 차원은 채점이 남긴 weak, 자료 발췌는 학습자가 올린 자료에서만.
    """
    excerpts = excerpts or {}
    topics = list(dict.fromkeys([a["topic"] for a in state["answered"]] + [s["topic"] for s in state["seedlings"]]))
    title = state.get("umbrella") or ", ".join(topics) or "오늘의 학습"
    learned = "\n".join(f"[{a['topic']}] {a['explanation']}" for a in state["answered"])
    lines = [f"## 🌱 {title} 리포트"]
    if state["answered"]:
        lines += ["", "### 설명한 것"] + [f"- **{a['topic']}**: {a['explanation']}" for a in state["answered"]]
    if state["seedlings"]:
        lines += ["", "### 다시 꺼내볼 것"]
        for s in state["seedlings"]:
            helped = " (자료를 보고 설명함)" if s.get("assisted") else ""
            weak = ", ".join(DIM_LABELS.get(d, d) for d in s.get("weak") or ())
            lines.append(f"- **{s['topic']}**{helped}" + (f" — 빠진 것: {weak}" if weak else ""))
            excerpt, source = excerpts.get(s["topic"]) or ("", "")
            lines.append(f'  - 자료: "{excerpt}" ({source})' if excerpt else "  - 자료에 없음")
    if state.get("skipped_topics"):
        lines += ["", "### 다루지 못한 주제"] + [f"- {t}" for t in state["skipped_topics"]]
    if state.get("noted"):
        lines += ["", "### 메모한 개념"] + [f"- {t}" for t in state["noted"]]
    return title, "\n".join(lines), learned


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
