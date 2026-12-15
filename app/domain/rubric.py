"""인출 답변 판정 — LLM·DB 없이 관찰값만 받아 통과 여부와 다음 질문을 정한다.

규칙 2(현행 제품 기본값): 질문이 요구한 차원(required_dims)에서 각각 2점을 받으면 통과.
요구하지 않은 차원은 `미관찰`이며 0점이 아니다 — 통과 판정과 꼬리질문 대상에서 모두 빠진다.

규칙 1(네 점수 합계 >= 4)은 남겨둔다. 같은 관찰값에 규칙만 바꿔 다시 판정할 수 있어야
과거 평가 결과와 비교가 되기 때문이다. 규칙 1에는 요구 차원 개념이 없다.
"""
import os
from collections.abc import Iterable, Mapping
from typing import Literal

from app.domain import followup
from app.schemas.rag import DIMS, TurnResult
# 요구 차원이 주어지지 않았을 때의 기본값: 처음 보는 주제는 정의·원리를 묻는다.
# 적용·연결은 복습에서 묻는다. 질문 템플릿이 요구 차원을 직접 넘기기 전까지 이 값이 쓰인다.
DEFAULT_REQUIRED_DIMS = ("definition", "mechanism")
RULE_VERSIONS = (1, 2)
DEFAULT_RULE_VERSION = 2  # 제품 기본값 = 요구 차원 모두 2점
# 규칙 1 전용: 네 점수 합 기준선. 규칙 1에서는 "원리 필수"를 뺐다 — 라벨에서 정의·비교형
# 개념(401 vs 403 등)을 부당하게 막았기 때문. 규칙 2는 그 조건을 요구 차원으로 되살린다:
# 원리를 묻지 않은 질문에서는 원리를 아예 채점하지 않으므로 같은 문제가 생기지 않는다.
PASS_DEPTH = int(os.getenv("PASS_DEPTH", "4"))
PASS_SCORE = 2  # 규칙 2: 요구 차원마다 필요한 점수
# 같은 토픽에서 되물을 수 있는 횟수 = 사다리 칸 수. 상한이 없으면 judge가 계속 얕다고
# 할 때 무한 질문이 된다. 칸마다 질문이 달라지는 것은 followup.py가 보장한다.
MAX_FOLLOWUPS = followup.LAST_STEP

FOLLOW_UP_ORDER = followup.DIM_ORDER  # 동점이면 앞쪽을 묻는다
OFF_TOPIC_ASK = "지금 설명은 {topic}보다는 다른 얘기 같아. {topic}에 대해 아는 대로 다시 설명해볼래?"

# 주제를 처음 여는 질문. 템플릿은 문장과 **그 질문이 요구하는 차원**을 함께 들고 있다 —
# 판정이 쓰는 required_dims가 "기본값"이 아니라 "실제로 물어본 것"이 되는 지점이다.
# 처음 보는 주제는 정의·원리를 묻는다. 적용·연결을 묻는 복습 질문은 아직 없고, 들어올
# 자리는 이 표다(required_dims만 다른 항목 하나가 늘어난다).
RECALL_TEMPLATES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "first_seen": (
        ("definition", "mechanism"),
        (
            "{topic}, 그게 뭐고 어떻게 그렇게 되는지 네 말로 설명해볼래?",
            "{topic}, 뭔지랑 왜 그렇게 되는지 기억나는 대로 설명해줄래?",
            "{topic}, 정의랑 작동 과정을 네 말로 말해볼래?",
        ),
    ),
}
DEFAULT_RECALL_TEMPLATE = "first_seen"
NEXT_TOPIC_LEAD = "좋아."  # 주제 사이를 잇는 말. 질문 문장 자체는 첫 질문과 같은 템플릿
QUOTE_MAX = 40


def required_dims(dims: Iterable[str] | None) -> tuple[str, ...]:
    """요구 차원을 DIMS 순서로 정리한다. 비었으면 기본값(정의·원리)."""
    wanted = {d for d in (dims or ()) if d in DIMS}
    return tuple(d for d in DIMS if d in wanted) or DEFAULT_REQUIRED_DIMS


def observed_scores(scores: Mapping[str, int], dims: Iterable[str] | None) -> dict[str, int | None]:
    """요구하지 않은 차원은 None(미관찰). 저장·표시용 — 0점과 구분해야 한다."""
    req = required_dims(dims)
    return {d: (scores.get(d, 0) if d in req else None) for d in DIMS}


def is_passed(rule_version: int, scores: Mapping[str, int], dims: Iterable[str] | None = None) -> bool:
    if rule_version == 1:  # 기존 52건 비교용 — 미관찰 개념이 없고 네 점수를 다 본다
        return sum(scores.get(d, 0) for d in DIMS) >= PASS_DEPTH
    if rule_version != 2:
        raise ValueError(f"알 수 없는 rule_version: {rule_version} (1 또는 2)")
    return all(scores.get(d, 0) >= PASS_SCORE for d in required_dims(dims))


def scope_dims(rule_version: int, dims: Iterable[str] | None = None) -> tuple[str, ...]:
    """다시 물을 후보가 되는 차원. 규칙 1은 요구 차원 개념이 없어 네 차원을 다 본다."""
    return DIMS if rule_version == 1 else required_dims(dims)


def weak_dims(rule_version: int, scores: Mapping[str, int],
              dims: Iterable[str] | None = None) -> list[str]:
    """복습에서 다시 물을 차원.

    규칙 1: 최저점 차원만(최저점이 2점 미만일 때) — 기존 결과와 그대로 비교되게 유지한다.
    규칙 2: 요구 차원 중 2점에 못 미친 것. 미관찰 차원은 넣지 않는다.
    """
    scope = scope_dims(rule_version, dims)
    if rule_version == 1:
        low = min(scores.get(d, 0) for d in scope)
        return [d for d in scope if scores.get(d, 0) == low] if low < PASS_SCORE else []
    return [d for d in scope if scores.get(d, 0) < PASS_SCORE]


def weakest_dim(rule_version: int, scores: Mapping[str, int],
                dims: Iterable[str] | None = None) -> str:
    """꼬리질문으로 되물을 차원 하나 — 범위 안 최저점, 동점이면 FOLLOW_UP_ORDER 앞쪽."""
    scope = scope_dims(rule_version, dims)
    low = min(scores.get(d, 0) for d in scope)
    return next(d for d in FOLLOW_UP_ORDER if d in scope and scores.get(d, 0) == low)


def verified_quote(evidence: Mapping[str, str] | None, scores: Mapping[str, int],
                   explanation: str) -> str | None:
    """점수가 가장 높은 항목의 근거 인용 — 실제 설명에 있는 문장일 때만(지어낸 인용 차단)."""
    flat = " ".join(explanation.split())
    for d in sorted(DIMS, key=lambda d: -scores.get(d, 0)):
        q = " ".join((evidence or {}).get(d, "").split()).strip("\"'“”")
        if q and q in flat:
            # 낱말 중간에서 자르거나 조사로 끝나면 인용이 어색해진다(followup.clean_quote).
            return followup.clean_quote(q, QUOTE_MAX)
    return None


def connection_quote(evidence: Mapping[str, str] | None) -> str:
    """연결 인용은 '연결'을 요구하지 않은 질문에서도 늘 남긴다 — 지도 실선(concept_edges)의 재료."""
    return ((evidence or {}).get("connection") or "").strip()


def recall_question(topic: str, template: str = DEFAULT_RECALL_TEMPLATE,
                    *, lead: str = "") -> tuple[str, tuple[str, ...]]:
    """주제를 여는 질문 문장 + 그 질문이 요구하는 차원.

    문장은 주제 이름 길이로 돌려 쓴다 — 같은 주제엔 늘 같은 문장이고(결정적), 주제가
    바뀌면 말투가 바뀐다. LLM을 부르지 않으니 새 용어가 섞이거나 답이 흘러나올 수 없다.
    """
    dims, variants = RECALL_TEMPLATES[template]
    text = variants[len(topic) % len(variants)].format(topic=topic)
    return (f"{lead} {text}" if lead else text), dims


def next_topic_question(topic: str | None, *,
                        lead: str = NEXT_TOPIC_LEAD) -> tuple[str | None, tuple[str, ...]]:
    """다음 주제로 넘어가는 질문. 그 주제의 첫 질문이므로 요구 차원도 같이 돌려준다.

    앞에 한 줄 피드백이 붙을 때는 lead를 비운다 — "좋아"가 두 번 나온다.
    """
    if not topic:
        return None, ()
    return recall_question(topic, lead=lead)


def decide(
    rule_version: Literal[1, 2],
    scores: Mapping[str, int],
    dims: Iterable[str] | None,
    hedged: bool,
    *,
    skipped: bool = False,
    on_topic: bool = True,
    ladder_step: int = 0,
    topic: str = "",
    next_topic: str | None = None,
    evidence: Mapping[str, str] | None = None,
    explanation: str = "",
    last_dim: str | None = None,
    assisted: bool = False,
) -> TurnResult:
    """LLM은 관찰만, 판정은 여기서. verdict=태도, passed=통과, next_step=사다리 다음 칸.

    미달이면 반드시 다음 칸으로 내려간다(제자리 없음). 그 칸의 **문장**은 여기서 쓰지 않고
    followup.build_question이 쓴다 — 자료 발췌와 LLM 호출이 필요해서다. 다만 다음 주제로
    넘어가는 질문과 "딴 얘기를 했다"는 되물음은 템플릿이라 여기서 그대로 넣는다.
    """
    next_q, next_dims = next_topic_question(next_topic)
    if skipped and ladder_step >= MAX_FOLLOWUPS:
        # 아무것도 관찰되지 않았으니 요구한 것 전부가 빠진 것이다. 비워 두면 넘어갈 때의
        # 한 줄이 "물어본 건 다 나왔어"가 돼버린다.
        return TurnResult(verdict="skip", passed=False, next_question=next_q,
                          weak=list(required_dims(dims)),
                          next_required_dims=list(next_dims), rule_version=rule_version)
    # 다른 개념을 설명했으면 점수는 이 토픽의 이해가 아니다 — 0으로 본다.
    eff = {d: (scores.get(d, 0) if on_topic else 0) for d in DIMS}
    passed = False if skipped else is_passed(rule_version, eff, dims)
    verdict = "skip" if skipped else ("partial" if hedged else "explained")
    weak = weak_dims(rule_version, eff, dims)
    if not passed:
        step = followup.next_step(ladder_step, skipped=skipped)
        # 포기 신호("몰라")는 딴 얘기 되물음으로 덮지 않는다. judge는 아무 내용이 없는 답을
        # on_topic=false로 보지만, 포기한 사람에게 "다시 설명해볼래?"는 같은 질문을 또 하는
        # 것이다 — 포기는 사다리를 내려가서 자료를 보여주는 쪽으로 간다.
        off_topic_ask = None if (on_topic or skipped) else OFF_TOPIC_ASK.format(topic=topic)
        if off_topic_ask and step is not None:
            # 딴 얘기 되물음은 사다리 칸을 쓰지 않는다 — 그 칸의 질문을 아직 한 적이 없다.
            step = ladder_step
        if step is not None:
            return TurnResult(
                verdict=verdict, passed=False, next_step=step,
                next_dim=followup.pick_dim(weak or scope_dims(rule_version, dims), last_dim),
                # 딴 얘기일 때만 질문이 여기서 정해진다(자료·LLM이 필요 없는 템플릿).
                next_question=off_topic_ask,
                weak=weak, next_required_dims=list(required_dims(dims)),
                rule_version=rule_version)
    return TurnResult(verdict=verdict, passed=passed, weak=weak, assisted=assisted and passed,
                      next_question=next_q, next_required_dims=list(next_dims),
                      rule_version=rule_version)
