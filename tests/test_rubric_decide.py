"""루브릭 판정(decide) 단위 테스트 — LLM 관찰값을 받아 코드가 내리는 결정과 질문 문장만 검사한다.

판정은 app/domain/rubric.py의 순수 함수로 옮겼다. 아래 "결정" 테스트들은 그 이전과 글자
하나까지 같다 — 옮기기만 했고 동작은 바꾸지 않았다는 증거다. 파일 아래쪽에 규칙 함수를
직접 부르는 테스트를 더했다.
"""
import pytest

from app.domain import rubric
from app.rag.chain import MAX_FOLLOWUPS, PASS_DEPTH, decide, next_topic_question
from app.schemas.rag import DimScore, RubricObservation, RubricResult


def _r(depth=(2, 2, 0, 0), hedged=False, skipped=False, on_topic=True, evidence=("", "", "", "")):
    (d, m, a, c), (de, me, ae, ce) = depth, evidence
    return RubricResult(
        skipped=skipped, hedged=hedged, on_topic=on_topic,
        definition=DimScore(evidence=de, score=d), mechanism=DimScore(evidence=me, score=m),
        application=DimScore(evidence=ae, score=a), connection=DimScore(evidence=ce, score=c),
    )


def _decide(r, followups=0, next_topic="dropout", explanation=""):
    return decide(r, followups, "pooling", next_topic, explanation)


def test_defaults_match_design():
    assert PASS_DEPTH == 4 and MAX_FOLLOWUPS == 2


def test_deep_confident_explanation_passes_and_asks_next_topic():
    t = _decide(_r(depth=(2, 1, 1, 0)))
    assert (t.verdict, t.passed, t.stay_on_topic, t.outcome) == ("explained", True, False, "explained")
    assert t.next_question == next_topic_question("dropout") and "dropout" in t.next_question


def test_mechanism_zero_does_not_block_when_total_depth_passes():
    """정의·비교형 개념(401 vs 403)은 원리가 0이어도 합계로 통과 — "원리 필수" 조건을 뺀 근거."""
    assert _decide(_r(depth=(2, 0, 1, 2))).passed is True


def test_follow_up_targets_weakest_dim_and_quotes_users_own_words():
    t = _decide(_r(depth=(2, 0, 1, 0), evidence=("최댓값만 남겨", "", "conv 뒤에", "")),
                explanation="max pooling은 영역에서 최댓값만 남겨. conv 뒤에 붙여.")
    assert t.stay_on_topic is True
    assert t.next_question.startswith('방금 "최댓값만 남겨"라고 했는데,')   # 가장 높은 항목의 원문 인용
    assert "왜, 어떻게" in t.next_question                                  # 동점(0) 중 원리를 먼저


def test_invented_quote_is_dropped():
    """설명에 없는 인용은 쓰지 않는다 — LLM이 지어낸 말이 사용자 말처럼 되돌아가는 걸 막는다."""
    t = _decide(_r(depth=(1, 0, 0, 0), evidence=("평균값을 쓴다", "", "", "")), explanation="최댓값만 남겨")
    assert "평균값" not in t.next_question
    assert t.next_question.startswith("pooling 얘기를 조금 더 해보자.")


def test_off_topic_explanation_is_asked_again_even_if_scored_deep():
    """다른 개념을 깊게 설명해도 이 토픽은 통과가 아니다(드롭아웃 자리에 풀링 설명)."""
    t = _decide(_r(depth=(2, 2, 2, 2), on_topic=False))
    assert (t.passed, t.stay_on_topic) == (False, True)
    assert "pooling" in t.next_question and "다른 얘기" in t.next_question


def test_follow_up_cap_records_shallow_confident_answer_as_seedling():
    t = _decide(_r(depth=(1, 0, 1, 0)), followups=MAX_FOLLOWUPS)
    assert t.stay_on_topic is False
    assert t.verdict == "explained"      # 태도 라벨은 그대로(평가 호환)
    assert t.outcome == "partial"        # 기록은 🌱
    assert t.weak == ["mechanism", "connection"]
    assert "dropout" in t.next_question  # 다음 토픽으로 넘어간다


def test_hedged_is_partial_regardless_of_depth():
    t = _decide(_r(depth=(2, 2, 2, 2), hedged=True))
    assert (t.verdict, t.passed, t.outcome) == ("partial", True, "partial")
    assert t.weak == []                  # 다 2점이면 약한 항목 없음


def test_skip_moves_on_without_follow_up():
    t = _decide(_r(skipped=True))
    assert (t.verdict, t.stay_on_topic, t.passed) == ("skip", False, False)


def test_last_topic_has_no_next_question():
    assert _decide(_r(), next_topic=None).next_question is None


# --- 규칙 함수 직접 호출 (LLM 관찰값을 흉내내지 않고 점수만 넣는다) -------------

def _scores(depth):
    return dict(zip(rubric.DIMS, depth))


def test_default_rule_is_the_sum_rule():
    """기본값은 지금까지와 같은 규칙 1 — 이 커밋은 판정을 바꾸지 않는다."""
    assert rubric.DEFAULT_RULE_VERSION == 1
    assert _decide(_r()).rule_version == 1


@pytest.mark.parametrize("depth,passed", [
    ((2, 2, 0, 0), True),    # 합계 4 = 기준선
    ((2, 0, 1, 2), True),    # 합계 5 — 원리가 0점이어도 통과
    ((1, 1, 1, 1), True),    # 합계 4
    ((2, 1, 0, 0), False),   # 합계 3
    ((0, 0, 0, 0), False),
])
def test_rule1_is_the_sum_of_four_scores(depth, passed):
    assert rubric.is_passed(1, _scores(depth)) is passed


def test_rule1_weak_dims_are_the_lowest_scoring_ones():
    """규칙 1에는 요구 차원 개념이 없다 — 최저점 차원을 복습 대상으로 남긴다."""
    assert rubric.weak_dims(1, _scores((1, 0, 1, 0))) == ["mechanism", "connection"]
    assert rubric.weak_dims(1, _scores((2, 2, 2, 2))) == []  # 다 2점이면 약한 항목 없음


def test_rule1_follow_up_dim_is_the_lowest_of_all_four():
    assert rubric.weakest_dim(1, _scores((2, 0, 1, 0))) == "mechanism"  # 동점(0)이면 원리를 먼저
    assert rubric.weakest_dim(1, _scores((0, 2, 2, 2))) == "definition"


def test_unknown_rule_version_is_rejected():
    """오타난 규칙 번호가 조용히 통과/미통과로 떨어지지 않게 한다."""
    with pytest.raises(ValueError):
        rubric.is_passed(3, _scores((2, 2, 2, 2)))


def test_required_dims_are_normalized():
    """요구 차원은 DIMS 순서로 정리하고, 비었거나 모르는 이름이면 기본값으로 돌아간다."""
    assert rubric.required_dims(["connection", "definition"]) == ("definition", "connection")
    for dims in (None, (), ["nonsense"]):
        assert rubric.required_dims(dims) == rubric.DEFAULT_REQUIRED_DIMS


def test_observation_keeps_the_dims_the_question_asked_for():
    """judge 스키마(RubricResult)는 그대로 두고, 요구 차원은 코드가 기록에 붙인다."""
    obs = RubricObservation.of(_r(depth=(2, 1, 0, 0), evidence=("풀링은", "", "", "")),
                               ["definition", "mechanism"])
    assert obs.required_dims == ["definition", "mechanism"]
    assert obs.scores() == {"definition": 2, "mechanism": 1, "application": 0, "connection": 0}
    assert obs.evidence()["definition"] == "풀링은"
    assert RubricObservation.of(_r()).required_dims == []  # 안 주면 비워 둔다
