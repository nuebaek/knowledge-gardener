"""루브릭 판정(decide) 단위 테스트 — LLM 관찰값을 받아 코드가 내리는 결정과 질문 문장만 검사한다.

판정은 app/domain/rubric.py의 순수 함수에 있다. 기본값은 규칙 2(요구 차원 모두 2점)이고,
규칙 1(네 점수 합계 >= 4)은 기존 평가 자료와 비교할 때 명시적으로 넘겨서 쓴다.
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


def _decide(r, ladder_step=0, next_topic="dropout", explanation="", required_dims=None,
            rule_version=rubric.DEFAULT_RULE_VERSION, **kw):
    return decide(r, ladder_step, "pooling", next_topic, explanation,
                  required_dims=required_dims, rule_version=rule_version, **kw)


def test_defaults_match_design():
    # 꼬리질문 상한 = 사다리 칸 수(열린 되묻기 · 힌트+좁힌 질문 · 자료 발췌)
    assert PASS_DEPTH == 4 and MAX_FOLLOWUPS == 3


def test_deep_confident_explanation_passes_and_asks_next_topic():
    t = _decide(_r(depth=(2, 2, 1, 0)))  # 요구 차원(정의·원리) 둘 다 2점
    assert (t.verdict, t.passed, t.stay_on_topic, t.outcome) == ("explained", True, False, "explained")
    expected_q, expected_dims = next_topic_question("dropout")
    assert t.next_question == expected_q and "dropout" in t.next_question
    # 다음 주제 질문도 템플릿이므로 그 질문이 요구하는 차원이 함께 실려 나간다
    assert t.next_required_dims == list(expected_dims) == ["definition", "mechanism"]


def test_rule2_blocks_what_rule1_passed_on_the_same_observation():
    """합계 5로 규칙 1은 통과했던 관찰값 — 요구 차원인 원리가 0점이라 규칙 2는 더 묻는다.
    같은 관찰값에 규칙만 바꿔 다시 판정할 수 있다는 뜻이기도 하다(LLM 재호출 없음)."""
    r = _r(depth=(2, 0, 1, 2))
    assert _decide(r, rule_version=1).passed is True
    t = _decide(r, rule_version=2)
    assert t.passed is False and t.stay_on_topic is True
    assert (t.next_step, t.next_dim) == (1, "mechanism")  # 원리를 겨눈 첫 되묻기


def test_follow_up_targets_weakest_dim_but_leaves_the_sentence_to_the_writer():
    """판정은 "몇 칸·어느 차원"까지만 정한다 — 문장은 자료 발췌·LLM이 필요해 followup이 쓴다."""
    t = _decide(_r(depth=(2, 0, 1, 0), evidence=("최댓값만 남겨", "", "conv 뒤에", "")),
                explanation="max pooling은 영역에서 최댓값만 남겨. conv 뒤에 붙여.")
    assert t.stay_on_topic is True
    assert (t.next_step, t.next_dim) == (1, "mechanism")   # 동점(0) 중 원리를 먼저
    assert t.next_question is None


def test_invented_quote_is_dropped():
    """설명에 없는 인용은 쓰지 않는다 — LLM이 지어낸 말이 사용자 말처럼 되돌아가는 걸 막는다."""
    assert rubric.verified_quote({"definition": "평균값을 쓴다"}, {"definition": 1},
                                 "최댓값만 남겨") is None
    assert rubric.verified_quote({"definition": "최댓값만"}, {"definition": 1},
                                 "최댓값만 남겨") == "최댓값만"


def test_off_topic_explanation_is_asked_again_even_if_scored_deep():
    """다른 개념을 깊게 설명해도 이 토픽은 통과가 아니다(드롭아웃 자리에 풀링 설명)."""
    t = _decide(_r(depth=(2, 2, 2, 2), on_topic=False))
    assert (t.passed, t.stay_on_topic) == (False, True)
    assert "pooling" in t.next_question and "다른 얘기" in t.next_question


def test_follow_up_cap_records_shallow_confident_answer_as_seedling():
    t = _decide(_r(depth=(1, 0, 1, 0)), ladder_step=MAX_FOLLOWUPS)
    assert t.stay_on_topic is False
    assert t.verdict == "explained"      # 태도 라벨은 그대로(평가 호환)
    assert t.outcome == "partial"        # 기록은 🌱
    assert t.weak == ["definition", "mechanism"]  # 요구 차원만, 미관찰(적용·연결)은 제외
    assert "dropout" in t.next_question  # 다음 토픽으로 넘어간다


def test_hedged_is_partial_regardless_of_depth():
    t = _decide(_r(depth=(2, 2, 2, 2), hedged=True))
    assert (t.verdict, t.passed, t.outcome) == ("partial", True, "partial")
    assert t.weak == []                  # 다 2점이면 약한 항목 없음


def test_skip_goes_to_the_hint_step_instead_of_moving_on():
    """"몰라"는 바로 넘기지 않는다 — 못 꺼낸 지점을 표시한 직후가 자료를 보기 가장 좋은 때다."""
    t = _decide(_r(skipped=True))
    assert (t.verdict, t.passed, t.next_step) == ("skip", False, 2)


def test_skip_at_the_last_step_moves_on():
    t = _decide(_r(skipped=True), ladder_step=MAX_FOLLOWUPS)
    assert (t.verdict, t.stay_on_topic, t.passed) == ("skip", False, False)
    assert "dropout" in t.next_question


def test_last_topic_has_no_next_question():
    assert _decide(_r(), next_topic=None).next_question is None


# --- 규칙 함수 직접 호출 (LLM 관찰값을 흉내내지 않고 점수만 넣는다) -------------

def _scores(depth):
    return dict(zip(rubric.DIMS, depth))


def test_product_default_is_rule2():
    assert rubric.DEFAULT_RULE_VERSION == 2
    assert rubric.DEFAULT_REQUIRED_DIMS == ("definition", "mechanism")  # 처음 보는 주제


def test_every_result_carries_the_rule_it_was_judged_by():
    assert _decide(_r()).rule_version == 2
    assert _decide(_r(), rule_version=1).rule_version == 1
    assert _decide(_r(skipped=True), rule_version=1).rule_version == 1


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


# --- 규칙 2: 요구 차원만 보고, 요구하지 않은 차원은 미관찰 ----------------------

@pytest.mark.parametrize("depth,passed", [
    ((2, 2, 0, 0), True),    # 요구 차원 둘 다 2점 — 적용·연결 0점은 미관찰이라 무관
    ((2, 2, 1, 1), True),
    ((2, 1, 0, 0), False),   # 원리 1점
    ((2, 0, 1, 2), False),   # 합계로는 통과였지만 원리 0점
    ((1, 1, 1, 1), False),   # 합계 4지만 2점이 하나도 없다
])
def test_rule2_needs_every_required_dim_at_two(depth, passed):
    assert rubric.is_passed(2, _scores(depth), ("definition", "mechanism")) is passed


def test_rule2_scope_follows_the_question():
    """적용·연결을 묻는 복습 질문에서는 정의·원리가 0점이어도 통과한다."""
    scores = _scores((0, 0, 2, 2))
    assert rubric.is_passed(2, scores, ("application", "connection")) is True
    assert rubric.is_passed(2, scores, ("definition",)) is False


def test_rule2_counts_a_dim_the_judge_omitted_as_zero():
    """judge가 한 차원을 빼먹어도 통과로 새지 않는다."""
    assert rubric.is_passed(2, {"definition": 2}, ("definition", "mechanism")) is False


def test_unrequired_dims_are_unobserved_not_zero():
    observed = rubric.observed_scores(_scores((2, 1, 0, 0)), ("definition", "mechanism"))
    assert observed == {"definition": 2, "mechanism": 1, "application": None, "connection": None}


def test_rule2_weak_dims_and_follow_up_stay_inside_the_question():
    """미관찰 차원은 복습 대상도, 꼬리질문 대상도 아니다 — 0점이라도."""
    scores = _scores((1, 2, 0, 0))
    assert rubric.weak_dims(2, scores, ("definition", "mechanism")) == ["definition"]
    assert rubric.weakest_dim(2, scores, ("definition", "mechanism")) == "definition"


def test_unrequired_dim_at_zero_does_not_block_pass():
    t = _decide(_r(depth=(2, 2, 0, 0)), required_dims=["definition", "mechanism"])
    assert t.passed is True and t.weak == []


def test_connection_quote_is_kept_even_when_connection_is_not_scored():
    """'연결'을 요구하지 않은 질문에서도 관계 인용은 남는다 — 개념 지도 실선의 재료."""
    obs = RubricObservation.of(_r(depth=(2, 2, 0, 0), evidence=("", "", "", "dropout이랑 달라서")),
                               ["definition", "mechanism"])
    assert obs.observed()["connection"] is None          # 점수는 미관찰
    assert obs.connection_quote == "dropout이랑 달라서"   # 인용은 보존
    assert rubric.connection_quote(obs.evidence()) == "dropout이랑 달라서"


# --- 질문 템플릿: 문장과 요구 차원을 함께 들고 있다 -----------------------------

def test_recall_template_states_its_required_dims():
    """처음 보는 주제는 정의·원리를 묻는다. 질문과 요구 차원이 같은 곳에서 나와야
    "물어본 것으로 판정"이 성립한다 — 기본값이 우연히 같아서 맞는 게 아니다."""
    question, dims = rubric.recall_question("dropout")

    assert dims == ("definition", "mechanism")
    assert "dropout" in question
    assert question == rubric.recall_question("dropout")[0]  # 같은 주제엔 같은 문장(결정적)


def test_every_recall_template_declares_known_dims():
    """복습 질문(적용·연결)이 들어올 자리 — 표에 항목이 늘어도 계약은 같아야 한다."""
    from app.schemas.rag import DIMS

    for name, (dims, variants) in rubric.RECALL_TEMPLATES.items():
        assert dims and set(dims) <= set(DIMS), name
        assert variants and all("{topic}" in v for v in variants), name
        assert rubric.recall_question("어떤 주제", name)[1] == dims



def test_a_give_up_is_not_turned_into_the_off_topic_re_ask():
    """포기한 사람에게 "다시 설명해볼래?"는 같은 질문을 또 하는 것이다 — 사다리를 내려간다."""
    result = rubric.decide(2, {d: 0 for d in rubric.DIMS}, ["definition", "mechanism"], True,
                           skipped=True, on_topic=False, ladder_step=2, topic="RoPE",
                           next_topic="ALiBi")
    assert result.next_question is None
    assert result.next_step == 3
    assert result.verdict == "skip"


def test_the_off_topic_re_ask_does_not_use_up_a_ladder_rung():
    result = rubric.decide(2, {d: 0 for d in rubric.DIMS}, ["definition", "mechanism"], False,
                           on_topic=False, ladder_step=1, topic="RoPE", next_topic="ALiBi")
    assert result.next_question == rubric.OFF_TOPIC_ASK.format(topic="RoPE")
    assert result.next_step == 1          # 그 칸의 질문은 아직 하지 않았다
