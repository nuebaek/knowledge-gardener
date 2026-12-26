"""오너의 GAN 테스트(2026-12-15, attempts 34~37)에서 나온 엔진 버그 셋.

1) 약한 차원은 정의뿐인데 꼬리질문이 이미 채운 원리를 다시 물었다.
2) "모르겠어"가 이 주제에서 이미 2점 받은 차원까지 "빠진 것"으로 기록했다.
3) 정의를 물었는데 정의가 아닌 문장(StyleGAN의 설명)을 자료라고 보여줬다.
"""
from langchain_core.messages import AIMessage

from app.domain import excerpt as ex, followup
from app.rag.nodes import _merge_best, _still_weak
from app.schemas.rag import RubricObservation
from tests.test_dialogue_scripts import Dialogue, _obs

GAN = "GAN"
MECH_ONLY = _obs(depth=(0, 2, 0, 0), evidence=("", "서로 경쟁하며 진화한다", "", ""))


def test_llm_question_about_a_filled_dimension_is_rejected_for_the_template():
    d = Dialogue([GAN, "VAE"], [MECH_ONLY],
                 writer=lambda m: AIMessage("서로 경쟁하며 왜 그렇게 진화해 나가는 거야?"))

    q = d.say("두 네트워크가 서로 경쟁하며 진화한다")

    assert q == f'방금 "서로 경쟁하며 진화한다"라고 했는데, {followup.FRAMES["definition"]["probe"]}'
    assert "왜" not in q


def test_llm_question_about_the_weak_dimension_is_kept():
    ask = "서로 경쟁한다는 게 정확히 무슨 뜻이야?"
    d = Dialogue([GAN, "VAE"], [MECH_ONLY], writer=lambda m: AIMessage(ask))

    assert d.say("두 네트워크가 서로 경쟁하며 진화한다") == ask


def test_template_rotation_stays_inside_weak_dimensions():
    # 같은 문장이 이미 나갔어도 채운 차원(원리)으로 돌지 않는다 — 약한 정의만 오간다
    first = followup.fallback_question(1, "definition", weak=["definition"], quote="", topic=GAN)
    again = followup.fallback_question(1, "definition", asked=[first], weak=["definition"], quote="", topic=GAN)
    assert "왜" not in again and "원리" not in again
    both = followup.fallback_question(1, "definition", asked=[first], weak=["definition", "mechanism"],
                                      quote="", topic=GAN)
    assert both != first   # 약한 차원이 둘이면 다른 쪽으로 돌 수 있다


def test_best_score_is_kept_per_topic_and_off_topic_scores_do_not_count():
    obs = RubricObservation.of
    best = _merge_best({}, obs(MECH_ONLY))
    assert best["mechanism"] == 2
    best = _merge_best(best, obs(_obs(depth=(1, 0, 0, 0))))   # 다음 턴 점수가 낮아도 최고점이 남는다
    assert best["mechanism"] == 2 and best["definition"] == 1
    assert _merge_best({}, obs(_obs(depth=(2, 2, 0, 0), on_topic=False))) == {}
    assert _still_weak(["definition", "mechanism"], best) == ["definition"]


def test_give_up_only_reports_dimensions_that_never_reached_two_points():
    d = Dialogue([GAN, "VAE"], [MECH_ONLY], excerpt=("", ""))
    d.say("두 네트워크가 서로 경쟁하며 진화한다")   # 원리 2점, 정의 0점

    lead = d.say("모르겠어", action="skip")

    assert "그게 정확히 뭔지는 아직 안 나왔어" in lead
    assert "왜 그렇게 되는지" not in lead           # 이미 2점인 원리는 빠진 것이 아니다
    assert [s["weak"] for s in d.state["seedlings"]] == [["definition"]]
    assert d.state["best_scores"] == {}              # 다음 주제로 넘어가며 비워진다


def test_give_up_without_any_score_still_lists_everything_required():
    d = Dialogue([GAN, "VAE"], [_obs()], excerpt=("", ""))
    lead = d.say("모르겠어", action="skip")
    assert "정확히 뭔지" in lead and "왜 그렇게 되는지" in lead


STYLEGAN = "StyleGAN is an extension of GAN that adds style layers to the generator."
GAN_DEF = "A GAN is a model made of a generator and a discriminator that compete."


def test_a_sentence_about_another_subject_is_not_shown_as_the_definition():
    assert ex.pick_excerpt([(STYLEGAN, "")], GAN, "definition") == ("", -1)
    assert ex.pick_excerpt([(STYLEGAN, GAN_DEF)], GAN, "definition")[0] == ""   # 머리글은 문장이 아니다
    assert ex.pick_excerpt([(f"{STYLEGAN} {GAN_DEF}", "")], GAN, "definition")[0] == GAN_DEF


def test_a_sentence_without_the_requested_dimensions_cue_is_not_shown():
    plain = "The GAN paper appeared in 2014 and many people cited it."
    for dim in ("mechanism", "application", "connection"):
        assert ex.pick_excerpt([(plain, "")], GAN, dim) == ("", -1)
    assert ex.pick_excerpt([("The GAN is used in image synthesis, an application area.", "")], GAN,
                           "application")[0]


def test_no_definition_sentence_goes_through_the_no_material_path():
    find = lambda t, dim=None: (ex.pick_excerpt([(STYLEGAN, "")], t, dim)[0], "gan.md")
    d = Dialogue([GAN, "VAE"], [_obs(depth=(0, 0, 0, 0))], excerpt=find)
    d.say("잘 몰라")                    # 포기 신호 → 바로 2칸(힌트)
    last = d.say("모르겠어", action="hint")   # 3칸 — 정의 문장이 없다

    assert "자료에 정의 문장은 없어" in last
    assert "StyleGAN" not in last
    assert [s["topic"] for s in d.state["seedlings"]] == [GAN]


def test_give_up_does_not_show_an_unrelated_sentence():
    find = lambda t, dim=None: (ex.pick_excerpt([(STYLEGAN, "")], t, dim)[0], "gan.md")
    d = Dialogue([GAN, "VAE"], [_obs()], excerpt=find)
    lead = d.say("모르겠어", action="skip")
    assert "StyleGAN" not in lead and "자료에 정의 문장은 없어" in lead
