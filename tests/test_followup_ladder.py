"""꼬리질문 사다리와 질문 검사기 — LLM·DB 없는 순수 함수 단위 테스트.

사용자가 겪은 문제가 여기서 고정된다: 같은 질문이 두 번 나오지 않는다, 답을 알려주지
않는다, 자료가 없으면 지어내지 않는다, "몰라"에 바로 넘기지 않는다.
"""
import pytest

from app.domain import followup as f

LEARNER = ("셀프어텐션은 문장 안에서 토큰 간 관계성을 계산해서 다음 단어를 예측할 수 있도록 "
           "하는 메커니즘 q, k, v 행렬이 생성된다")


# ---------------- 사다리: 미달이면 반드시 내려간다 ----------------

@pytest.mark.parametrize("step,expected", [(0, 1), (1, 2), (2, 3), (3, None)])
def test_each_miss_goes_one_rung_down(step, expected):
    """제자리에 머무는 경로가 없다 — 그게 같은 질문이 두 번 나온 원인이었다."""
    assert f.next_step(step) == expected


@pytest.mark.parametrize("step,expected", [(0, 2), (1, 2), (2, 3), (3, None)])
def test_dont_know_starts_at_the_hint_step(step, expected):
    """"몰라"는 바로 넘기지 않고 힌트 칸부터. 마지막 칸에서는 넘어간다."""
    assert f.next_step(step, skipped=True) == expected


def test_a_new_rung_can_target_another_weak_dimension():
    """약한 차원이 둘 이상이면 한 곳에 매달리지 않고 돌려 가며 묻는다."""
    assert f.pick_dim(["definition", "mechanism"], "mechanism") == "definition"
    assert f.pick_dim(["definition", "mechanism"], "definition") == "mechanism"
    assert f.pick_dim(["mechanism"], "mechanism") == "mechanism"   # 하나뿐이면 그대로
    assert f.pick_dim([], None) == "mechanism"                     # 범위가 없으면 원리부터


# ---------------- 2칸은 좁힌다 (1칸과의 차이) ----------------

def test_step_two_narrows_instead_of_asking_another_open_question():
    probe, _ = f.build_question(f.PROBE_STEP, "mechanism", quote="관계성을 계산",
                                learner_words=LEARNER, topic="셀프 어텐션")
    narrow, _ = f.build_question(f.HINT_STEP, "mechanism", quote="관계성을 계산",
                                 learner_words=LEARNER, topic="셀프 어텐션")
    assert probe != narrow
    assert f.similarity(probe, narrow) < f.DUP_THRESHOLD
    assert "하나만" in narrow            # 조각 하나만 묻는다
    assert f.FRAMES["mechanism"]["probe"] in probe


def test_step_two_hint_comes_from_the_materials_or_the_learners_own_words():
    from_material, _ = f.build_question(f.HINT_STEP, "mechanism", quote="관계성을 계산",
                                        excerpt="Query와 Key의 내적으로 유사도를 구한다.",
                                        learner_words=LEARNER, topic="셀프 어텐션")
    assert "자료에는" in from_material and "내적으로" in from_material

    from_learner, _ = f.build_question(f.HINT_STEP, "mechanism", quote="관계성을 계산",
                                       learner_words=LEARNER, topic="셀프 어텐션")
    assert '네가 "관계성을 계산"이라고 한 데서' in from_learner

    bare, _ = f.build_question(f.HINT_STEP, "mechanism", learner_words=LEARNER, topic="셀프 어텐션")
    assert bare == f.FRAMES["mechanism"]["narrow"]   # 둘 다 없으면 힌트 없이 간다


def test_step_three_shows_the_excerpt_with_its_source_and_asks_why():
    text, written_by = f.build_question(
        f.ASSERT_STEP, "mechanism", excerpt="위치 m에 비례한 각도만큼 회전시킨다.",
        source="week-06.md", learner_words=LEARNER, topic="RoPE")
    assert "위치 m에 비례한 각도만큼 회전시킨다." in text
    assert "week-06.md" in text
    assert "왜 그렇게 되는지 네 말로" in text     # 받아쓰기가 아니라 자기 설명 요청
    assert written_by == "template"              # 자료 문장을 보여주는 자리 — LLM을 안 쓴다


# ---------------- 검사기 ----------------

def test_a_question_may_not_introduce_a_term_the_learner_never_used():
    assert f.validate_question("소프트맥스를 왜 쓰는 거야?", allowed_text=LEARNER)
    assert f.validate_question("q, k, v 중에 어느 둘을 먼저 쓰는 거야?", allowed_text=LEARNER) is None


def test_the_hint_source_is_the_only_place_new_terms_may_come_from():
    excerpt = "Query와 Key의 내적으로 각 토큰 쌍의 유사도를 구한다."
    q = "내적으로 구한 값이 뭘 뜻하는지 말해볼래?"
    assert f.validate_question(q, allowed_text=LEARNER)                      # 힌트 없이는 안 된다
    assert f.validate_question(q, allowed_text=f"{LEARNER} {excerpt}") is None


def test_a_question_too_close_to_one_already_asked_is_rejected():
    asked = ['방금 "관계성을 계산"이라고 했는데, 왜 그렇게 되는 거야?']
    assert f.validate_question(asked[0], allowed_text=LEARNER, asked=asked)
    assert f.validate_question('방금 "관계성을 계산"이라고 했는데, 왜 그렇게 되는 거야',
                               allowed_text=LEARNER, asked=asked)   # 물음표만 뗀 것도 같은 질문
    assert f.validate_question("q, k, v 중에 어느 둘을 먼저 쓰는 거야?",
                               allowed_text=LEARNER, asked=asked) is None


@pytest.mark.parametrize("bad", [
    "짧아?",                                     # 너무 짧다
    "왜 그렇게 되는 거야? 어디에 써?",            # 질문 두 개
    "그건 내적을 말하는 거야.",                   # 질문이 아니다
    None, 123,                                   # 문장이 아니다
])
def test_malformed_questions_are_rejected(bad):
    assert f.validate_question(bad, allowed_text=LEARNER)


def test_every_template_passes_its_own_validator():
    """템플릿이 검사기를 통과하지 못하면 폴백이 폴백에서 또 떨어진다."""
    for dim, frame in f.FRAMES.items():
        for kind in ("probe", "narrow"):
            assert f.validate_question(frame[kind], allowed_text="") is None, (dim, kind)


def test_a_rejected_llm_sentence_falls_back_to_the_template_and_says_so():
    def leaky(**kw):
        return "소프트맥스를 왜 쓰는 거야?"

    text, written_by = f.build_question(f.PROBE_STEP, "mechanism", quote="관계성을 계산",
                                        learner_words=LEARNER, topic="셀프 어텐션", write=leaky)
    assert written_by == "llm_rejected"
    assert f.FRAMES["mechanism"]["probe"] in text


def test_an_accepted_llm_sentence_is_used_as_written():
    text, written_by = f.build_question(
        f.PROBE_STEP, "mechanism", quote="관계성을 계산", learner_words=LEARNER,
        topic="셀프 어텐션", write=lambda **kw: "그 관계성을 무엇으로 계산하는 거야?")
    assert (text, written_by) == ("그 관계성을 무엇으로 계산하는 거야?", "llm")


def test_a_writer_that_blows_up_does_not_take_the_turn_with_it():
    def boom(**kw):
        raise RuntimeError("timeout")

    text, written_by = f.build_question(f.PROBE_STEP, "definition", learner_words=LEARNER,
                                        topic="셀프 어텐션", write=boom)
    assert written_by == "llm_rejected" and f.FRAMES["definition"]["probe"] in text


# ---------------- 반응 알아듣기 ----------------

@pytest.mark.parametrize("text,kind", [
    ("ㅇㅇ", "empty"), ("응", "empty"), ("ㅋㅋ", "empty"), ("네!", "empty"), ("", "empty"),
    ("설명했잖아 방금", "meta"), ("방금 말했어", "meta"), ("설명한거야", "meta"),
    ("몰라", "give_up"), ("잘 모르겠어", "give_up"), ("패스", "give_up"),
    ("회전 방식이야", ""), ("q, k, v 행렬이 생성된다", ""),
    ("각도는 잘 모르겠지만 위치에 비례해서 벡터를 돌린다고 배웠어", ""),  # 내용이 있으면 답이다
])
def test_reply_kinds_are_told_apart_before_the_judge_runs(text, kind):
    assert f.classify_reply(text) == kind


# ---------------- 넘어갈 때의 한 줄 ----------------

def test_the_closing_line_quotes_what_was_right_and_names_what_was_missing():
    line = f.feedback_line("토큰 간 관계성을 계산", ["mechanism"])
    assert '"토큰 간 관계성을 계산"까지는 나왔어' in line
    assert "왜 그렇게 되는지는 아직 안 나왔어" in line


def test_a_clean_pass_says_so_without_inventing_a_gap():
    assert "다 나왔어" in f.feedback_line("최댓값만 남겨", [])


def test_passing_after_seeing_the_excerpt_is_marked_as_helped():
    line = f.feedback_line("내적할 때 거리만 남는다", [], assisted=True)
    assert "자료를 보고" in line and "복습 때 다시" in line


def test_a_closing_line_without_a_quote_does_not_say_good_for_nothing():
    """인용할 것도 없는데 "좋아"로 시작하면 빈말이 된다."""
    line = f.feedback_line("", ["definition", "mechanism"])
    assert line.startswith("일단 여기까지 하자")
    assert "그게 정확히 뭔지" in line and "왜 그렇게 되는지" in line


def test_the_particle_follows_the_quoted_word():
    """"계산라고"처럼 깨진 한국어가 매 턴 돌아오지 않게 — 받침을 보고 조사를 고른다."""
    probe, _ = f.build_question(f.PROBE_STEP, "mechanism", quote="관계성을 계산",
                                learner_words=LEARNER, topic="셀프 어텐션")
    assert '"관계성을 계산"이라고 했는데' in probe
    vowel, _ = f.build_question(f.PROBE_STEP, "mechanism", quote="회전 방식이야",
                                learner_words="RoPE는 회전 방식이야", topic="RoPE")
    assert '"회전 방식이야"라고 했는데' in vowel
    assert f.acknowledge("q, k, v 행렬이 생성된다").endswith('생성된다"였어. ')
    assert f.acknowledge("토큰 간 관계성을 계산").endswith('계산"이었어. ')


def test_a_two_letter_prefix_does_not_match_across_a_word_boundary():
    """"각 도형"의 공백을 지우면 "각도"가 되지만, 그건 학습자가 쓴 말이 아니다."""
    assert f.word_prefixes("각 도형을 본다") == {"도형", "본다"}
    assert f.validate_question("각도가 왜 그렇게 되는 거야?",
                               allowed_text="각 도형을 본다", asked=()) is not None


def test_the_closing_line_does_not_claim_the_explanation_was_correct():
    """판정은 깊이를 보지 사실관계를 보지 않는다 — 틀린 설명을 "정확해"라고 할 수 없다."""
    line = f.feedback_line("토큰 간 관계성을 계산", ["mechanism"])
    assert '"토큰 간 관계성을 계산"까지는 나왔어' in line
    assert "정확" not in line and "맞아" not in line


def test_a_template_question_gets_the_same_repeat_check_as_a_written_one():
    """LLM 문장이 되묻기로 탈락했는데 템플릿이 또 되묻으면 사용자에겐 같은 질문이다."""
    kw = dict(quote="관계성을 계산", topic="셀프 어텐션")
    first = f.fallback_question(f.PROBE_STEP, "mechanism", **kw)
    again = f.fallback_question(f.PROBE_STEP, "mechanism", asked=[first], **kw)
    assert not f.is_repeat(again, [first])

    text, written_by = f.build_question(f.PROBE_STEP, "mechanism", asked=[first],
                                        write=lambda **_: first, **kw)
    assert written_by == "llm_rejected"
    assert not f.is_repeat(text, [first])
