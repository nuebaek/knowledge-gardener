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
    assert "네 말로" in text and "왜 그렇게 되는지" not in text   # 어떤 문장에도 맞는 "다시 말해보기"
    assert written_by == "template"              # 자료 문장을 보여주는 자리 — LLM을 안 쓴다


# ---------------- 검사기 ----------------

def test_a_question_may_not_introduce_a_term_the_learner_never_used():
    assert f.validate_question("소프트맥스를 왜 쓰는 거야?", allowed_text=LEARNER)
    assert f.validate_question("q, k, v 중에 어느 둘을 먼저 쓰는 거야?", allowed_text=LEARNER) is None


def test_the_hint_source_is_the_only_place_new_terms_may_come_from():
    excerpt = "Query와 Key의 내적으로 각 토큰 쌍의 유사도를 구한다."
    q = "내적으로 구한 값이 뭘 뜻하는지 말해볼래?"
    # 자료에는 나오는데 학습자가 안 쓴 낱말("내적")을 흘리면 답을 알려주는 셈이다
    assert f.validate_question(q, allowed_text=LEARNER, protected_text=excerpt)
    assert f.validate_question(q, allowed_text=f"{LEARNER} {excerpt}", protected_text=excerpt) is None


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
    assert line.startswith("여기까지 하자")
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
    assert f.validate_question("각도가 왜 그렇게 되는 거야?", allowed_text="각 도형을 본다",
                               protected_text="각도를 잰다", asked=()) is not None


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


def test_a_quote_is_cut_at_a_word_boundary_and_not_left_on_a_particle():
    """글자 수로 자르면 "queen, ki…"가 된다 — 사용자에게 돌려줄 인용은 낱말에서 끊는다."""
    ramble = "그니까 그 의미를 차원으로 해서 인코딩 임베딩을 하잖아 queen, king, woman, man 매핑하는게"
    cut = f.clean_quote(ramble, 40)
    assert cut.endswith("…") and "ki…" not in cut
    last = cut[:-1].split()[-1]
    assert last in [w.strip(",.") for w in ramble.split()]   # 마지막 낱말이 온전하다
    assert f.clean_quote("회전으로 해서 절대와 상대의 장점을 합친 방법론으로", 40).endswith("방법론")
    assert f.clean_quote("최댓값만", 40) == "최댓값만"       # 뜻을 더하는 보조사는 남긴다


def test_an_unreadable_learner_quote_is_dropped_from_the_hint():
    """읽을 수 없는 조각은 인용하지 않고 좁힌 질문만 한다."""
    ramble = "그니까 그 의미를 차원으로 해서 인코딩 임베딩을 하잖아 queen, king, woman, man 매핑하는게"
    assert f.hint_quote(f.clean_quote(ramble, 40)) == ""
    assert f.hint_lead("", f.clean_quote(ramble, 40)) == ""
    assert f.hint_quote("차원을 회전시켜서") == "차원을 회전시켜서"
    assert f.hint_quote("그니까 그 의미를") == ""              # 말버릇으로 시작하는 조각


def test_a_rejected_question_reports_why(caplog):
    """탈락 이유를 버리면 "전부 탈락"의 원인을 모델을 다시 돌려 재현해야 한다."""
    reasons = []
    with caplog.at_level("INFO", logger="app.domain.followup"):
        text, written_by = f.build_question(
            f.PROBE_STEP, "mechanism", quote="관계성을 계산", topic="셀프 어텐션",
            learner_words="토큰 간 관계성을 계산한다",
            write=lambda **_: "쿼터니언으로 어떻게 돌리는 거야?", on_reject=reasons.append)
    assert written_by == "llm_rejected"
    assert reasons == ["새 용어 노출: 쿼터니언으로"]
    assert "step=1" in caplog.text and "dim=mechanism" in caplog.text

    timed_out = []
    f.build_question(f.PROBE_STEP, "mechanism", topic="셀프 어텐션", learner_words="관계성",
                     write=lambda **_: (_ for _ in ()).throw(TimeoutError("2.0초 안에 응답이 없다")),
                     on_reject=timed_out.append)
    assert timed_out == ["TimeoutError: 2.0초 안에 응답이 없다"]


def test_ordinary_korean_words_are_not_treated_as_a_leaked_answer():
    """오너 대화에서 LLM 문장이 전부 탈락한 이유 — 평범한 말까지 "새 용어"로 봤다."""
    allowed = "RoPE는 회전으로 절대와 상대의 장점을 합친 방법론이야"
    for fine in ("유지하는 건 어떻게 돼?", "그 말에 대해 모두 말해볼래?",
                 "원리가 정확히 어떻게 작용하는 거야?", "무엇이 그걸 합친 것인가?",
                 "왜 회전 시키면 장점을 잡을 수 있어?"):
        assert f.validate_question(fine, allowed_text=allowed, asked=()) is None, fine
    # 답을 통째로 흘리는 쪽(라틴 문자·긴 합성어)은 그대로 막는다
    assert f.validate_question("quaternion으로 돌리는 거야?", allowed_text=allowed, asked=())
    assert f.validate_question("소프트맥스 행렬을 어떻게 만드는 거야?", allowed_text=allowed, asked=())


# ---------------- 오너의 두 번째 로컬 테스트(Transformers) ----------------

def test_a_term_is_compared_without_case_hyphen_or_space():
    """학습자는 "selfattention"이라고 썼고 모델은 "self-attention"이라고 썼다 — 같은 말이다."""
    said = "selfattention으로 문장 내에서 단어간 관계를 계산하고, 다음 단어를 예측"
    for q in ("self-attention으로 단어 간 관계를 계산한다고 했는데, 그게 왜 그렇게 되는 거야?",
              "Self Attention이 정확히 뭘 가리키는 거야?",
              "SELF-ATTENTION은 어디에 써?"):
        assert f.validate_question(q, allowed_text=said) is None, q
    # 학습자가 꺼내지 않은 영문 용어는 그대로 막는다
    assert f.validate_question("quaternion으로 돌리는 거야?", allowed_text=said)
    assert f.validate_question("self-attention이 뭐야?", allowed_text="Transformers에 대해 설명해줘")


def test_a_common_noun_is_not_a_leak_but_a_term_from_the_material_is():
    said = "selfattention으로 문장 내에서 단어간 관계를 계산하고, 다음 단어를 예측"
    assert f.validate_question("그럼 모델에서 그게 정확히 무엇을 가리키는 거야?", allowed_text=said) is None
    assert f.validate_question("모델에서 데이터를 어떻게 쓰는 거야?", allowed_text=said) is None
    # 자료에는 나오지만 학습자는 쓰지 않은 낱말 — 힌트로 보여주기 전에는 흘리면 안 된다
    assert f.validate_question("병렬화가 어떻게 되는 거야?", allowed_text=said,
                               protected_text="순환 없이 병렬화를 한다")
    assert f.validate_question("병렬화가 어떻게 되는 거야?", allowed_text=said) is None


@pytest.mark.parametrize("dim,ask", [
    ("definition", "이 내용을 네 말로 다시 말해볼래?"),
    ("mechanism", "이 내용을 네 말로 풀어서"),
    ("application", "이 내용을 네 말로 다시 말하고"),
    ("connection", "이 내용을 네 말로 다시 말하고"),
])
def test_step_three_asks_to_restate_in_the_learners_words_whatever_the_sentence(dim, ask):
    """서술형이 아닌 문장(제목·정의·목록)에도 "왜 그렇게 되는지"가 붙던 어색함."""
    text, _ = f.build_question(f.ASSERT_STEP, dim, excerpt="Transformer는 병렬 학습이 가능한 모델이다.",
                               source="notes.md", topic="Transformers")
    assert ask in text
    assert "왜 그렇게 되는지" not in text
    assert "(출처: notes.md)" in text


def test_step_three_without_a_source_leaves_the_parenthesis_out_instead_of_saying_material():
    text = f.assertion_question("Transformer는 병렬 학습이 가능한 모델이다.", "", "definition")
    assert "출처" not in text


def test_a_closing_that_did_not_pass_never_opens_with_praise():
    quoted = f.feedback_line("selfattention으로 단어간 관계를 계산", ["definition", "mechanism"])
    assert quoted.startswith("여기까지 하자 — ")
    assert not quoted.startswith("좋아")
    assert f.feedback_line("", ["mechanism"]).startswith("여기까지 하자")
    # 통과한 마무리는 그대로 칭찬으로 연다
    assert f.feedback_line("최댓값만 남겨", []).startswith("좋아")


@pytest.mark.parametrize("text,shown,kind", [
    ("그건 논문 제목이야", True, "meta"),
    ("그건 논문 제목이ㅑㅇ", True, "meta"),
    ("그거 아닌데", True, "meta"),
    ("이건 내가 쓴 말이 아닌데", True, "meta"),
    # 자료를 보여준 직후가 아니면 같은 말도 진짜 답이다
    ("그건 논문 제목이야", False, ""),
    ("그건 어텐션이야", False, ""),
    # 말머리 뒤에 설명이 길게 붙으면 답이다
    ("그건 논문 제목이고, 어텐션으로 단어 사이 관계를 계산해서 다음 단어를 예측하는 구조야", True, ""),
    ("그건 어텐션으로 단어 사이 관계를 계산해서 다음 단어를 예측하는 구조야", True, ""),
    # 말머리가 없으면 짧아도 답이다
    ("논문 제목이야", True, ""),
    ("어텐션이야", True, ""),
    # 포기·빈 답이 먼저다
    ("몰라", True, "give_up"),
    ("ㅇㅇ", True, "empty"),
])
def test_a_short_pointed_remark_after_the_material_is_meta_and_nothing_else(text, shown, kind):
    assert f.classify_reply(text, shown_material=shown) == kind


def test_a_bare_no_to_a_follow_up_is_a_give_up_but_a_sentence_with_no_is_an_answer():
    for reply in ("아니", "아뇨", "아니요", "아니.", "아니?"):
        assert f.classify_reply(reply) == "give_up", reply
    for reply in ("아니 그건 q랑 k를 내적하는 거야", "아니면 value를 더해", "아니라 attention 점수야"):
        assert f.classify_reply(reply) != "give_up", reply


def test_a_polite_question_is_rejected_so_the_template_speaks_in_the_app_voice():
    for polite in ("방금 말한 관계를 계산한다는 게 정확히 뭔가요?",
                   "관계를 계산한다는 게 정확히 무슨 뜻이에요?",
                   "관계를 계산한다는 부분을 조금 더 설명해주실래요?",
                   "관계를 계산한다는 건 어떻게 되는지 말씀해 보시겠어요?",
                   "관계를 계산한다는 게 무슨 뜻입니까?"):
        assert f.validate_question(polite, allowed_text="관계를 계산한다") == "존댓말", polite
    assert f.validate_question("관계를 계산한다는 게 정확히 무슨 뜻이야?", allowed_text="관계를 계산한다") is None


def test_definition_step_two_narrows_with_one_sentence_not_a_word_pick():
    """"단어 하나만 골라볼래?"는 모른다고 한 사람에게 기계적이었다(2026-12-11 RoPE)."""
    assert "단어" not in f.FRAMES["definition"]["narrow"]
    with_quote, _ = f.build_question(f.HINT_STEP, "definition", quote="회전으로 위치를 넣는",
                                     learner_words="회전으로 위치를 넣는 거", topic="RoPE")
    assert with_quote.startswith('네가 "회전으로 위치를') and with_quote.endswith(
        "그게 어떤 걸 하는 건지 한 문장으로만 말해볼래?")
    bare, _ = f.build_question(f.HINT_STEP, "definition", learner_words="", topic="RoPE")
    assert bare == "한 문장으로만 말해볼래?"
    # 다른 차원은 그대로
    other, _ = f.build_question(f.HINT_STEP, "mechanism", topic="RoPE")
    assert other == f.FRAMES["mechanism"]["narrow"]
