"""주제 후보 검사 — "Rope에 대해 배웠어"가 주제가 되지 않게.

추출기는 "사용자 표현 그대로, 일반화 금지"라는 지시를 받는다. 그래서 문장 하나나 설명의
한 조각이 나와도 지시를 어긴 게 아니다 — 나온 결과를 코드가 거른다.
"""
from app.domain.topics import asked_about, clean_topics

EXPLANATION = "셀프어텐션은 문장 안에서 토큰 간 관계성을 계산해서 다음 단어를 예측하는 메커니즘이야"


def test_a_whole_sentence_becomes_the_concept_name():
    assert clean_topics(["Rope에 대해 배웠어"]) == ["Rope"]
    assert clean_topics(["오늘 도커 공부했어"]) == ["도커"]
    assert clean_topics(["멀티 헤드 어텐션에 관해서 들었어"]) == ["멀티 헤드 어텐션"]
    assert clean_topics(["Rope에 대해서만 배웠다고 했잖아"]) == ["Rope"]   # 꼬리가 겹쳐도


def test_a_clause_lifted_out_of_an_explanation_is_dropped():
    assert clean_topics(["문장 안에서 토큰 간 관계성"], EXPLANATION) == []
    assert clean_topics(["다음 단어 예측"], EXPLANATION) == []


def test_the_topic_itself_survives_even_though_it_appears_in_the_explanation():
    """개념 이름은 설명 안에도 당연히 나온다 — 겹침만으로 버리면 진짜 주제가 사라진다."""
    assert clean_topics(["셀프 어텐션", "멀티 헤드 어텐션"], EXPLANATION) == \
        ["셀프 어텐션", "멀티 헤드 어텐션"]


def test_a_sentence_that_still_has_a_predicate_is_dropped():
    assert clean_topics(["이건 좀 어려웠다", "그게 핵심이야"]) == []


def test_nested_duplicates_keep_only_the_first():
    assert clean_topics(["self attention", "self attention의 QKV 계산"]) == ["self attention"]


def test_an_overlong_candidate_is_dropped():
    assert clean_topics(["아" * 40]) == []
    assert clean_topics(["토큰 사이 관계를 계산하는 어텐션 구조 전반"]) == []  # 다섯 어절


def test_everything_rejected_means_we_ask_again_instead_of_inventing_a_topic():
    """빈 목록 = "뭘 공부했는지 조금 더 말해줄래요?"로 간다(가짜 주제로 세션을 열지 않는다)."""
    assert clean_topics(["그게 핵심이야", "음 그렇구나 알겠어", "ㅇㅇ"], EXPLANATION) == []


# ---------------- 세션 중 질문인가 ----------------

def test_a_short_request_is_a_question_and_gives_the_name_left_over():
    assert asked_about("어텐션 뭐야") == "어텐션"
    assert asked_about("RoPE 설명해줘?") == "RoPE"


def test_a_request_with_only_deictics_means_the_current_topic():
    assert asked_about("그거 설명해줘") == ""
    assert asked_about("다시 알려줘") == ""


def test_a_hedged_answer_ending_in_a_question_mark_is_still_an_answer():
    assert asked_about("q랑 k 내적 아닌가?") is None
    assert asked_about("도커는 이미지를 실행하는 거야") is None
    assert asked_about("") is None


def test_a_long_message_is_an_answer_even_if_it_ends_like_a_request():
    assert asked_about("어텐션은 q와 k를 내적해서 가중치를 만들고 v를 섞는 건데 한번 설명해줘") is None


def test_a_concept_name_that_ends_like_a_predicate_syllable_survives():
    """"게임"의 "임"은 서술어가 아니다 — 한 음절 어미로 개념 이름을 버리면 안 된다."""
    assert clean_topics(["데이터프레임", "게임", "키 프레임"]) == ["데이터프레임", "게임", "키 프레임"]
    assert clean_topics(["Rope에 대해 배웠어"]) == ["Rope"]
    assert clean_topics(["그건 회전이야"]) == []


def test_overlap_counts_whole_words_not_prefixes_across_a_space():
    from app.domain.topics import _overlap
    assert _overlap("각도", "각 도형을 본다") == 0.0


# ---------------- 추출기가 지어낸 주제 ----------------

def test_a_topic_must_appear_in_what_the_learner_wrote():
    from app.domain.topics import grounded
    said = "Transformers에 대해 설명해줘"
    assert grounded(["파인튜닝"], said) == []                    # 지어낸 주제
    assert grounded(["RoPE", "Transformers"], said) == ["Transformers"]
    assert grounded([], said) == []


def test_grounding_ignores_case_spacing_and_hyphens_but_does_not_translate():
    from app.domain.topics import grounded
    assert grounded(["셀프 어텐션"], "셀프어텐션 공부했어") == ["셀프 어텐션"]
    assert grounded(["Self-Attention"], "self attention이 재밌었어") == ["Self-Attention"]
    assert grounded(["multi-head attention"], "오늘 MultiHead Attention 봤어") == ["multi-head attention"]
    assert grounded(["Transformers"], "transformer 봤어") == ["Transformers"]    # 영문 복수형
    # 한영 표기 차이는 맞추지 않는다 — 놓치는 쪽이 지어내는 쪽보다 낫다
    assert grounded(["트랜스포머"], "Transformer 봤어") == []


def test_canonical_strips_what_clean_topics_would_strip():
    from app.domain.topics import canonical
    assert canonical("Rope에 대해 배웠어") == "Rope"
    assert canonical("RoPE") == "RoPE"


def test_a_request_tail_is_not_part_of_the_topic_name():
    """"Transformers에 대해 설명해줘"가 주제 이름 그대로 열렸다(2026-12-11)."""
    from app.domain.topics import clean_topics
    cases = {
        "Transformers에 대해 설명해줘": "Transformers",
        "RoPE 알려줘": "RoPE",
        "Transformer가 뭐야?": "Transformer",
        "어텐션이 뭔지 궁금해": "어텐션",
        "RoPE에 대해서 설명해줄래": "RoPE",
        "Rope에 대해 배웠어": "Rope",
    }
    for raw, name in cases.items():
        assert clean_topics([raw]) == [name], raw
    # 설명이 이름의 일부인 개념은 그대로
    assert clean_topics(["설명 가능한 AI"]) == ["설명 가능한 AI"]
