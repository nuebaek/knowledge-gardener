"""주제 후보 검사 — "Rope에 대해 배웠어"가 주제가 되지 않게.

추출기는 "사용자 표현 그대로, 일반화 금지"라는 지시를 받는다. 그래서 문장 하나나 설명의
한 조각이 나와도 지시를 어긴 게 아니다 — 나온 결과를 코드가 거른다.
"""
from langchain_core.messages import AIMessage, HumanMessage

from app.domain.topics import clean_topics
from app.rag.study_session import learner_said, retrospective_lines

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


# ---------------- 추출기에 넣는 말 자체를 좁힌다 ----------------

def test_only_what_the_learner_said_goes_to_the_extractor():
    """봇 발화·도구 결과를 넣으면 봇이 되돌려준 인용이 다시 주제가 된다."""
    messages = [
        HumanMessage("오늘 셀프 어텐션 공부했어"),
        AIMessage("셀프 어텐션, 그게 뭐고 어떻게 그렇게 되는지 네 말로 설명해볼래?"),
        HumanMessage(EXPLANATION),
        AIMessage("좋아. 다음은?"),
        HumanMessage("오늘 배운 거 정리해줘"),
    ]
    lines = retrospective_lines(messages, said=EXPLANATION)

    assert "오늘 셀프 어텐션 공부했어" in lines
    assert "오늘 배운 거 정리해줘" in lines
    assert EXPLANATION not in lines          # 이번 세션에서 한 설명은 주제의 재료가 아니다
    assert "네 말로 설명해볼래" not in lines  # 봇 발화도 아니다


def test_learner_said_collects_every_explanation_in_this_session():
    state = {"answered": [{"topic": "A", "explanation": "에이 설명"}],
             "seedlings": [{"topic": "B", "user_wording": "비 설명"}],
             "current_explanation": "지금 쓰는 중"}
    said = learner_said(state)
    assert "에이 설명" in said and "비 설명" in said and "지금 쓰는 중" in said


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


def test_mentioned_finds_a_finished_topic_in_the_learners_words():
    from app.domain.topics import mentioned
    assert mentioned(["Transformers", "RoPE"], "Transformers에 대해 설명해줘") == ["Transformers"]
    assert mentioned(["Transformers"], "응 저장해줘") == []


def test_asks_to_save_reads_a_request_and_not_a_refusal():
    from app.domain.topics import asks_to_save
    for yes in ("저장", "응 저장해줘", "Transformers 노트로 저장해줘", "네 저장해주세요"):
        assert asks_to_save(yes), yes
    for no in ("Transformers에 대해 설명해줘", "응", "저장하지 마", "저장 말고 더 할래", ""):
        assert not asks_to_save(no), no


def test_refuses_to_save_pairs_with_asks_to_save():
    from app.domain.topics import asks_to_save, refuses_to_save
    for no in ("아니", "아니요", "아뇨", "안 해", "안해", "됐어", "괜찮아", "싫어", "저장하지 마", "저장 말고", "아니 저장 안 해"):
        assert refuses_to_save(no), no
        assert not asks_to_save(no), no
    # 긴 말이나 새 주제, 저장 요청, 되묻기는 거절이 아니다
    for other in ("응", "저장해줘", "응 저장해", "아니 근데 RoPE도 배웠어", "아 맞다 residual connection도 배웠어", "아니 없어", "없어",
                  "노트에 대해 설명해줘", "Transformers에 대해 설명해줘", ""):
        assert not refuses_to_save(other), other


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
