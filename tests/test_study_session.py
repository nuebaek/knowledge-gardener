"""인출연습 세션 상태(StudySessionState)의 '기록' 로직 단위 테스트.

LLM이 하는 판단(explained/partial/skip)이 아니라, 그 판정을 상태에 올바르게 적재하는지만
검사한다 — 순수 함수라 LLM 호출도 fixture도 필요 없다.
"""
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage

from app.domain.rubric import recall_question
from app.rag.study_session import new_session, apply_verdict, is_complete


def test_new_session_puts_all_topics_in_pending():
    state = new_session(["레이어 캐시", "bind-mount"])
    assert state["pending"] == ["레이어 캐시", "bind-mount"]
    assert state["answered"] == []
    assert state["seedlings"] == []


def test_explained_topic_records_user_wording():
    """설명한 토픽은 사용자 표현 그대로 answered 에 남는다 (표현 업그레이드 금지 원칙)."""
    state = new_session(["레이어 캐시"])
    state = apply_verdict(state, "레이어 캐시", "explained", "변경 없는 층을 재사용해서 빌드가 빨라짐")

    assert state["answered"] == [
        {"topic": "레이어 캐시", "explanation": "변경 없는 층을 재사용해서 빌드가 빨라짐"}
    ]
    assert state["seedlings"] == []


def test_skipped_topic_becomes_seedling_not_dropped():
    """회귀: 스킵한 토픽이 조용히 사라지지 않고 seedlings 에 남아야 한다."""
    state = new_session(["레이어 캐시", "bind-mount"])
    state = apply_verdict(state, "레이어 캐시", "explained", "변경 없는 층 재사용")
    state = apply_verdict(state, "bind-mount", "skip", "모르겠어 넘어가")

    seedling_topics = [s["topic"] for s in state["seedlings"]]
    answered_topics = [a["topic"] for a in state["answered"]]

    assert "bind-mount" in seedling_topics          # 🌱 로 남았다
    assert "bind-mount" not in answered_topics       # answered 로 잘못 새지 않았다


def test_partial_attempt_goes_to_seedling_with_its_wording():
    """불확실한 시도(partial)는 answered 로 새지 않고 시도한 말 그대로 🌱 에 남는다."""
    state = new_session(["LoRA"])
    state = apply_verdict(state, "LoRA", "partial", "어댑터를 끼워서 일부만 학습하는 거... 맞나?")

    assert state["answered"] == []
    assert state["seedlings"] == [
        {"topic": "LoRA", "user_wording": "어댑터를 끼워서 일부만 학습하는 거... 맞나?"}
    ]


def test_addressed_topic_leaves_pending():
    """회귀: 한 번 다룬 토픽은 pending 에서 빠져 다시 안 물어봐야 한다."""
    state = new_session(["레이어 캐시", "bind-mount"])
    state = apply_verdict(state, "레이어 캐시", "explained", "...")

    assert "레이어 캐시" not in state["pending"]
    assert state["pending"] == ["bind-mount"]        # 안 다룬 것만 남는다


def test_session_not_complete_until_all_topics_addressed():
    state = new_session(["레이어 캐시", "bind-mount"])
    assert is_complete(state) is False

    state = apply_verdict(state, "레이어 캐시", "explained", "...")
    assert is_complete(state) is False               # bind-mount 아직 안 다룸

    state = apply_verdict(state, "bind-mount", "skip", "...")
    assert is_complete(state) is True                # 둘 다 다뤘으니 종료 가능


# --- study_node: LLM(MagicMock)이 낸 결과를 받아 상태에 적재하는 노드 로직 ------
from app.schemas.rag import DimScore, RubricResult  # noqa: E402
from app.rag.nodes import FINALIZE_CONFIRM_MESSAGE, make_study_node  # noqa: E402


def _rubric(depth=(2, 2, 0, 0), hedged=False, skipped=False):
    """judge LLM의 관찰 결과. depth=(정의, 원리, 적용, 연결). 기본값은 확신 있고 깊이 4(통과)."""
    d, m, a, c = (0, 0, 0, 0) if skipped else depth
    return RubricResult(
        skipped=skipped, hedged=hedged,
        definition=DimScore(evidence="", score=d), mechanism=DimScore(evidence="", score=m),
        application=DimScore(evidence="", score=a), connection=DimScore(evidence="", score=c),
    )


def _study_node_with(rubric: RubricResult):
    """judge가 rubric을 내도록 고정한 fake LLM으로 study_node를 만든다.
    gen_llm(토픽 추출용)은 이 테스트들이 안 건드리니 같은 mock을 재사용."""
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = rubric
    study_node, _, _, _ = make_study_node(llm, llm, search_sources=lambda topic: [])
    return study_node


def _study_node_with_sequence(rubrics: list[RubricResult]):
    """호출마다 rubrics를 순서대로 내는 fake LLM으로 study_node를 만든다(다회 라운드 테스트용)."""
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.side_effect = rubrics
    study_node, _, _, _ = make_study_node(llm, llm, search_sources=lambda topic: [])
    return study_node


def test_study_node_records_answer_and_asks_next_when_topics_remain():
    """남은 토픽이 있으면: 현재 답을 answered로 옮기고, 다음 토픽 질문을 messages에 붙인다."""
    study_node = _study_node_with(_rubric())
    state = {"messages": [HumanMessage("변경 없는 층 재사용")],
             "pending": ["레이어 캐시", "bind-mount"], "answered": [], "seedlings": []}

    out = study_node(state)

    assert out["pending"] == ["bind-mount"]                          # 현재 토픽 빠짐
    assert out["answered"] == [{"topic": "레이어 캐시", "explanation": "변경 없는 층 재사용"}]
    assert "bind-mount" in out["messages"][0].content               # 다음 토픽 질문 붙음


def test_study_node_sends_dont_know_to_the_hint_step_not_to_the_next_topic():
    """"모르겠어"는 바로 넘기지 않는다 — 힌트 칸으로 내려간다(자료가 없으면 거기서 말해준다)."""
    study_node = _study_node_with(_rubric(skipped=True))
    state = {"messages": [HumanMessage("모르겠어")],
             "pending": ["레이어 캐시"], "answered": [], "seedlings": []}

    out = study_node(state)

    assert out["ladder_step"] == 2            # 힌트 칸
    assert "pending" not in out               # 주제를 닫지 않았다


def test_study_node_asks_finalize_confirmation_on_last_topic():
    """마지막 토픽이면: 바로 저장하지 않고 "정리할까요?" 확인부터 묻는다(awaiting_finalize=True).
    (곧장 저장하면 사용자가 더 얘기하고 싶어도 끊겨버리는 문제가 된다.)"""
    study_node = _study_node_with(_rubric(skipped=True))
    state = {"messages": [HumanMessage("모르겠어")], "ladder_step": 3,
             "pending": ["레이어 캐시"], "answered": [], "seedlings": []}

    out = study_node(state)

    assert out["pending"] == []
    # 아무것도 관찰되지 않은 포기 — 요구한 것 전부가 "빠진 것"으로 남아야 복습이 집어낸다
    assert out["seedlings"] == [{"topic": "레이어 캐시", "user_wording": "모르겠어",
                                 "weak": ["definition", "mechanism"]}]
    assert out["awaiting_finalize"] is True
    assert out["messages"][0].content.endswith(FINALIZE_CONFIRM_MESSAGE)
    assert is_complete(out) is True


def test_study_node_stays_on_topic_without_touching_pending_when_deepening():
    """stay_on_topic=True면: pending/answered/seedlings는 안 건드리고 버퍼(current_explanation)만 쌓는다.
    (건드리면 파고드는 도중에 토픽이 끝난 걸로 잘못 기록되는 버그가 된다.)"""
    study_node = _study_node_with(
        _rubric(depth=(1, 1, 0, 0))  # 요구 차원(정의·원리)이 1점 → 꼬리질문
    )
    state = {"messages": [HumanMessage("추론은 prefill과 decode로 나뉘어")],
             "pending": ["LLM Inference"], "answered": [], "seedlings": []}

    out = study_node(state)

    assert "pending" not in out and "answered" not in out and "seedlings" not in out
    assert out["current_explanation"] == "추론은 prefill과 decode로 나뉘어"
    assert out["messages"][0].content.startswith("LLM Inference 얘기를 조금 더 해보자.")
    assert out["ladder_step"] == 1


def test_study_node_accumulates_explanation_across_deepen_then_resolve():
    """파고들기 라운드의 원문이 최종 기록에서 안 사라지고, 다음 라운드 답과 이어 붙어 기록된다
    (표현 그대로 원칙 — 첫 라운드 원문을 버리면 안 됨)."""
    study_node = _study_node_with_sequence([
        _rubric(depth=(1, 1, 0, 0)),
        _rubric(depth=(2, 2, 0, 1)),
    ])
    state = {"messages": [HumanMessage("추론은 prefill과 decode로 나뉘어")],
             "pending": ["LLM Inference"], "answered": [], "seedlings": []}

    round1 = study_node(state)
    state = {
        **state, **round1,
        "messages": state["messages"] + round1["messages"]
        + [HumanMessage("prefill은 kv cache 만들고, decode는 순차 생성")],
    }
    round2 = study_node(state)

    assert round2["pending"] == []
    assert round2["answered"] == [{
        "topic": "LLM Inference",
        "explanation": "추론은 prefill과 decode로 나뉘어\nprefill은 kv cache 만들고, decode는 순차 생성",
    }]
    assert round2["current_explanation"] == ""
    assert round2["ladder_step"] == 0  # 다음 토픽은 사다리를 처음부터


def test_study_node_stops_following_up_at_cap_and_records_weak_dims():
    """꼬리질문 상한(2회)에 닿으면 더 묻지 않고 🌱로 넘기며, 약한 항목을 함께 남긴다
    (상한이 없으면 judge가 계속 얕다고 할 때 같은 토픽에서 무한 질문)."""
    study_node = _study_node_with(_rubric(depth=(1, 0, 1, 0)))
    state = {"messages": [HumanMessage("세 번째 시도")], "pending": ["Docker"],
             "answered": [], "seedlings": [], "current_explanation": "첫 시도\n두 번째 시도",
             "ladder_step": 3}

    out = study_node(state)

    assert out["pending"] == []
    assert out["seedlings"] == [{
        "topic": "Docker",
        "user_wording": "첫 시도\n두 번째 시도\n세 번째 시도",
        "weak": ["definition", "mechanism"],  # 규칙 2 — 요구 차원만, 미관찰은 제외
    }]
    assert out["ladder_step"] == 0


def test_confident_but_hedged_deep_explanation_still_goes_to_seedling():
    """깊이는 통과해도 스스로 얼버무렸으면(hedged) answered가 아니라 🌱 — 확신 없는 이해는 다시 꺼낸다."""
    study_node = _study_node_with(_rubric(depth=(2, 2, 1, 1), hedged=True))
    state = {"messages": [HumanMessage("음.. 아마 이런 거 같은데")], "pending": ["LoRA"],
             "answered": [], "seedlings": []}

    out = study_node(state)

    assert out["answered"] == []
    assert out["seedlings"][0]["topic"] == "LoRA"


# --- confirm_finalize_node: "정리해서 저장할까요?"에 대한 답 처리 -----------------
from app.schemas.rag import TopicList                                    # noqa: E402


def _confirm_finalize_node_with(extracted: TopicList, write_daily_note):
    """토픽 추출기가 extracted를 내도록 고정한 fake LLM으로 confirm_finalize_node를 만든다."""
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = extracted
    _, _, confirm_finalize_node, _ = make_study_node(llm, llm, search_sources=lambda topic: [])
    return confirm_finalize_node


def _finished_session_state(reply: str):
    """세 토픽을 다 다루고 awaiting_finalize 상태에서 reply를 받은 상태."""
    return {
        "messages": [
            HumanMessage("오늘 Transformer 공부했어. self attention, positional encoding, multi head attention"),
            AIMessage(FINALIZE_CONFIRM_MESSAGE),
            HumanMessage(reply),
        ],
        "pending": [],
        "answered": [{"topic": "self attention", "explanation": "Query/Key/Value로 관련도를 계산해"}],
        "seedlings": [
            {"topic": "positional encoding", "user_wording": "모르겠어"},
            {"topic": "multi head attention", "user_wording": "잘 모르겠어"},
        ],
        "umbrella": "Transformer",
    }


def test_confirm_finalize_saves_when_user_says_yes(tmp_path, monkeypatch):
    """회귀: "응 저장해줘"에 저장이 실행돼야 한다.

    대화 전체를 토픽 추출기에 넣던 시절에는 세션을 시작시킨 발화가 매번 재추출돼서
    topics가 비지 않았고, 저장 대신 이미 끝낸 첫 토픽(self attention)을 다시 물었다.
    """
    saved = []
    monkeypatch.setattr("app.rag.nodes.save_raw_session", lambda **kw: tmp_path / "raw.md")
    monkeypatch.setattr("app.rag.nodes.write_daily_note",
                        lambda **kw: saved.append(kw) or (tmp_path / "transformer.md"))

    # 추출기가 "응 저장해줘"에서 아무 주제도 못 찾는 정상 케이스
    llm = MagicMock()
    extractor = llm.with_structured_output.return_value
    extractor.invoke.return_value = TopicList(topics=[], umbrella="")
    _, _, node, _ = make_study_node(llm, llm, search_sources=lambda topic: [])

    out = node(_finished_session_state("응 저장해줘"))

    assert out["awaiting_finalize"] is False
    assert out["saved_documents"] == [{"type": "dailynote", "file_name": "transformer.md"}]
    assert "저장했어요" in out["messages"][0].content
    assert "pending" not in out                      # 새 세션을 열지 않는다

    # 추출기에 들어간 건 사용자의 답 한 줄뿐 — 세션을 시작시킨 발화가 섞이면 안 된다.
    prompt_text = str(extractor.invoke.call_args.args[0])
    assert "응 저장해줘" in prompt_text
    assert "오늘 Transformer 공부했어" not in prompt_text


def test_confirm_finalize_ignores_already_covered_topics(tmp_path, monkeypatch):
    """추출기가 이미 다룬 토픽을 뱉어도(짧은 답변에서 흔함) 재질문하지 않고 저장한다."""
    monkeypatch.setattr("app.rag.nodes.save_raw_session", lambda **kw: tmp_path / "raw.md")
    monkeypatch.setattr("app.rag.nodes.write_daily_note", lambda **kw: tmp_path / "transformer.md")

    node = _confirm_finalize_node_with(
        TopicList(topics=["self attention", "positional encoding"], umbrella="Transformer"), None)
    out = node(_finished_session_state("응 저장해줘"))

    assert out["saved_documents"] == [{"type": "dailynote", "file_name": "transformer.md"}]
    assert "pending" not in out


def test_confirm_finalize_continues_session_on_new_topic(tmp_path):
    """"더 이야기하고 싶은 게 있으면" 경로: 새 주제를 말하면 저장 대신 세션을 이어간다."""
    node = _confirm_finalize_node_with(
        TopicList(topics=["residual connection"], umbrella="Transformer"), None)
    out = node(_finished_session_state("아 맞다 residual connection도 배웠어"))

    question, dims = recall_question("residual connection")
    assert out["pending"] == ["residual connection"]
    assert out["awaiting_finalize"] is False
    assert out["messages"][0].content == question  # LLM이 아니라 템플릿이 쓴 문장
    assert out["required_dims"] == list(dims)
    assert "saved_documents" not in out


def test_daily_note_shows_weak_dims_of_seedling_in_korean():
    from app.rag.study_session import serialize_for_daily_note

    state = new_session(["Docker"])
    state = apply_verdict(state, "Docker", "partial", "이미지로 배포", weak=["mechanism", "connection"])

    note = serialize_for_daily_note(state)
    assert "- Docker: 이미지로 배포" in note
    assert "약한 부분: 원리, 연결" in note


# --- 마무리 질문 뒤 이미 끝낸 주제를 다시 말했을 때 (2026-12-11 오너 로컬 테스트) -------

def _transformers_done_state(reply: str):
    return {
        "messages": [
            HumanMessage("Transformers에 대해 설명해줘"),
            AIMessage(FINALIZE_CONFIRM_MESSAGE),
            HumanMessage(reply),
        ],
        "pending": [],
        "answered": [],
        "seedlings": [{"topic": "Transformers", "user_wording": "selfattention으로 단어간 관계를 계산"}],
        "umbrella": "",
    }


def test_an_invented_topic_does_not_open_a_new_round(tmp_path, monkeypatch):
    """"Transformers에 대해 설명해줘"에서 추출기가 "파인튜닝"을 지어냈고, 봇은 파인튜닝을 물었다."""
    saved = []
    monkeypatch.setattr("app.rag.nodes.save_raw_session", lambda **kw: saved.append(kw) or tmp_path / "raw.md")
    monkeypatch.setattr("app.rag.nodes.write_daily_note", lambda **kw: saved.append(kw) or tmp_path / "n.md")

    for extracted in (["파인튜닝"], ["파인튜닝", "Transformers"], ["Transformers"],
                      ["Transformer"], ["transformers"], []):   # 철자만 다른 것도 같은 주제
        node = _confirm_finalize_node_with(TopicList(topics=extracted, umbrella="Transformers"), None)
        out = node(_transformers_done_state("Transformers에 대해 설명해줘"))

        assert "pending" not in out, extracted                  # 새 주제를 열지 않는다
        assert "파인튜닝" not in out["messages"][0].content
        # 조용히 저장하지도 않고, 이미 했다고 알려준다
        assert out["messages"][0].content == "Transformers는 방금 했어. 저장할까?"
        assert "saved_documents" not in out and "awaiting_finalize" not in out
    assert saved == []


def test_a_real_new_topic_is_still_taken_even_with_a_different_spelling(tmp_path):
    node = _confirm_finalize_node_with(
        TopicList(topics=["Residual Connection"], umbrella="Transformer"), None)
    out = node(_finished_session_state("아 맞다 residual-connection도 배웠어"))
    assert out["pending"] == ["Residual Connection"]


def test_saying_yes_after_the_notice_still_saves(tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.nodes.save_raw_session", lambda **kw: tmp_path / "raw.md")
    monkeypatch.setattr("app.rag.nodes.write_daily_note", lambda **kw: tmp_path / "t.md")
    node = _confirm_finalize_node_with(TopicList(topics=[], umbrella=""), None)
    out = node(_transformers_done_state("응 저장해줘"))
    assert out["saved_documents"] == [{"type": "dailynote", "file_name": "t.md"}]


def test_a_request_to_save_saves_even_if_it_names_a_finished_topic(tmp_path, monkeypatch):
    """"Transformers 노트로 저장해줘"는 저장이고, "Transformers에 대해 설명해줘"는 방금 했다는 알림이다."""
    monkeypatch.setattr("app.rag.nodes.save_raw_session", lambda **kw: tmp_path / "raw.md")
    monkeypatch.setattr("app.rag.nodes.write_daily_note", lambda **kw: tmp_path / "t.md")
    node = _confirm_finalize_node_with(TopicList(topics=["Transformers"], umbrella=""), None)

    for reply in ("Transformers 노트로 저장해줘", "응 Transformers 저장해", "저장"):
        out = node(_transformers_done_state(reply))
        assert out["saved_documents"] == [{"type": "dailynote", "file_name": "t.md"}], reply

    out = node(_transformers_done_state("Transformers에 대해 설명해줘"))
    assert out["messages"][0].content == "Transformers는 방금 했어. 저장할까?"
    assert "saved_documents" not in out

    # 거절은 저장이 아니다
    out = node(_transformers_done_state("Transformers는 저장하지 마"))
    assert "saved_documents" not in out


# --- 2026-12-11 오너 로컬 테스트(2855004): 거절, 정리 안 된 이름 ------------------------

def test_refusing_to_save_does_not_save_and_the_next_topic_starts_a_new_round(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr("app.rag.nodes.save_raw_session", lambda **kw: saved.append(kw) or tmp_path / "raw.md")
    monkeypatch.setattr("app.rag.nodes.write_daily_note", lambda **kw: saved.append(kw) or tmp_path / "n.md")
    node = _confirm_finalize_node_with(TopicList(topics=["RoPE"], umbrella=""), None)

    for reply in ("아니", "아니요", "안 해", "됐어"):
        out = node(_transformers_done_state(reply))
        assert out["messages"][0].content == "알겠어, 저장 안 할게. 다른 주제로 이어가려면 말해줘.", reply
        assert out["awaiting_finalize"] is False
        assert out["answered"] == [] and out["seedlings"] == []
    assert saved == []

    # 거절 뒤 상태로 새 주제를 말하면 이미 끝낸 주제 알림이 아니라 새 라운드(질문)가 열린다
    after = {**_transformers_done_state("RoPE도 배웠어"), **{k: out[k] for k in ("answered", "seedlings", "umbrella")}}
    opened = node(after)
    assert opened["pending"] == ["RoPE"] and "saved_documents" not in opened


def test_a_raw_name_left_in_an_old_checkpoint_is_announced_by_its_clean_name():
    """"Rope에 대해 배웠어는 방금 했어"가 나왔던 상태 — 알림은 정리된 이름으로 말한다."""
    node = _confirm_finalize_node_with(TopicList(topics=["Rope"], umbrella=""), None)
    state = _transformers_done_state("오늘은 rope에 대해 배웠어")
    state["seedlings"] = [{"topic": "Rope에 대해 배웠어", "user_wording": "회전으로 위치를 넣는다"}]

    out = node(state)
    assert out["messages"][0].content == "Rope는 방금 했어. 저장할까?"


def test_verdicts_store_the_clean_topic_name():
    state = new_session(["Rope에 대해 배웠어"])
    assert state["pending"] == ["Rope"]
    state = apply_verdict({**state, "pending": ["Rope에 대해 배웠어"]}, "Rope에 대해 배웠어", "explained", "회전")
    assert [a["topic"] for a in state["answered"]] == ["Rope"]
