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
from app.rag.nodes import make_study_node  # noqa: E402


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
    study_node, *_ = make_study_node(llm, llm)
    return study_node


def _study_node_with_sequence(rubrics: list[RubricResult]):
    """호출마다 rubrics를 순서대로 내는 fake LLM으로 study_node를 만든다(다회 라운드 테스트용)."""
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.side_effect = rubrics
    study_node, *_ = make_study_node(llm, llm)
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


def test_study_node_ends_with_a_report_on_last_topic(isolated_writer):
    """마지막 토픽이면 저장 여부를 묻지 않고 곧장 🌱 리포트로 끝난다."""
    study_node = _study_node_with(_rubric(skipped=True))
    state = {"messages": [HumanMessage("모르겠어")], "ladder_step": 3,
             "pending": ["레이어 캐시"], "answered": [], "seedlings": []}

    out = study_node(state)

    assert out["pending"] == []
    # 아무것도 관찰되지 않은 포기 — 요구한 것 전부가 "빠진 것"으로 남아야 복습이 집어낸다
    assert out["seedlings"] == [{"topic": "레이어 캐시", "user_wording": "모르겠어",
                                 "weak": ["definition", "mechanism"]}]
    assert out["messages"][0].additional_kwargs["kind"] == "report"
    assert "저장할까요" not in out["messages"][0].content
    assert [d["type"] for d in out["saved_documents"]] == ["dailynote"]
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


# --- 리포트 -------------------------------------------------------------------

def test_the_report_names_what_was_missing_in_korean_with_the_material():
    from app.rag.study_session import build_report

    state = new_session(["Docker"])
    state = apply_verdict(state, "Docker", "partial", "이미지로 배포", weak=["mechanism", "connection"])
    state["noted"] = ["Kubernetes"]
    state["skipped_topics"] = ["네트워크"]

    title, body, _ = build_report(state, {"Docker": ("컨테이너는 이미지로 만든다", "data/processed/docker.md")})

    assert title == "Docker"
    assert "**Docker** — 빠진 것: 원리, 연결" in body
    assert '자료: "컨테이너는 이미지로 만든다" (data/processed/docker.md)' in body
    assert "### 다루지 못한 주제\n- 네트워크" in body and "### 메모한 개념\n- Kubernetes" in body


def test_the_report_says_when_the_material_has_nothing():
    from app.rag.study_session import build_report

    state = apply_verdict(new_session(["Docker"]), "Docker", "skip", "모르겠어", weak=["definition"])

    assert "자료에 없음" in build_report(state)[1]


def test_verdicts_store_the_clean_topic_name():
    state = new_session(["Rope에 대해 배웠어"])
    assert state["pending"] == ["Rope"]
    state = apply_verdict({**state, "pending": ["Rope에 대해 배웠어"]}, "Rope에 대해 배웠어", "explained", "회전")
    assert [a["topic"] for a in state["answered"]] == ["Rope"]
