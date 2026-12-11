"""에이전트 그래프의 '전이'를 검사하는 통합 테스트.

단위 테스트(test_study_session.py)가 기록 로직을, 여기서는 그 기록이 그래프·서비스 경로를
타고 나갈 때(라우팅, 응답 조립)를 검사한다. LLM은 전부 가짜라 결정적이고, 임베딩/벡터스토어도
안 탄다(qa_graph를 주입하므로).
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.domain.rubric import recall_question
from app.rag.graph import build_agent_graph
from app.rag.nodes import FINALIZE_CONFIRM_MESSAGE
from app.rag.tools import make_tools
from app.schemas.rag import DimScore, RubricResult, TopicList
from app.services.rag_service import converse


# ---------------- 가짜 LLM ----------------

class _Structured:
    """with_structured_output(TopicList)이 돌려주는 러너. 큐가 비면 마지막 값을 반복한다."""

    def __init__(self, queue):
        self.queue = list(queue)

    def invoke(self, messages):
        return self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]


class _TurnResults:
    """with_structured_output(RubricResult)이 돌려주는 러너 — study_turn(판정 1회 호출)용.
    verdict는 순서대로 소비한다(마지막은 반복). 질문 문장은 decide()가 코드로 만든다."""

    def __init__(self, verdicts):
        self.verdicts = list(verdicts)

    def invoke(self, messages):
        verdict = self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
        # verdict 라벨을 같은 결과가 나오는 루브릭 관찰값으로 바꾼다(깊이 4 = 통과).
        score = 0 if verdict == "skip" else 2
        dims = {k: DimScore(evidence="", score=score if k in ("definition", "mechanism") else 0)
                for k in ("definition", "mechanism", "application", "connection")}
        return RubricResult(skipped=verdict == "skip", hedged=verdict == "partial", **dims)


class FakeLLM:
    """agent 노드(tool-calling) / 구조화 출력(TopicList, RubricResult) 갈래를 한 객체로
    흉내낸다. 갈래 구분은 실제로 들어온 프롬프트 모양으로 하므로, 배선이 어긋나면 여기서
    드러난다. 인출 질문은 더 이상 LLM이 쓰지 않는다 — 코드 템플릿이라 이 fake를 안 탄다."""

    def __init__(self, *, topics=(), umbrella="", verdicts=("explained",), tool_plan=None, confirm_topics=None):
        self.topics = list(topics)
        self.umbrella = umbrella
        self.verdicts = list(verdicts)
        self.tool_plan = tool_plan or {}
        self.agent_calls = 0
        # confirm_finalize_node("정리할까요?" 답 처리)도 write_daily와 같은
        # with_structured_output(TopicList)을 타므로, 인스턴스당 러너 하나를 공유해 큐로
        # 순서를 준다 — 세션 시작 때 self.topics, 그 다음(confirm 단계) confirm_topics.
        self._topic_list_runner = None
        self.confirm_topics = confirm_topics

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        if schema is TopicList:
            if self._topic_list_runner is None:
                queue = [TopicList(topics=self.topics, umbrella=self.umbrella)]
                if self.confirm_topics is not None:
                    queue.append(TopicList(topics=self.confirm_topics))
                self._topic_list_runner = _Structured(queue)
            return self._topic_list_runner
        if schema is RubricResult:
            return _TurnResults(self.verdicts)
        raise AssertionError(f"예상하지 못한 스키마: {schema}")

    def invoke(self, messages):
        # agent 노드 경로 — 질문은 전부 템플릿이라 LLM으로 오는 건 이것뿐이다.
        self.agent_calls += 1
        history = messages[1:]
        last_human_at = max(i for i, m in enumerate(history) if isinstance(m, HumanMessage))
        already_ran_tool = any(isinstance(m, ToolMessage) for m in history[last_human_at:])
        if already_ran_tool:
            return AIMessage("정리해서 알려줄게요")  # tool 결과를 받은 뒤의 마무리 발화

        text = history[last_human_at].content
        for trigger, (name, args) in self.tool_plan.items():
            if trigger in text:
                return AIMessage("", tool_calls=[{"name": name, "args": dict(args), "id": f"call-{name}"}])
        return AIMessage("무슨 얘기인지 조금 더 알려줄래요?")


class _FakeQAGraph:
    def invoke(self, payload):
        return {"answer": "합성곱은 ...", "sources": ["data/processed/convolutional-networks.md"]}


class _FakeWriterLLM:
    """writer가 노트 본문을 만들 때 쓰는 LLM. 입력을 그대로 되돌려줘서, 사용자가 실제로 한
    말이 노트까지 전달됐는지를 테스트가 확인할 수 있게 한다."""

    def invoke(self, messages):
        return AIMessage("\n".join(str(m.content) for m in messages))


@pytest.fixture
def graph_env(isolated_writer, monkeypatch):
    from app.writer import writer

    monkeypatch.setattr(writer, "default_llm", lambda: _FakeWriterLLM())

    # 가짜 코퍼스 검색 — finalize가 🌱마다 이걸 불러 근거 경로를 붙인다. 실제 벡터스토어를
    # 안 태우면서 "토픽이 검색에 그대로 넘어갔는지"까지 확인할 수 있다.
    def _fake_search(topic):
        return [f"data/processed/{topic}.md"]

    def _build(excerpt=("", ""), **kwargs):
        # 2칸 힌트·3칸 발췌가 읽는 자료. 기본값은 "자료에 해당 대목이 없다".
        fake = FakeLLM(**kwargs)
        tools = make_tools(llm=fake, qa_graph=_FakeQAGraph())
        return fake, build_agent_graph(llm=fake, tools=tools, search_sources=_fake_search,
                                       judge_llm=fake, search_excerpt_fn=lambda topic, dim=None: excerpt)

    return _build


# ---------------- 인출 세션 전이 ----------------

def test_session_start_asks_for_topic_confirmation_first(graph_env):
    """write_daily는 곧장 질문하지 않고 추출한 주제를 먼저 확인받는다 — 프런트가 체크박스
    카드를 그릴 수 있도록 topics를 구조화된 필드로 돌려줘야 한다."""
    fake, graph = graph_env(topics=["레이어 캐시", "bind-mount"],
                            tool_plan={"오늘": ("write_daily", {})})

    res = converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "t1")

    assert res.awaiting_topic_confirm is True
    assert res.topics == ["레이어 캐시", "bind-mount"]
    assert res.tools_used == ["write_daily"]
    assert res.saved_documents == []


def test_session_start_delivers_recall_question_verbatim(graph_env):
    """확인 턴에서 만든 인출 질문이 agent를 거치지 않고 그대로 나가야 한다 —
    agent를 거치면 "힌트 금지" 제약을 모르는 모델이 질문을 다시 써버릴 수 있다."""
    fake, graph = graph_env(topics=["레이어 캐시", "bind-mount"],
                            tool_plan={"오늘": ("write_daily", {})})

    converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "t1")
    res = converse(graph, "이 주제로 시작", "t1")

    question, dims = recall_question("레이어 캐시")
    assert res.answer == question                   # agent가 다시 쓴 문장이 아니다
    assert fake.agent_calls == 1                    # tool 호출 판단 1회로 끝 — 재진입 없음
    assert res.awaiting_topic_confirm is False
    assert res.saved_documents == []                # 아직 저장된 건 없다
    # 질문이 요구한 차원이 상태에 실려야 다음 턴 판정이 그걸 쓴다
    state = graph.get_state({"configurable": {"thread_id": "t1"}}).values
    assert state["required_dims"] == list(dims) == ["definition", "mechanism"]


def test_session_start_respects_deselected_topics(graph_env):
    """체크 해제된 주제는 실제로 세션에서 빠져야 한다 — 카드가 장식이 아니라 진짜 필터."""
    fake, graph = graph_env(topics=["레이어 캐시", "bind-mount", "네트워크"],
                            tool_plan={"오늘": ("write_daily", {})})

    converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "t1b")
    res = converse(graph, "이 주제로 시작", "t1b", selected_topics=["bind-mount", "네트워크"])

    assert res.answer == recall_question("bind-mount")[0]  # 제외된 "레이어 캐시"는 묻지 않는다
    state = graph.get_state({"configurable": {"thread_id": "t1b"}}).values
    assert state["pending"] == ["bind-mount", "네트워크"]


def test_session_completes_and_reports_exactly_one_saved_document(graph_env):
    """study 노드가 저장한 데일리노트가 응답(saved_documents)에 실려야 한다.
    마지막 토픽 뒤엔 곧장 저장이 아니라 "정리할까요?" 확인이 먼저 오고, "없다"고 답해야
    저장된다(confirm_topics=[] → 추가 토픽 없음 → finalize)."""
    fake, graph = graph_env(topics=["레이어 캐시", "bind-mount"],
                            umbrella="Docker 배포",
                            verdicts=["explained", "explained"],
                            tool_plan={"오늘": ("write_daily", {})},
                            confirm_topics=[])

    converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "t2")
    converse(graph, "이 주제로 시작", "t2")
    mid = converse(graph, "변경 없는 층을 재사용해서 빌드가 빨라져", "t2")
    assert "bind-mount" in mid.answer              # 두 번째 토픽으로 넘어간다
    assert mid.saved_documents == []

    confirm = converse(graph, "호스트 디렉터리를 컨테이너에 그대로 붙이는 것", "t2")
    assert confirm.saved_documents == []            # 아직 안 저장됨 — 확인부터 물어봄
    assert confirm.answer.endswith(FINALIZE_CONFIRM_MESSAGE)  # 앞에 한 줄 피드백이 붙는다

    last = converse(graph, "아니 없어", "t2")

    assert [d.type for d in last.saved_documents] == ["dailynote"]
    assert last.saved_documents[0].file_name.endswith(".md")

    state = graph.get_state({"configurable": {"thread_id": "t2"}}).values
    assert state["pending"] == []
    assert [a["topic"] for a in state["answered"]] == ["레이어 캐시", "bind-mount"]
    assert state["seedlings"] == []
    # umbrella가 write_daily(세션 시작)에서 finalize까지 안 끊기고 그대로 실려왔는지 —
    # 끊기면 finalize_node가 ", ".join(topics)로 조용히 폴백해서 여기서만 드러난다.
    assert state["umbrella"] == "Docker 배포"


def test_finalize_confirmation_with_more_topics_resumes_session(graph_env):
    """"정리할까요?" 확인에 더 공부한 게 있다고 답하면 곧장 저장하지 않고, 그 답에서 새
    토픽을 뽑아 인출연습을 이어간다(write_daily와 같은 토픽 추출 방식 재사용)."""
    fake, graph = graph_env(topics=["레이어 캐시"],
                            verdicts=["explained"],
                            tool_plan={"오늘": ("write_daily", {})},
                            confirm_topics=["쿠버네티스"])

    converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "t5")
    converse(graph, "이 주제로 시작", "t5")
    confirm = converse(graph, "변경 없는 층 재사용", "t5")
    assert confirm.answer.endswith(FINALIZE_CONFIRM_MESSAGE)  # 앞에 한 줄 피드백이 붙는다
    assert confirm.saved_documents == []

    resumed = converse(graph, "쿠버네티스도 좀 봤어", "t5")

    assert resumed.answer == recall_question("쿠버네티스")[0]  # 새 토픽으로 인출 질문이 이어짐
    assert resumed.saved_documents == []             # 아직 저장 안 됨

    state = graph.get_state({"configurable": {"thread_id": "t5"}}).values
    assert state["pending"] == ["쿠버네티스"]
    assert state["awaiting_finalize"] is False


def test_all_skip_session_keeps_every_topic_as_seedling(graph_env, isolated_writer):
    """설명 못 한 토픽이 조용히 사라지지 않고 🌱로 노트에 남는지 — 그래프 경로까지 포함해서."""
    fake, graph = graph_env(topics=["레이어 캐시", "bind-mount"],
                            verdicts=["skip", "skip"],
                            tool_plan={"오늘": ("write_daily", {})},
                            confirm_topics=[])

    converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "t3")
    converse(graph, "이 주제로 시작", "t3")
    # "모르겠어"는 바로 넘기지 않고 힌트 칸으로 간다. 자료에 해당 대목이 없으니 그 다음
    # 칸에서 없다고 말하고 🌱로 넘긴다 — 토픽마다 두 번 묻고 끝난다.
    hint1 = converse(graph, "모르겠어", "t3")
    skip1 = converse(graph, "그래도 모르겠어", "t3")
    hint2 = converse(graph, "이것도 패스", "t3")
    skip2 = converse(graph, "그것도 모르겠어", "t3")  # 마지막 토픽 → "정리할까요?" 확인 질문
    last = converse(graph, "아니 없어", "t3")  # 확인에 "없다"고 답해야 실제로 저장됨

    assert hint1.recall == [] and hint2.recall == []   # 아직 주제를 닫지 않았다
    # 문서로 저장되기 전에도, 패스한 그 턴의 응답에 바로 "다시 꺼내볼 것"이 실려야
    # 채팅 화면에서 finalize를 기다리지 않고 인라인으로 보여줄 수 있다.
    assert skip1.recall == ["레이어 캐시"]
    assert skip2.recall == ["bind-mount"]
    assert "자료에도 없네" in skip1.answer   # 지어낸 발췌 대신 없다고 말한다
    assert last.recall == []  # 확인 질문 답변 턴엔 새로 seedling된 게 없음

    state = graph.get_state({"configurable": {"thread_id": "t3"}}).values
    assert [s["topic"] for s in state["seedlings"]] == ["레이어 캐시", "bind-mount"]
    assert state["answered"] == []

    saved = next((isolated_writer / "dailynote").glob("*.md")).read_text(encoding="utf-8")
    assert "다시 꺼내볼 것" in saved
    assert "bind-mount" in saved
    assert "data/processed/bind-mount.md" in saved  # 🌱마다 근거 문서 경로가 붙는다


def test_answered_topic_is_not_asked_again(graph_env):
    """이미 다룬 토픽을 다시 묻지 않는다 — pending에서 빠지는지 그래프 수준에서 확인."""
    fake, graph = graph_env(topics=["레이어 캐시", "bind-mount"],
                            verdicts=["explained", "explained"],
                            tool_plan={"오늘": ("write_daily", {})})

    converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "t4")
    first = converse(graph, "이 주제로 시작", "t4")
    second = converse(graph, "변경 없는 층 재사용", "t4")
    last = converse(graph, "호스트 디렉터리 연결", "t4")

    assert first.answer == recall_question("레이어 캐시")[0]
    assert "bind-mount" in second.answer and "레이어 캐시" not in second.answer
    assert last.answer.endswith(FINALIZE_CONFIRM_MESSAGE)  # 다 다뤘으면 다시 묻지 않고 마무리 확인


# ---------------- 저장/비저장 툴의 응답 형태 ----------------

def test_til_tool_reports_saved_document_and_lets_agent_speak(graph_env):
    """저장하는 툴은 saved_documents를 채우고, 마지막 발화는 agent가 한다(인출 세션과 반대)."""
    _, graph = graph_env(tool_plan={"회고": ("write_til", {
        "what": "그래프 배선 고침", "learned": "정적 엣지는 goto로 안 지워진다",
        "troubleshooting": "", "reflection": "테스트가 먼저였어야 했다",
        "actionplan": "", "keywords": ["langgraph"],
    })})

    res = converse(graph, "오늘 회고 남겨줘", "t5")

    assert [d.type for d in res.saved_documents] == ["til"]
    assert res.answer == "정리해서 알려줄게요"


def test_answer_question_returns_tool_answer_without_a_second_agent_call(graph_env):
    """회귀: 예전엔 모든 ToolMessage 본문을 Path(...)로 파싱해서 QA 답변까지 '저장된 문서'가 됐다."""
    fake, graph = graph_env(tool_plan={"뭐야": ("answer_question", {"question": "합성곱이 뭐야"})})

    res = converse(graph, "합성곱이 뭐야", "t6")

    assert res.saved_documents == []
    assert res.tools_used == ["answer_question"]
    assert res.sources == ["data/processed/convolutional-networks.md"]
    assert res.answer == "합성곱은 ...\n\n(출처: data/processed/convolutional-networks.md)"
    assert fake.agent_calls == 1


def test_topicless_start_falls_back_to_agent_without_opening_a_session(graph_env):
    """토픽을 못 뽑으면 세션을 열지 않고 agent가 되묻는다 — pending이 비어 있어야 한다."""
    _, graph = graph_env(topics=[], tool_plan={"오늘": ("write_daily", {})})

    res = converse(graph, "오늘 뭐 좀 했어", "t7")

    assert graph.get_state({"configurable": {"thread_id": "t7"}}).values.get("pending") in (None, [])
    assert res.saved_documents == []
    assert res.answer == "정리해서 알려줄게요"  # ToolMessage가 아니라 agent 발화로 마무리


def test_a_topic_the_learner_never_wrote_does_not_start_a_session(graph_env):
    """추출기가 지어낸 주제("파인튜닝")로 세션을 열지 않는다 — 학습자 말에 있는 것만 주제가 된다."""
    _, graph = graph_env(topics=["파인튜닝"], tool_plan={"오늘": ("write_daily", {})})

    res = converse(graph, "오늘 Transformers 공부했어", "t8")

    assert graph.get_state({"configurable": {"thread_id": "t8"}}).values.get("pending") in (None, [])
    assert "파인튜닝" not in res.answer


def test_a_new_round_extracts_topics_only_from_what_was_said_after_the_last_session(graph_env, monkeypatch):
    """저장을 거절해 비운 라운드의 말("해시맵")이 다음 라운드 주제 추출에 다시 들어가면 안 된다."""
    seen = []
    original = _Structured.invoke
    monkeypatch.setattr(_Structured, "invoke", lambda self, m: seen.append(str(m)) or original(self, m))
    fake, graph = graph_env(topics=["해시맵"], verdicts=["explained"],
                            tool_plan={"오늘": ("write_daily", {})})

    converse(graph, "오늘 해시맵 공부했어", "t9")
    converse(graph, "이 주제로 시작", "t9")
    converse(graph, "변경 없는 층 재사용", "t9")            # 통과 → "저장할까요?"
    refused = converse(graph, "아니", "t9")
    assert "저장 안 할게" in refused.answer

    seen.clear()
    converse(graph, "오늘은 쿠버네티스를 배웠어", "t9")
    assert seen and "쿠버네티스" in seen[-1]
    assert "해시맵" not in seen[-1]
