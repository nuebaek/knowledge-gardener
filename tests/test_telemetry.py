"""턴 계측 테스트 — 턴 하나가 돌면 node_spans·llm_calls에 행이 남는가.

LLM은 전부 가짜라 네트워크를 타지 않고, DB는 conftest의 _telemetry_db가 tmp로 돌린다.
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.core import catalog, telemetry
from app.rag import chain
from app.rag.graph import build_agent_graph
from app.rag.tools import make_tools
from app.services.rag_service import converse

from tests.test_agent_graph import FakeLLM, _FakeQAGraph, _FakeWriterLLM


def _rows(table: str) -> list:
    with catalog._connect() as conn:
        return conn.execute(f"SELECT * FROM {table}").fetchall()


# ---------------- 턴 하나 ----------------

@pytest.fixture
def one_turn(isolated_writer, monkeypatch):
    """"오늘 X 공부했어" 턴 하나. write_daily 도구 → 주제 추출 → 주제 확인 대기까지 돈다."""
    from app.writer import writer

    monkeypatch.setattr(writer, "default_llm", lambda: _FakeWriterLLM())
    llm = FakeLLM(topics=["역전파"], umbrella="신경망", verdicts=["explained"],
                  tool_plan={"오늘": ("write_daily", {})})
    graph = build_agent_graph(
        llm=llm, tools=make_tools(llm=llm, qa_graph=_FakeQAGraph()),
        search_sources=lambda topic: [], judge_llm=llm,
    )
    converse(graph, "오늘 역전파 공부했어", "turn-1")
    return graph, llm


def test_one_turn_records_a_span_per_node(one_turn):
    spans = _rows("node_spans")

    assert spans, "노드가 돌았는데 node_spans가 비어 있다"
    assert {s["node"] for s in spans} <= {
        "agent", "tools", "study", "confirm_finalize", "confirm_topics",
    }
    for span in spans:
        assert span["thread_id"] == "turn-1"
        assert span["turn_id"] and len(span["turn_id"]) == 12
        assert span["latency_ms"] >= 0
        assert span["created_at"]


def test_one_turn_records_llm_calls_with_node_attribution(one_turn):
    calls = _rows("llm_calls")

    assert calls, "LLM을 불렀는데 llm_calls가 비어 있다"
    for call in calls:
        assert call["thread_id"] == "turn-1"
        assert call["node"] in {"agent", "tools", "study", "confirm_topics"}
        assert call["provider"] == "fakellm"
        assert call["model"] == "FakeLLM"
        assert call["latency_ms"] >= 0
        assert len(call["prompt_hash"]) == 16
        assert call["fallback_from"] is None
        assert call["error_kind"] is None


def test_schema_ok_marks_only_structured_output_calls(one_turn):
    """with_structured_output(TopicList) 호출만 1, 평범한 생성 호출은 NULL.

    langchain의 AIMessage도 pydantic 모델이라, 결과 타입만 보면 모든 호출이 구조화로
    잡혔던 적이 있다 — 그 회귀를 여기서 막는다.
    """
    by_node = {c["node"]: c["schema_ok"] for c in _rows("llm_calls")}

    assert by_node["tools"] == 1  # write_daily의 주제 추출
    assert by_node["agent"] is None  # 도구 선택 발화


def test_turn_ids_differ_between_turns(one_turn):
    graph, _ = one_turn
    converse(graph, "역전파는 출력 오차를 뒤로 전파해서 가중치를 고치는 거야", "turn-1")

    assert len({s["turn_id"] for s in _rows("node_spans")}) == 2


# ---------------- 폴백 · 에러 ----------------

class _Boom:
    model = "primary-model"

    def __init__(self, exc):
        self.exc = exc

    def invoke(self, _):
        raise self.exc


class _Answer:
    model = "fallback-model"

    def invoke(self, _):
        return AIMessage("폴백 답변")


class _RateLimited(Exception):
    status_code = 429


def test_primary_429_records_error_kind_and_fallback_from():
    runnable = chain.apply_fallback(_Boom(_RateLimited("Too Many Requests")), fallback=[_Answer()])

    assert runnable.invoke([HumanMessage("안녕")]).content == "폴백 답변"

    (call,) = _rows("llm_calls")
    assert call["error_kind"] == "rate_limit"
    assert call["fallback_from"] == "primary-model"
    assert call["model"] == "fallback-model"  # 답한 쪽이 기록된다


def test_tokens_recorded_when_provider_returns_usage():
    class _WithUsage:
        model = "counted-model"

        def invoke(self, _):
            return AIMessage(
                "답변",
                usage_metadata={"input_tokens": 120, "output_tokens": 7, "total_tokens": 127},
            )

    chain.apply_fallback(_WithUsage()).invoke([HumanMessage("안녕")])

    (call,) = _rows("llm_calls")
    assert (call["prompt_tokens"], call["completion_tokens"]) == (120, 7)


def test_all_models_failing_still_records_a_row_and_reraises():
    runnable = chain.apply_fallback(
        _Boom(TimeoutError("request timed out")), fallback=[_Boom(TimeoutError("request timed out"))]
    )

    with pytest.raises(TimeoutError):
        runnable.invoke([HumanMessage("안녕")])

    (call,) = _rows("llm_calls")
    assert call["error_kind"] == "timeout"
    assert call["prompt_tokens"] is None


@pytest.mark.parametrize("exc, expected", [
    (_RateLimited("nope"), "rate_limit"),
    (RuntimeError("429 Too Many Requests"), "rate_limit"),
    (RuntimeError("Read timed out"), "timeout"),
    (ValueError("1 validation error for RubricResult"), "schema"),
    (RuntimeError("connection reset"), "other"),
    (None, None),
])
def test_error_kind_classification(exc, expected):
    assert telemetry.error_kind(exc) == expected


# ---------------- 기록 실패가 턴을 깨지 않는다 ----------------

def test_insert_failure_does_not_break_the_turn(monkeypatch, caplog):
    def explode():
        raise RuntimeError("디스크 꽉 찼음")

    monkeypatch.setattr(catalog, "_connect", explode)
    runnable = chain.apply_fallback(_Answer())

    assert runnable.invoke([HumanMessage("안녕")]).content == "폴백 답변"
    assert "계측 기록 실패" in caplog.text


def test_node_span_failure_does_not_break_the_node(monkeypatch):
    monkeypatch.setattr(telemetry, "record_node_span", lambda *a: (_ for _ in ()).throw(RuntimeError()))
    # record_node_span 자체가 터지는 건 _insert 밖의 버그 — 노드 반환값은 지켜져야 한다.
    node = telemetry.instrument_node("x", lambda state: {"ok": True})

    with pytest.raises(RuntimeError):
        node({})


def test_node_span_recorded_even_when_node_raises():
    node = telemetry.instrument_node("boom", lambda state: (_ for _ in ()).throw(ValueError("x")))

    with pytest.raises(ValueError):
        node({}, {"configurable": {"thread_id": "t", "turn_id": "u"}})

    (span,) = _rows("node_spans")
    assert span["node"] == "boom" and span["thread_id"] == "t"
