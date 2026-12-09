"""레이턴시 기준선 러너 테스트 — 지표 계산과 러너 배선.

실제 기준선 실행은 스크립트(`python -m app.eval.turn_baseline`)이고 API 키가 필요하다.
여기서는 가짜 LLM으로 같은 코드를 돌려 네트워크 없이 배선과 산수를 검사한다.
"""
import json
import time

import pytest

from app.core import catalog
from app.eval import turn_baseline as tb
from app.rag.graph import build_agent_graph
from app.rag.tools import make_tools

from tests.test_agent_graph import FakeLLM, _FakeQAGraph, _FakeWriterLLM


# ---------------- 백분위 · 요약 ----------------

def test_percentile_uses_nearest_rank():
    values = [10, 20, 30, 40]
    assert tb._pct(values, 0.50) == 20
    assert tb._pct(values, 0.95) == 40


def test_percentile_single_value():
    assert tb._pct([7], 0.50) == tb._pct([7], 0.95) == 7


def test_summarize_ignores_none_and_reports_n():
    assert tb.summarize([5, None, 15]) == {"n": 2, "p50": 5, "p95": 15, "min": 5, "max": 15}


def test_summarize_empty_is_none():
    assert tb.summarize([]) is None
    assert tb.summarize([None]) is None


# ---------------- 지표 산수 ----------------

def _call(latency_ms=100, fallback_from=None, error_kind=None, schema_ok=None, node="agent"):
    return {"node": node, "latency_ms": latency_ms, "fallback_from": fallback_from,
            "error_kind": error_kind, "schema_ok": schema_ok}


def test_compute_metrics_separates_nodes():
    nodes = [
        {"node": "agent", "latency_ms": 10, "turn_id": "a"},
        {"node": "agent", "latency_ms": 30, "turn_id": "b"},
        {"node": "study", "latency_ms": 500, "turn_id": "b"},
    ]
    m = tb.compute_metrics({"a": 15, "b": 540}, nodes, [_call()])

    assert m["node_ms"]["agent"] == {"n": 2, "p50": 10, "p95": 30, "min": 10, "max": 30}
    assert m["node_ms"]["study"]["p50"] == 500
    assert m["turn_ms"] == {"n": 2, "p50": 15, "p95": 540, "min": 15, "max": 540}


def test_compute_metrics_fallback_and_error_rates():
    calls = [
        _call(),
        _call(fallback_from="primary", error_kind="rate_limit"),
        _call(error_kind="timeout"),
        _call(error_kind="rate_limit"),
    ]
    llm = tb.compute_metrics({}, [], calls)["llm"]

    assert llm["calls"] == 4
    assert llm["fallback_rate"] == 0.25
    assert llm["error_kind_counts"] == {"rate_limit": 2, "timeout": 1}


def test_schema_ok_rate_ignores_non_structured_calls():
    # schema_ok이 NULL인 행(구조화 출력이 아닌 호출)은 분모에서 빠져야 한다 —
    # 포함하면 평범한 생성 호출이 많을수록 비율이 거짓으로 낮아진다.
    calls = [_call(schema_ok=1), _call(schema_ok=0), _call(schema_ok=None), _call(schema_ok=None)]
    assert tb.compute_metrics({}, [], calls)["llm"]["schema_ok_rate"] == 0.5


def test_schema_ok_rate_is_none_without_structured_calls():
    assert tb.compute_metrics({}, [], [_call()])["llm"]["schema_ok_rate"] is None


def test_compute_metrics_with_no_calls_does_not_divide_by_zero():
    llm = tb.compute_metrics({}, [], [])["llm"]
    assert llm["calls"] == 0 and llm["fallback_rate"] is None


# ---------------- 호출 예산 ----------------

def test_expected_calls_scales_with_repeats():
    assert tb.expected_calls(tb.SCENARIOS, 2) == 2 * tb.expected_calls(tb.SCENARIOS, 1)


def test_default_run_stays_well_under_free_tier():
    # 무료 등급은 하루 50건. 기본 설정(--repeats 2)이 그 아래여야 기본값으로 돌릴 수 있다.
    assert tb.expected_calls(tb.SCENARIOS, 2) <= 40


def test_dry_run_refuses_above_max_calls(capsys):
    assert tb.main(["--repeats", "99", "--dry-run"]) == 1
    assert "중단" in capsys.readouterr().err


def test_dry_run_prints_estimate_and_stops(capsys):
    assert tb.main(["--dry-run"]) == 0
    assert "예상 LLM 호출" in capsys.readouterr().out


# ---------------- 러너 (가짜 LLM) ----------------

@pytest.fixture
def fake_graph(isolated_writer, monkeypatch):
    from app.writer import writer

    monkeypatch.setattr(writer, "default_llm", lambda: _FakeWriterLLM())
    llm = FakeLLM(topics=["역전파", "합성곱 신경망"], umbrella="신경망",
                  tool_plan={"오늘": ("write_daily", {})})
    return build_agent_graph(llm=llm, tools=make_tools(llm=llm, qa_graph=_FakeQAGraph()),
                             search_sources=lambda t: [], judge_llm=llm)


def test_run_scenarios_fills_spans_and_calls(fake_graph):
    prefix, turn_ms, _ = tb.run_scenarios(fake_graph, tb.SCENARIOS[:1], 1)
    nodes, calls = tb.fetch_rows(prefix, turn_ms)

    assert len(turn_ms) == len(tb.SCENARIOS[0])
    assert all(ms >= 0 for ms in turn_ms.values())
    assert nodes, "node_spans가 비었다 — 러너가 계측 경로를 안 타고 있다"
    assert calls, "llm_calls가 비었다"
    # 러너가 만든 turn_id로만 골라왔는지
    assert {n["turn_id"] for n in nodes} <= set(turn_ms)


def test_each_scenario_stays_within_its_declared_budget(fake_graph):
    for scenario in tb.SCENARIOS:
        prefix, turn_ms, _ = tb.run_scenarios(fake_graph, (scenario,), 1)
        _, calls = tb.fetch_rows(prefix, turn_ms)
        assert len(calls) <= scenario.budget_calls, (
            f"{scenario.name}: 실제 {len(calls)}건 > 선언한 상한 {scenario.budget_calls}건 "
            "— 상한을 적게 잡으면 무료 등급 한도를 모르고 넘는다"
        )


def test_runs_are_isolated_by_thread_prefix(fake_graph):
    first, first_turns, _ = tb.run_scenarios(fake_graph, tb.SCENARIOS[:1], 1)
    second, second_turns, _ = tb.run_scenarios(fake_graph, tb.SCENARIOS[:1], 1)

    _, first_calls = tb.fetch_rows(first, first_turns)
    _, second_calls = tb.fetch_rows(second, second_turns)
    assert first != second
    assert len(first_calls) == len(second_calls)  # 두 번째가 첫 번째 행까지 긁어오지 않는다


def test_record_eval_run_writes_one_row(fake_graph):
    prefix, turn_ms, _ = tb.run_scenarios(fake_graph, tb.SCENARIOS[:1], 1)
    nodes, calls = tb.fetch_rows(prefix, turn_ms)
    metrics = tb.compute_metrics(turn_ms, nodes, calls)

    run_id = tb.record_eval_run("latency", metrics, model="fake-model", rule_version=1)

    with catalog._connect() as conn:
        row = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (run_id,)).fetchone()
    assert row["suite"] == "latency"
    assert row["profile"] == "cloud"
    assert row["quant"] is None
    assert row["rule_version"] == 1
    assert row["model"] == "fake-model"
    assert len(row["prompt_hash"]) == 16
    assert json.loads(row["metrics_json"])["turn_ms"]["n"] == len(turn_ms)


def test_prompt_fingerprint_changes_with_prompt(monkeypatch):
    before = tb.prompt_fingerprint()
    from app.rag import prompts

    monkeypatch.setattr(prompts, "RECALL_QUESTION_PROMPT", "바뀐 프롬프트")
    assert tb.prompt_fingerprint() != before


def test_format_latency_table_includes_turn_and_nodes(fake_graph):
    prefix, turn_ms, _ = tb.run_scenarios(fake_graph, tb.SCENARIOS[:1], 1)
    nodes, calls = tb.fetch_rows(prefix, turn_ms)

    table = tb.format_latency_table(tb.compute_metrics(turn_ms, nodes, calls))

    assert "턴 전체" in table and "p95" in table and "agent" in table


def test_failing_turn_does_not_abort_the_run(fake_graph, monkeypatch, capsys):
    import app.services.rag_service as svc

    monkeypatch.setattr(svc, "converse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("터짐")))
    prefix, turn_ms, failed = tb.run_scenarios(fake_graph, tb.SCENARIOS[:1], 1)

    assert failed == len(tb.SCENARIOS[0])  # 모든 턴을 시도했다
    assert turn_ms == {}  # 터진 턴의 시간은 지표에 들어가지 않는다
    assert "실패" in capsys.readouterr().err


def test_failed_turn_is_excluded_from_latency_but_counted(monkeypatch, capsys):
    """빨리 터진 턴이 '빠른 턴'으로 섞이면 p50이 끌려 내려간다.

    모든 모델이 429를 던지면 턴은 왕복 없이 즉시 돌아온다 — 그 0ms가 지연 지표에 들어가면
    기준선이 실제보다 빨라 보이고, metrics_json만 봐서는 실패가 있었는지도 알 수 없다.
    """
    import app.services.rag_service as svc

    slow_turn = tb.Turn("느린 턴")
    fast_failure = tb.Turn("즉시 429")
    scenario = tb.Scenario(name="one_fails", turns=(slow_turn, fast_failure), budget_calls=2)

    def _converse(graph, message, thread_id, selected=None, turn_id=None):
        if message == fast_failure.message:
            raise RuntimeError("429 Too Many Requests")  # 즉시 반환
        time.sleep(0.05)  # 성공한 턴은 측정 가능한 시간을 쓴다

    monkeypatch.setattr(svc, "converse", _converse)
    _, turn_ms, failed = tb.run_scenarios(object(), (scenario,), 1)
    metrics = tb.compute_metrics(turn_ms, [], [], failed_turns=failed)

    assert failed == 1
    assert len(turn_ms) == 1
    assert metrics["total_turns"] == 2
    assert metrics["failed_turns"] == 1
    assert metrics["turn_ms"]["n"] == 1  # 실패 턴이 분모에 없다
    assert metrics["turn_ms"]["p50"] >= 50  # 0ms 실패가 섞였다면 이 값이 내려갔을 것
    assert "지표에서 제외" in capsys.readouterr().err


def test_metrics_report_turn_counts_without_failures():
    metrics = tb.compute_metrics({"a": 10, "b": 20}, [], [])
    assert metrics["total_turns"] == 2 and metrics["failed_turns"] == 0


def test_table_shows_failed_turn_counts():
    metrics = tb.compute_metrics({"a": 10}, [], [], failed_turns=3)
    table = tb.format_latency_table(metrics)

    assert "턴 4개 중 성공 1개 · 실패 3개" in table
    assert "지연 지표에서 제외" in table


def test_table_omits_exclusion_note_when_nothing_failed():
    table = tb.format_latency_table(tb.compute_metrics({"a": 10}, [], []))

    assert "실패 0개" in table
    assert "제외" not in table
