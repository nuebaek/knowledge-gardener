"""판정보다 먼저 저장한다 — attempts 원장과 재판정(rejudge).

LLM은 전부 가짜라 결정적이다. 여기서 고정하는 계약은 넷이다.
  1. 설명이 들어오면 판정 전에 행이 생긴다 (verdict NULL).
  2. 판정이 끝나면 **같은 행**이 갱신된다 (UNIQUE(thread_id, turn_id)).
  3. judge가 전부 실패하면 답은 verdict NULL로 남고 재판정이 큐에 들어간다.
  4. 재판정은 두 번 돌려도 결과가 바뀌지 않는다.
"""
import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.core import attempts, catalog, jobs
from app.rag.nodes import JUDGE_UNAVAILABLE_MESSAGE, make_study_node
from app.schemas.rag import DimScore, RubricResult


def _rubric(depth=(2, 2, 0, 0), hedged=False, skipped=False):
    d, m, a, c = (0, 0, 0, 0) if skipped else depth
    return RubricResult(
        skipped=skipped, hedged=hedged,
        definition=DimScore(evidence="", score=d), mechanism=DimScore(evidence="", score=m),
        application=DimScore(evidence="", score=a), connection=DimScore(evidence="", score=c),
    )


class _Judge:
    """with_structured_output(RubricResult) 러너. fail=True면 폴백까지 실패한 상황."""

    def __init__(self, rubric=None, fail=False):
        self.rubric = rubric if rubric is not None else _rubric()
        self.fail = fail
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.fail:
            raise RuntimeError("판정 모델 응답 없음")
        return self.rubric


class _LLM:
    def __init__(self, judge):
        self._judge = judge

    def with_structured_output(self, schema):
        return self._judge

    def bind_tools(self, tools):
        return self


@pytest.fixture
def ledger(catalog_db, monkeypatch):
    """폴백 LLM을 끈다 — 안 끄면 가짜 judge가 실패할 때 EXAONE을 실제로 부르려 한다."""
    monkeypatch.setattr("app.rag.chain.build_exaone_fallback_llm", lambda: None)
    monkeypatch.setattr(jobs, "HANDLERS", dict(jobs.HANDLERS))
    return catalog_db


def _state(topic="LoRA", answer="어댑터를 끼워서 일부만 학습해", pending=None):
    return {
        "messages": [AIMessage(f"{topic}, 그게 뭐고 어떻게 그렇게 되는지 설명해볼래?"),
                     HumanMessage(answer)],
        "pending": pending if pending is not None else [topic],
        "answered": [], "seedlings": [],
        "required_dims": ["definition", "mechanism"],
    }


def _node(judge):
    llm = _LLM(judge)
    study_node, _, _, _ = make_study_node(llm, llm, search_sources=lambda topic: [])
    return study_node


def _rows(columns="topic_label, verdict, passed, wording"):
    with catalog._connect() as conn:
        return [tuple(r) for r in conn.execute(f"SELECT {columns} FROM attempts ORDER BY id")]


def test_판정_성공한_턴은_한_행에_관찰과_판정이_함께_남는다(ledger):
    _node(_Judge(_rubric()))(_state())

    rows = _rows()
    assert rows == [("LoRA", "explained", 1, "어댑터를 끼워서 일부만 학습해")]

    row = attempts.get(1)
    assert row["question_text"].startswith("LoRA,")          # 받은 질문 전문
    assert row["required_dims"] == "definition,mechanism"     # 그 질문이 요구한 차원
    assert row["rule_version"] == 2
    assert attempts.rubric_json(row)["definition"]["score"] == 2  # 관찰 원본
    assert row["hinted"] == 0


def test_judge가_전부_실패해도_답은_남고_재판정이_큐에_들어간다(ledger):
    judge = _Judge(fail=True)
    out = _node(judge)(_state(pending=["LoRA", "dropout"]))

    # 답은 저장됐고 판정만 비어 있다
    assert _rows() == [("LoRA", None, None, "어댑터를 끼워서 일부만 학습해")]
    # 세션은 멈추지 않는다 — 답은 저장했다고 말하고 다음 주제로 넘어간다
    assert out["pending"] == ["dropout"]
    assert out["messages"][0].content.startswith(JUDGE_UNAVAILABLE_MESSAGE)
    assert "dropout" in out["messages"][0].content
    # 통과도 🌱도 아니다 — 판정을 모르는 상태를 상태에 지어내지 않는다
    assert "answered" not in out and "seedlings" not in out

    with catalog._connect() as conn:
        job = conn.execute("SELECT kind, dedup_key, priority, status FROM jobs").fetchone()
    assert tuple(job) == ("rejudge", "rejudge:1", jobs.PRIORITY_INTERACTIVE, "queued")


def test_마지막_주제에서_judge가_실패하면_마무리_확인으로_간다(ledger):
    out = _node(_Judge(fail=True))(_state())

    assert out["pending"] == []
    assert out["awaiting_finalize"] is True
    assert JUDGE_UNAVAILABLE_MESSAGE in out["messages"][0].content


def test_같은_턴_재요청은_새_행을_만들지_않고_같은_행을_갱신한다(ledger, monkeypatch):
    """클라이언트 재시도 · 체크포인트 쓰기 전 크래시 뒤 같은 turn_id로 다시 들어온 경우."""
    monkeypatch.setattr("app.core.telemetry.current",
                        lambda: {"thread_id": "t1", "turn_id": "turn-1"})

    _node(_Judge(fail=True))(_state())
    assert _rows("verdict") == [(None,)]

    _node(_Judge(_rubric()))(_state(answer="어댑터만 학습하고 원래 가중치는 그대로 둬"))

    # 행은 하나, 내용은 두 번째 답과 그 판정
    assert _rows() == [("LoRA", "explained", 1, "어댑터만 학습하고 원래 가중치는 그대로 둬")]


def test_힌트를_본_뒤의_답은_hinted로_기록된다(ledger):
    """hinted = 힌트나 자료 발췌를 본 뒤의 답(2칸 이상). 열린 되묻기(1칸)는 힌트가 아니다."""
    state = {**_state(), "current_explanation": "앞 라운드 설명", "ladder_step": 2}
    _node(_Judge(_rubric()))(state)

    row = attempts.get(1)
    assert row["hinted"] == 1
    assert row["wording"] == "앞 라운드 설명\n어댑터를 끼워서 일부만 학습해"  # 누적 원문


# ---------------- 재판정 작업 ----------------

def test_재판정이_저장된_답을_판정해서_같은_행에_쓴다(ledger, monkeypatch):
    _node(_Judge(fail=True))(_state())
    assert _rows("verdict") == [(None,)]

    judge = _Judge(_rubric())
    monkeypatch.setattr("app.rag.chain.build_llm", lambda reasoning=True: _LLM(judge))

    assert asyncio.run(jobs.run_once()) is True

    assert _rows() == [("LoRA", "explained", 1, "어댑터를 끼워서 일부만 학습해")]
    assert judge.calls == 1
    with catalog._connect() as conn:
        assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "succeeded"


def test_재판정은_두_번_돌려도_결과가_바뀌지_않는다(ledger, monkeypatch):
    """큐는 크래시 뒤 processing이던 작업을 다시 집는다 — 그때 판정이 덮어써지면 안 된다."""
    _node(_Judge(fail=True))(_state())

    first = _Judge(_rubric())
    monkeypatch.setattr("app.rag.chain.build_llm", lambda reasoning=True: _LLM(first))
    asyncio.run(jobs.run_once())
    after_first = _rows()

    # 같은 작업을 다시 돌린다 — 이번에는 다른 판정을 낼 judge를 쥐여준다
    second = _Judge(_rubric(skipped=True))
    monkeypatch.setattr("app.rag.chain.build_llm", lambda reasoning=True: _LLM(second))
    asyncio.run(jobs._rejudge({"id": 1, "payload": {"attempt_id": 1}}))

    assert _rows() == after_first   # 그대로다
    assert second.calls == 0        # judge를 다시 부르지도 않는다


def test_없는_attempt를_가리키는_재판정은_조용히_끝난다(ledger):
    """작업만 남고 행이 없는 경우 — 재시도해도 같으니 터뜨려서 큐를 막지 않는다."""
    jobs.enqueue(1, "rejudge", {"attempt_id": 999}, dedup_key="rejudge:999")
    assert asyncio.run(jobs.run_once()) is True
    with catalog._connect() as conn:
        assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "succeeded"


# ---------------- 그래프 경로: thread_id · turn_id가 실제로 실린다 ----------------

def test_그래프를_타면_실제_thread_id와_turn_id가_기록된다(ledger, isolated_writer, monkeypatch):
    """계측 config로 내려온 턴 식별자가 원장에 그대로 들어가야, 체크포인트와 원장이
    같은 턴을 가리킨다 — 재시작 복구가 그 짝에 달려 있다."""
    from langchain_core.messages import AIMessage

    from app.rag.graph import build_agent_graph
    from app.rag.tools import make_tools
    from app.services.rag_service import converse
    from app.writer import writer
    from tests.test_agent_graph import FakeLLM, _FakeQAGraph

    monkeypatch.setattr(writer, "default_llm",
                        lambda: type("E", (), {"invoke": lambda s, m: AIMessage("x")})())
    fake = FakeLLM(topics=["레이어 캐시", "bind-mount"], verdicts=["explained"],
                   tool_plan={"오늘": ("write_daily", {})})
    graph = build_agent_graph(llm=fake, tools=make_tools(llm=fake, qa_graph=_FakeQAGraph()),
                             judge_llm=fake, search_sources=lambda topic: [])

    converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "thread-abc")
    converse(graph, "이 주제로 시작", "thread-abc")
    converse(graph, "변경 없는 층을 재사용해서 빌드가 빨라져", "thread-abc")

    row = attempts.get(1)
    assert row["thread_id"] == "thread-abc"
    assert row["turn_id"] and row["turn_id"] != "unthreaded"
    assert row["topic_label"] == "레이어 캐시"
    assert row["verdict"] == "explained"
