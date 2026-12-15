"""재시작해도 대화가 이어진다 — InMemorySaver → SqliteSaver.

재시작을 흉내내는 방법: 같은 체크포인트 파일을 두고 그래프를 **처음부터 다시 빌드**한다.
프로세스가 죽고 다시 떴을 때 남는 것은 그 파일뿐이므로, 새로 빌드한 그래프가 같은
thread_id를 이어받으면 재시작 후 세션 재개가 성립한다.
"""
import sqlite3

import pytest

from app.core.paths import CHECKPOINTS_DB, DATA_DIR
from app.domain.rubric import recall_question
from app.rag.graph import build_agent_graph, build_checkpointer
from app.rag.tools import make_tools
from app.services.rag_service import converse, get_thread_history
from tests.test_agent_graph import FakeLLM, _FakeQAGraph


@pytest.fixture
def restartable(isolated_writer, tmp_path, monkeypatch):
    """체크포인트 파일 하나를 공유하는 '서버 기동' 함수."""
    from app.writer import writer
    from langchain_core.messages import AIMessage

    class _Echo:
        def invoke(self, messages):
            return AIMessage("\n".join(str(m.content) for m in messages))

    monkeypatch.setattr(writer, "default_llm", lambda: _Echo())
    db = tmp_path / "checkpoints.sqlite"

    def boot(**kwargs):
        fake = FakeLLM(**kwargs)
        tools = make_tools(llm=fake, qa_graph=_FakeQAGraph())
        graph = build_agent_graph(llm=fake, tools=tools, judge_llm=fake,
                                  search_sources=lambda topic: [],
                                  checkpointer=build_checkpointer(db))
        return fake, graph

    return db, boot


def test_재시작_후_같은_스레드를_이어간다(restartable):
    db, boot = restartable
    session = dict(topics=["레이어 캐시", "bind-mount"], umbrella="Docker 배포",
                   verdicts=["explained", "explained"],
                   tool_plan={"오늘": ("write_daily", {})})

    _, graph = boot(**session)
    converse(graph, "오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크", "t-restart")
    first = converse(graph, "이 주제로 시작", "t-restart")
    assert first.answer == recall_question("레이어 캐시")[0]

    # --- 여기서 서버가 죽는다. 남는 건 체크포인트 파일뿐 ---
    _, rebooted = boot(**session)

    # 재시작 전 대화가 그대로 읽힌다
    history = get_thread_history(rebooted, "t-restart")
    assert [m.content for m in history.messages][:1] == ["오늘 도커 공부했어. 레이어 캐시, bind-mount, 네트워크"]
    assert history.messages[-1].content == first.answer

    # 그리고 끊긴 자리에서 이어진다 — 첫 주제 답을 받고 두 번째 주제로 넘어간다
    resumed = converse(rebooted, "변경 없는 층을 재사용해서 빌드가 빨라져", "t-restart")
    assert "bind-mount" in resumed.answer

    state = rebooted.get_state({"configurable": {"thread_id": "t-restart"}}).values
    assert [a["topic"] for a in state["answered"]] == ["레이어 캐시"]
    assert state["pending"] == ["bind-mount"]
    assert state["umbrella"] == "Docker 배포"   # 재시작 전에 넣은 값이 살아 있다


def test_체크포인트는_WAL이고_도메인_DB와_다른_파일이다(restartable):
    """같은 파일에 넣으면 턴마다 쌓이는 state 스냅샷이 학습 기록 쿼리까지 끌고 내려간다."""
    db, boot = restartable
    boot(topics=[])

    assert CHECKPOINTS_DB != DATA_DIR / "library.db"
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()
