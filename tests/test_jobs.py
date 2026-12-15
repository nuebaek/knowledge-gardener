"""작업 큐 테스트 — dedup · 우선순위 순서 · 크래시 복구 · 실패 기록."""
import asyncio

import pytest

from app.core import catalog, jobs


@pytest.fixture
def queue(catalog_db, monkeypatch):
    """핸들러 표를 테스트마다 격리 — 테스트가 등록한 kind가 다른 테스트로 새지 않게."""
    monkeypatch.setattr(jobs, "HANDLERS", dict(jobs.HANDLERS))
    return catalog_db


def _rows(columns: str = "kind, status"):
    with catalog._connect() as conn:
        return [tuple(r) for r in conn.execute(f"SELECT {columns} FROM jobs ORDER BY id")]


def test_같은_dedup_key는_한_번만_등록된다(queue):
    first = jobs.enqueue(1, "rejudge", {"attempt": 7}, dedup_key="rejudge:7")
    assert first is not None
    assert jobs.enqueue(1, "rejudge", {"attempt": 7}, dedup_key="rejudge:7") is None
    assert len(_rows()) == 1


def test_processing_중에도_중복_등록이_막힌다(queue):
    jobs.enqueue(1, "rejudge", dedup_key="rejudge:7")
    jobs._claim()
    assert _rows() == [("rejudge", "processing")]
    assert jobs.enqueue(1, "rejudge", dedup_key="rejudge:7") is None


def test_끝난_작업의_dedup_key는_다시_쓸_수_있다(queue):
    """dedup_key가 UNIQUE라 끝난 행이 같은 키를 영구히 막으면 안 된다."""
    job_id = jobs.enqueue(1, "rejudge", dedup_key="rejudge:7")
    assert asyncio.run(jobs.run_once()) is True
    assert _rows() == [("rejudge", "succeeded")]

    assert jobs.enqueue(1, "rejudge", dedup_key="rejudge:7") == job_id
    assert _rows() == [("rejudge", "queued")]


def test_dedup_key가_없으면_중복_등록된다(queue):
    jobs.enqueue(1, "rejudge")
    jobs.enqueue(1, "rejudge")
    assert len(_rows()) == 2


def test_우선순위_높은_것_먼저_같은_우선순위면_오래된_것_먼저(queue):
    order = []
    jobs.HANDLERS["probe"] = lambda job: _record(order, job)

    low_first = jobs.enqueue(1, "probe", {"tag": "low-1"}, priority=jobs.PRIORITY_BACKGROUND)
    low_second = jobs.enqueue(1, "probe", {"tag": "low-2"}, priority=jobs.PRIORITY_BACKGROUND)
    high = jobs.enqueue(1, "probe", {"tag": "high"}, priority=jobs.PRIORITY_INTERACTIVE)

    while asyncio.run(jobs.run_once()):
        pass

    assert order == [high, low_first, low_second]


async def _record(order: list, job: dict) -> None:
    order.append(job["id"])


def test_크래시로_processing에_멈춘_작업은_기동_때_queued로_돌아온다(queue):
    jobs.enqueue(1, "rejudge", dedup_key="a")
    jobs.enqueue(1, "rejudge", dedup_key="b")
    assert jobs._claim() is not None  # 여기서 프로세스가 죽었다고 치자
    assert _rows() == [("rejudge", "processing"), ("rejudge", "queued")]

    assert jobs.recover_stale() == 1
    assert _rows() == [("rejudge", "queued"), ("rejudge", "queued")]


def test_끝난_작업은_복구가_건드리지_않는다(queue):
    jobs.enqueue(1, "rejudge", dedup_key="a")
    asyncio.run(jobs.run_once())
    assert jobs.recover_stale() == 0
    assert _rows() == [("rejudge", "succeeded")]


def test_실패는_last_error를_남기고_정해진_횟수만_재시도한다(queue):
    async def boom(job: dict) -> None:
        raise RuntimeError("판정 모델 응답 없음")

    jobs.HANDLERS["boom"] = boom
    jobs.enqueue(1, "boom")

    for attempt in range(1, jobs.MAX_ATTEMPTS):
        assert asyncio.run(jobs.run_once()) is True
        # 아직 여력이 있으면 queued로 돌아가 다음 폴링에 다시 집힌다
        assert _rows("status, attempts") == [("queued", attempt)]

    assert asyncio.run(jobs.run_once()) is True
    assert _rows("status, attempts") == [("failed", jobs.MAX_ATTEMPTS)]
    assert _rows("last_error") == [("RuntimeError: 판정 모델 응답 없음",)]

    # 멈춘 작업을 다시 집지 않는다
    assert asyncio.run(jobs.run_once()) is False


def test_등록된_kind는_rejudge와_reindex뿐(queue):
    assert set(jobs.HANDLERS) == {"rejudge", "reindex"}


def test_핸들러_없는_kind는_바로_failed(queue):
    jobs.enqueue(1, "wiki_compile")
    assert asyncio.run(jobs.run_once()) is True
    status, error = _rows("status, last_error")[0]
    assert status == "failed"
    assert "wiki_compile" in error


def test_빈_큐면_아무것도_안_한다(queue):
    assert asyncio.run(jobs.run_once()) is False
