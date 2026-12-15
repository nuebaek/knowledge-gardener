"""백그라운드 작업 큐 — jobs 테이블 + 같은 프로세스의 asyncio 워커 1개.

설계 전제: uvicorn 워커 1개, SQLite 쓰기는 한 곳에서. Celery·Redis는 쓰지 않는다.
우선순위는 숫자가 클수록 먼저다. 대화 턴에서 파생된 작업(재판정 등)이 위키 컴파일 ·
재색인 같은 유지보수 작업보다 앞선다.
"""
import asyncio
import json
import logging
import sqlite3
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

from app.core import attempts, catalog

logger = logging.getLogger(__name__)

# 대화 턴에서 파생된 작업 / 유지보수 작업
PRIORITY_INTERACTIVE = 10
PRIORITY_BACKGROUND = 0

MAX_ATTEMPTS = 3
POLL_INTERVAL = 1.0

Handler = Callable[[dict], Awaitable[None]]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _rejudge(job: dict) -> None:
    """judge가 전부 실패해 verdict NULL로 남은 답을 다시 판정한다.

    **두 번 돌아도 안전하다.** 큐는 크래시 뒤 processing이던 작업을 다시 집으므로, 이미
    판정이 채워진 행은 건드리지 않고 끝낸다(먼저 끝난 판정이 정답이다). 실패한 중간
    상태는 없다 — 판정 결과 쓰기는 UPDATE 한 번이다.

    질문을 다시 보낼 수 없는 지난 턴이라 꼬리질문은 만들지 않는다(followups를 상한으로
    넣어 종결 판정만 받는다). 자료 대조·복습 반영은 이 작업의 일이 아니다.
    """
    attempt_id = (job["payload"] or {}).get("attempt_id")
    row = attempts.get(attempt_id) if attempt_id is not None else None
    if row is None:
        logger.warning("rejudge 대상 attempt가 없다: %s", attempt_id)
        return
    if row["verdict"] is not None:
        logger.info("attempt %s는 이미 판정됨 — rejudge 건너뜀", attempt_id)
        return

    # 순환 import 방지 (chain → telemetry → catalog) + 임베딩·토치를 큐 기동 때 안 올리려고
    from app.domain import rubric
    from app.rag.chain import build_llm, decide, observe_turn

    topic = row["topic_label"] or ""
    wording = row["wording"] or ""
    required = attempts.parse_dims(row["required_dims"])
    # judge 호출은 동기·수 초 단위다 — 이벤트 루프를 막지 않게 스레드로 보낸다.
    observation = await asyncio.to_thread(
        observe_turn, build_llm(reasoning=False), topic, wording, "", wording, required,
    )
    result = decide(observation, rubric.MAX_FOLLOWUPS, topic, None, wording,  # 마지막 칸 = 되묻지 않음
                    rule_version=row["rule_version"])
    attempts.finish(attempt_id, observation=observation, result=result)
    logger.info("attempt %s 재판정 완료 — verdict=%s passed=%s",
                attempt_id, result.outcome, result.passed)


# 재색인 요청 횟수. 재색인이 도는 중에 자료가 또 바뀌면 enqueue는 dedup으로 무시되므로,
# 핸들러가 끝나기 전에 이 값이 달라졌는지 보고 한 번 더 돈다.
_reindex_requests = 0


def request_reindex(user_id: int) -> None:
    """자료를 넣거나 지운 뒤 부른다. 연달아 불러도 큐에는 하나만 쌓인다."""
    global _reindex_requests
    _reindex_requests += 1
    enqueue(user_id, "reindex", dedup_key=f"reindex:{user_id}", priority=5)


async def _reindex(job: dict) -> None:
    """활성 색인을 지금 자료에 맞춘다. 두 번 돌아도 안전하다(매번 새 리비전을 처음부터 만든다)."""
    from app.core import index
    from app.rag.chain import build_embeddings  # 임베딩 모델을 큐 기동 때 안 올리려고 지연 import

    user_id = job["user_id"]
    while True:
        seen = _reindex_requests
        await asyncio.to_thread(index.build_revision, user_id, build_embeddings())
        if seen == _reindex_requests:
            break
    if catalog.pending_reindex(user_id):
        # 리비전 검증에 걸려 이전 색인이 그대로 활성이다 — 실패로 남겨 재시도하게 한다
        raise RuntimeError("재색인 검증 실패: 색인에 반영되지 않은 자료가 있다")


HANDLERS: dict[str, Handler] = {"rejudge": _rejudge, "reindex": _reindex}


def enqueue(
    user_id: int,
    kind: str,
    payload: dict | None = None,
    *,
    dedup_key: str | None = None,
    priority: int = PRIORITY_BACKGROUND,
) -> int | None:
    """작업을 등록한다. 같은 dedup_key가 queued · processing이면 아무것도 하지 않고 None.

    dedup_key는 스키마에서 UNIQUE라 끝난 작업(succeeded · failed)의 행이 그대로 남아
    같은 키를 영구히 막는다. 그래서 끝난 행은 재사용한다 — 같은 문서가 다시 바뀌면
    새 작업으로 돌아야 하기 때문. 직전 실행의 last_error · attempts는 이때 지워진다.
    """
    payload_json = json.dumps(payload, ensure_ascii=False) if payload is not None else None
    now = _now()

    with catalog._connect() as conn:
        if dedup_key is not None:
            row = conn.execute(
                "SELECT id, status FROM jobs WHERE dedup_key = ?", (dedup_key,)
            ).fetchone()
            if row is not None:
                if row["status"] in ("queued", "processing"):
                    return None
                conn.execute(
                    "UPDATE jobs SET status = 'queued', attempts = 0, last_error = NULL,"
                    " payload_json = ?, priority = ?, updated_at = ? WHERE id = ?",
                    (payload_json, priority, now, row["id"]),
                )
                return row["id"]

        cur = conn.execute(
            "INSERT INTO jobs (user_id, kind, payload_json, dedup_key, priority, created_at,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, kind, payload_json, dedup_key, priority, now, now),
        )
        return cur.lastrowid


def recover_stale() -> int:
    """프로세스가 죽어 processing에 멈춰 있던 작업을 queued로 되돌린다. 기동 때 한 번."""
    with catalog._connect() as conn:
        recovered = conn.execute(
            "UPDATE jobs SET status = 'queued', updated_at = ? WHERE status = 'processing'",
            (_now(),),
        ).rowcount
    if recovered:
        logger.warning("처리 중이던 작업 %d개를 queued로 되돌렸다", recovered)
    return recovered


def _claim() -> dict | None:
    """우선순위 높은 것 중 가장 오래된 queued 작업 하나를 processing으로 가져온다.

    한 UPDATE 안에서 고르고 바꾸므로 같은 작업을 두 번 집지 않는다.
    """
    with catalog._connect() as conn:
        row = conn.execute(
            "UPDATE jobs SET status = 'processing', attempts = attempts + 1, updated_at = ?"
            " WHERE id = (SELECT id FROM jobs WHERE status = 'queued'"
            "             ORDER BY priority DESC, id LIMIT 1)"
            " RETURNING id, user_id, kind, payload_json, attempts",
            (_now(),),
        ).fetchone()
    if row is None:
        return None
    job = dict(row)
    job["payload"] = json.loads(job.pop("payload_json")) if job["payload_json"] else None
    return job


def _finish(job_id: int, error: str | None, attempts: int) -> None:
    """성공이면 succeeded. 실패면 재시도 여력이 있으면 queued로 돌리고, 없으면 failed."""
    if error is None:
        status = "succeeded"
    else:
        status = "failed" if attempts >= MAX_ATTEMPTS else "queued"
    with catalog._connect() as conn:
        conn.execute(
            "UPDATE jobs SET status = ?, last_error = ?, updated_at = ? WHERE id = ?",
            (status, error, _now(), job_id),
        )


async def run_once() -> bool:
    """작업 하나를 처리한다. 큐가 비어 있으면 False."""
    job = _claim()
    if job is None:
        return False

    handler = HANDLERS.get(job["kind"])
    if handler is None:
        # 핸들러 없는 kind는 재시도해도 같으니 바로 attempts를 소진시킨다
        _finish(job["id"], f"등록되지 않은 kind: {job['kind']}", MAX_ATTEMPTS)
        return True

    try:
        await handler(job)
    except Exception as exc:  # 작업 하나가 터져도 워커는 계속 돈다
        logger.exception("작업 %s(%s) 실패", job["id"], job["kind"])
        _finish(job["id"], f"{type(exc).__name__}: {exc}", job["attempts"])
    else:
        _finish(job["id"], None, job["attempts"])
    return True


async def worker_loop(poll_interval: float = POLL_INTERVAL) -> None:
    """작업이 있으면 연달아 처리하고, 비면 poll_interval만큼 쉰다."""
    while True:
        try:
            worked = await run_once()
        except sqlite3.Error:
            logger.exception("작업 큐 접근 실패 — 다음 폴링에서 다시 시도한다")
            worked = False
        if not worked:
            await asyncio.sleep(poll_interval)
