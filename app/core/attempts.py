"""인출 시도 원장(`attempts`) — 설명은 판정보다 **먼저** 저장한다.

두 가지를 지킨다.

1. **답 유실 금지.** 설명이 들어오면 판정 전에 한 행을 남긴다(`verdict` NULL). judge가
   전부 실패해도, 프로세스가 그 사이에 죽어도 사용자가 쓴 말은 남는다. 판정은 뒤에
   같은 행을 갱신하거나, 실패했으면 `rejudge` 작업이 나중에 채운다.
2. **중복 저장은 스키마가 막는다.** `UNIQUE(thread_id, turn_id)` 덕분에 같은 턴의
   재요청은 새 행이 아니라 같은 행을 갱신한다. 앱 코드에 "이미 저장했나?" 분기가 없다.

학습 기록은 여기에만 있다. `documents`(검색 대상)에는 절대 넣지 않는다 — 사용자의 틀린
설명이 다음 질문의 근거로 인용되는 것을 필터가 아니라 **저장 위치**로 막는다.
"""
import json
import sqlite3
from datetime import datetime, timezone

from app.core import catalog


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def join_dims(dims) -> str:
    return ",".join(dims or ())


def parse_dims(value: str | None) -> list[str]:
    return [d for d in (value or "").split(",") if d]


def start(
    user_id: int,
    *,
    thread_id: str,
    turn_id: str,
    topic: str,
    question_text: str,
    required_dims,
    rule_version: int,
    wording: str,
    hinted: bool = False,
    ladder_step: int = 0,
    meta_reply: str | None = None,
) -> int:
    """판정 전에 답을 남기고 행 id를 돌려준다.

    같은 턴이 다시 들어오면 답을 새로 받은 것이므로 앞선 판정 결과는 지운다 — 그 판정은
    지금 이 답에 대한 것이 아니다. `created_at`은 처음 저장한 시각을 유지한다.
    """
    with catalog._connect() as conn:
        return conn.execute(
            "INSERT INTO attempts (user_id, thread_id, turn_id, topic_label, question_text,"
            " required_dims, hinted, wording, rule_version, ladder_step, meta_reply, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(thread_id, turn_id) DO UPDATE SET"
            "   topic_label = excluded.topic_label,"
            "   question_text = excluded.question_text,"
            "   required_dims = excluded.required_dims,"
            "   hinted = excluded.hinted,"
            "   wording = excluded.wording,"
            "   rule_version = excluded.rule_version,"
            "   ladder_step = excluded.ladder_step,"
            "   meta_reply = excluded.meta_reply,"
            "   rubric_json = NULL, verdict = NULL, passed = NULL, weak_dims = NULL,"
            "   next_question = NULL, question_source = NULL, excerpt_path = NULL"
            " RETURNING id",
            (user_id, thread_id, turn_id, topic, question_text, join_dims(required_dims),
             int(hinted), wording, rule_version, ladder_step, meta_reply, _now()),
        ).fetchone()[0]


def finish(attempt_id: int, *, observation, result, model: str | None = None,
           prompt_hash: str | None = None, next_question: str | None = None,
           question_source: str | None = None, excerpt_path: str | None = None,
           reject_reason: str | None = None) -> None:
    """판정 결과를 같은 행에 채운다. `rubric_json`은 LLM 관찰 원본(+요구 차원)이라
    규칙을 바꿨을 때 LLM 재호출 없이 다시 판정할 수 있다.

    `question_source`는 다음 질문을 누가 썼는지(template · llm · llm_rejected). 검사기 탈락률이
    그대로 품질 지표가 된다 — 작은 로컬 모델로 바꿀 때 전후를 비교할 유일한 숫자다.
    탈락했으면 `reject_reason`에 그 이유를 같이 남긴다(탈락률만으로는 고칠 데를 못 찾는다).
    """
    with catalog._connect() as conn:
        conn.execute(
            "UPDATE attempts SET rubric_json = ?, verdict = ?, passed = ?, weak_dims = ?,"
            " next_question = ?, question_source = ?, excerpt_path = ?,"
            " question_reject_reason = ?,"
            " rule_version = ?, model = ?, prompt_hash = ? WHERE id = ?",
            (observation.model_dump_json(), result.outcome, int(result.passed),
             join_dims(result.weak),
             next_question if next_question is not None else result.next_question,
             question_source, excerpt_path or None, reject_reason or None, result.rule_version,
             model, prompt_hash, attempt_id),
        )


def get(attempt_id: int) -> sqlite3.Row | None:
    with catalog._connect() as conn:
        return conn.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()


def rubric_json(row: sqlite3.Row) -> dict | None:
    return json.loads(row["rubric_json"]) if row["rubric_json"] else None
