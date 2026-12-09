"""턴 단위 계측 — LangGraph 노드마다 `node_spans` 1행, LLM 호출마다 `llm_calls` 1행.

두 가지 원칙으로 쓴다.

1. **기록은 턴을 깨뜨리지 않는다.** INSERT가 실패하면 warning만 남기고 그대로 진행한다.
   관측은 기능이 아니라 기능에 붙은 곁가지이고, 디스크가 차거나 스키마가 밀렸다고 공부
   세션이 500으로 죽으면 안 된다.
2. **행 하나에 INSERT 하나.** 배치·버퍼·백그라운드 큐는 없다. 노드 하나에 수 ms,
   LLM 호출 하나에 수 초가 걸리는 경로라 sqlite INSERT 한 번(1ms 미만)은 묻힌다.

`thread_id`/`turn_id`는 LangGraph config(`configurable`)에서 받는다. 중첩 그래프
(agent 도구 안에서 도는 RAG 그래프)는 config가 전달되지 않을 수 있어, 바깥 노드가
contextvar에 넣어둔 값을 대신 쓴다.
"""
import contextvars
import inspect
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from hashlib import sha256

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from app.core import catalog

logger = logging.getLogger(__name__)

# 노드 래퍼가 넣고 LLM 래퍼가 읽는다. 쓰는 쪽과 읽는 쪽이 같은 노드 실행 프레임 안에
# 있으므로(노드가 LLM을 동기로 부른다) contextvar 하나로 충분하다.
_CURRENT: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "telemetry_turn", default=None
)


def new_turn_id() -> str:
    """턴 하나의 식별자. 그래프를 invoke하는 쪽(서비스 계층)이 턴 경계를 안다."""
    return uuid.uuid4().hex[:12]


def current() -> dict:
    return _CURRENT.get() or {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _insert(sql: str, params: tuple) -> None:
    try:
        with catalog._connect() as conn:
            conn.execute(sql, params)
    except Exception:  # 계측 실패로 턴을 죽이지 않는다 (모듈 docstring 1번)
        logger.warning("계측 기록 실패 — 턴은 계속 진행한다", exc_info=True)


# ---------------- 노드 ----------------

def record_node_span(thread_id, turn_id, node: str, latency_ms: int) -> None:
    _insert(
        "INSERT INTO node_spans (thread_id, turn_id, node, latency_ms, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (thread_id, turn_id, node, latency_ms, _now()),
    )


def _caller(node):
    """노드를 부르는 방법은 셋 — 래핑할 때 한 번만 정한다(매 호출마다 signature()를 보면
    그 자체가 계측 오버헤드가 된다)."""
    if hasattr(node, "invoke"):  # ToolNode 등 Runnable
        return lambda state, config: node.invoke(state, config)
    if len(inspect.signature(node).parameters) > 1:
        return lambda state, config: node(state, config)
    return lambda state, config: node(state)


def instrument_node(name: str, node):
    """LangGraph 노드 하나를 감싸 `node_spans` 1행을 남긴다.

    래퍼가 `config`를 받는 것은 LangGraph가 노드 시그니처를 보고 config를 넘겨주기
    때문이다 — 원래 노드가 config를 안 받아도 래퍼에서는 받아야 thread_id를 안다.
    예외가 나도 span은 남긴다(실패한 노드의 지연도 지연이다).
    """

    call = _caller(node)

    def wrapped(state, config=None):
        configurable = (config or {}).get("configurable") or {}
        ambient = current()
        thread_id = configurable.get("thread_id") or ambient.get("thread_id")
        turn_id = configurable.get("turn_id") or ambient.get("turn_id")
        token = _CURRENT.set({"thread_id": thread_id, "turn_id": turn_id, "node": name})
        start = time.perf_counter()
        try:
            return call(state, config)
        finally:
            _CURRENT.reset(token)
            record_node_span(
                thread_id, turn_id, name, round((time.perf_counter() - start) * 1000)
            )

    wrapped.__name__ = name
    return wrapped


# ---------------- LLM 호출 ----------------

# 앞쪽을 먼저 본다 — 429 응답 본문에 "json"이 섞여 schema로 잘못 잡히는 걸 막는다.
_ERROR_HINTS = (
    ("rate_limit", ("429", "rate limit", "rate_limit", "too many requests", "quota")),
    ("timeout", ("timeout", "timed out")),
    ("schema", ("validation", "pydantic", "schema", "json", "parse")),
)


def error_kind(exc: BaseException | None) -> str | None:
    """예외를 429 · timeout · 스키마 실패 · 그 외로 좁힌다.

    제공처마다 예외 타입이 달라(openai.RateLimitError, httpx.ReadTimeout, 평문 HTTPError)
    타입만으로는 못 가른다 — status_code를 먼저 보고, 없으면 메시지 문자열로 떨어진다.
    """
    if exc is None:
        return None
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    if status == 429:
        return "rate_limit"
    text = f"{type(exc).__name__} {exc}".lower()
    for kind, hints in _ERROR_HINTS:
        if any(hint in text for hint in hints):
            return kind
    return "other"


def prompt_hash(value) -> str:
    """프롬프트 동일성 비교용. 평가 결과를 프롬프트 변경과 묶어 보려면 내용 자체가 아니라
    해시만 있으면 된다(원문은 사용자 설명이 섞여 있어 관측 테이블에 넣지 않는다)."""
    return sha256(str(value).encode("utf-8")).hexdigest()[:16]


def _usage(result) -> tuple[int | None, int | None]:
    usage = getattr(result, "usage_metadata", None)
    if not isinstance(usage, dict):
        return None, None
    return usage.get("input_tokens"), usage.get("output_tokens")


def _schema_ok(result, kind: str | None) -> int | None:
    """구조화 출력인 호출만 0/1, 나머지는 NULL. with_structured_output의 결과는 pydantic
    모델이므로 호출부에서 플래그를 따로 넘기지 않아도 결과 타입으로 알 수 있다 — 단
    langchain의 AIMessage도 pydantic 모델이라서(그래서 BaseModel 검사만으로는 평범한
    생성 호출까지 전부 1이 된다) 메시지는 빼야 한다."""
    if isinstance(result, BaseModel) and not isinstance(result, BaseMessage):
        return 1
    if kind == "schema":
        return 0
    return None


def record_llm_call(
    *,
    provider: str,
    model: str,
    latency_ms: int,
    prompt: object,
    result=None,
    fallback_from: str | None = None,
    error_kind: str | None = None,
) -> None:
    """논리적 LLM 호출 하나에 1행. 폴백이 돌았으면 `fallback_from`은 직전에 실패한 모델,
    `error_kind`는 그 실패 이유이고, provider/model/는 실제로 답을 돌려준 쪽이다."""
    prompt_tokens, completion_tokens = _usage(result)
    _insert(
        "INSERT INTO llm_calls (thread_id, node, profile, provider, model, latency_ms,"
        " prompt_tokens, completion_tokens, fallback_from, error_kind, schema_ok,"
        " prompt_hash, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            current().get("thread_id"),
            current().get("node"),
            os.getenv("LLM_PROFILE"),
            provider,
            model,
            latency_ms,
            prompt_tokens,
            completion_tokens,
            fallback_from,
            error_kind,
            _schema_ok(result, error_kind),
            prompt_hash(prompt),
            _now(),
        ),
    )
