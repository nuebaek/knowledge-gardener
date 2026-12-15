import logging
import time

from fastapi import HTTPException

from app.core import telemetry
from app.visualizer.visualizer import generate_mindmap_plaintext
from app.schemas.rag import ConverseResponse, SavedDocument, SessionInfo, ThreadHistoryResponse, ThreadMessage

logger = logging.getLogger(__name__)


def _new_slice(before: dict, after: dict, key: str) -> list:
    return after.get(key, [])[len(before.get(key, [])):]


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)


def _active_session(values: dict) -> bool:
    return bool(values.get("pending")) and not values.get("awaiting_topic_confirm")


def _session_info(values: dict) -> SessionInfo | None:
    if not _active_session(values):
        return None
    done = len({a["topic"] for a in values.get("answered", [])} | {s["topic"] for s in values.get("seedlings", [])})
    done += len(values.get("skipped_topics") or [])
    return SessionInfo(topic=values["pending"][0], index=done + 1, total=done + len(values["pending"]))


def converse(agent_graph, message: str, thread_id: str, selected_topics: list[str] | None = None,
             turn_id: str | None = None, mode: str = "qa", action: str | None = None,
             topic: str | None = None) -> ConverseResponse:
    # turn_id는 여기서 만든다 — 턴 경계를 아는 건 그래프를 invoke하는 이 지점뿐이고,
    # 노드 계측(node_spans)은 config로 내려온 이 값을 그대로 쓴다.
    # 호출자가 넘기는 경우는 계측 러너뿐이다: 턴 벽시계 시간을 재는 쪽이 그 턴의 id를 알아야
    # 나중에 node_spans와 짝지을 수 있는데, 여기서 만들면 그 id가 밖으로 나가지 않는다.
    # mode·action은 턴마다 오는 요청이라 상태가 아니라 config에 실어 보낸다(지울 상태가 안 생긴다).
    config = {"configurable": {"thread_id": thread_id, "turn_id": turn_id or telemetry.new_turn_id(),
                               "mode": mode, "action": action, "topic": topic}}
    before = agent_graph.get_state(config).values

    if action == "mindmap":
        # 리포트 뒤 버튼 — 그래프를 돌리지 않고 이 스레드의 마지막 리포트를 기존 마인드맵 함수에 넘긴다.
        report = next((m for m in reversed(before.get("messages", []))
                       if m.additional_kwargs.get("kind") == "report"), None)
        if report is None:
            return ConverseResponse(answer="마인드맵으로 만들 리포트가 아직 없어요.")
        return ConverseResponse(answer="", mindmap_plaintext=generate_mindmap_plaintext([_content_text(report.content)]))

    if action in ("hint", "skip", "next", "end", "answer") and not _active_session(before):
        # 눌린 버튼이 낡았다(새로고침·끝난 세션). 그래프를 돌리지 않는다.
        return ConverseResponse(answer="진행 중인 세션이 없어요. 입구에서 새로 시작해줘.")

    graph_input = {"messages": [("human", message)]}
    if selected_topics is not None:
        graph_input["selected_topics"] = selected_topics

    start = time.perf_counter()
    try:
        after = agent_graph.invoke(graph_input, config=config)
    except Exception as exc:
        # 예외 원문엔 API 키·내부 경로가 섞일 수 있다 — 서버 로그에만 남기고 클라이언트엔 고정 문구.
        logger.exception("converse 실패 thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="응답을 만들지 못했어요. 잠시 후 다시 시도해주세요.") from exc
    finally:
        logger.info("converse thread_id=%s elapsed_ms=%.0f", thread_id, (time.perf_counter() - start) * 1000)

    last = after["messages"][-1]
    # 이 턴에 응답이 없을 수 있다(저장된 마지막 메시지가 사용자 것) — 그래프는 늘 AI 메시지로 끝난다.
    kind = last.additional_kwargs.get("kind", "plain")
    sources_calls = _new_slice(before, after, "sources")
    # 이번 턴에 패스/부분설명으로 새로 seedling이 된 토픽 — apply_verdict가 seedlings에
    # 통째로 추가한 걸 그대로 쓰므로, before 이후로 늘어난 만큼만 diff로 잘라낸다.
    new_seedlings = _new_slice(before, after, "seedlings")

    return ConverseResponse(
        answer=_content_text(last.content),
        kind=kind,
        saved_documents=[SavedDocument(**doc) for doc in _new_slice(before, after, "saved_documents")],
        sources=sources_calls[-1] if sources_calls and kind == "answer" else [],
        recall=[s["topic"] for s in new_seedlings],
        awaiting_topic_confirm=after.get("awaiting_topic_confirm", False),
        topics=after.get("pending", []) if after.get("awaiting_topic_confirm") else [],
        session=_session_info(after),
        held=bool(last.additional_kwargs.get("held")),
        noted=after.get("noted", []) if kind == "report" else [],
    )


def get_thread_history(agent_graph, thread_id: str) -> ThreadHistoryResponse:
    config = {"configurable": {"thread_id": thread_id}}
    messages = agent_graph.get_state(config).values.get("messages", [])
    return ThreadHistoryResponse(
        thread_id=thread_id,
        messages=[ThreadMessage(role=m.type, content=_content_text(m.content)) for m in messages],
    )
