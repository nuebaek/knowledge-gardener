import logging

from langgraph.graph import MessagesState
from langchain_core.messages import AIMessage, SystemMessage
from app.core import attempts, catalog, jobs, telemetry
from app.domain import rubric
from app.domain.rubric import recall_question
from app.rag.chain import (
    _extract_sources, apply_fallback, TOP_K, RELEVANCE_THRESHOLD, decide, observe_turn,
    bm25_search, rerank_docs, RERANK_POOL_K,
)
from app.rag.prompts import TOPIC_EXTRACT_PROMPT
from app.rag.state import GraphState, StudySessionState
from app.rag.study_session import (
    MAX_CONTEXT_MESSAGES, apply_verdict, flatten_conversation, is_complete, serialize_for_daily_note,
)
from app.schemas.rag import TopicList
from app.writer.writer import save_raw_session, write_daily_note

logger = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = "제공된 자료에 이 내용이 없습니다."  # PROMPT가 근거 없을 때 쓰라고 지시하는 문구와 동일
FINALIZE_CONFIRM_MESSAGE = "수고했어요! 오늘 배운 내용 정리해서 저장할까요? 더 이야기하고 싶은 게 있으면 말해주세요."
# judge가 전부 실패한 턴 — 답은 저장됐고 판정만 뒤로 밀렸다는 걸 사용자에게 그대로 말한다.
JUDGE_UNAVAILABLE_MESSAGE = "답은 저장했어요. 판정이 지금 안 돼서 나중에 다시 할게요."


def _last_question(messages) -> str:
    """사용자가 답한 그 질문. 마지막 발화(사용자 답) 앞의 가장 최근 AI 발화다."""
    for m in reversed(messages[:-1]):
        if isinstance(m, AIMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def make_agent_node(llm, tools, system_prompt):
    llm_with_tools = apply_fallback(llm, lambda m: m.bind_tools(tools))

    def agent_node(state: MessagesState):
        messages = [SystemMessage(content=system_prompt)] + state["messages"][-MAX_CONTEXT_MESSAGES:]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    return agent_node


def make_nodes(vectorstore, prompt, rewrite_prompt, llm, bm25=None, bm25_docs=None, reranker=None):
    llm = apply_fallback(llm)

    def retrieve_node(state: GraphState):
        if vectorstore is None:
            # 활성 리비전이 없는 사용자 — 찾을 코퍼스가 없으니 근거 0건.
            # generate_node가 이 상태를 "자료에 없다"로 답한다.
            return {"document": [], "doc_scores": []}

        rewritten_question = state.get("rewritten_question", "")
        if rewritten_question:
            question = rewritten_question
        else:
            question = state["question"]

        if reranker is not None and bm25 is not None:
            dense_hits = vectorstore.similarity_search(question, k=RERANK_POOL_K)
            bm25_hits = bm25_search(bm25, bm25_docs, question, RERANK_POOL_K)
            docs, scores = rerank_docs(reranker, question, dense_hits, bm25_hits, TOP_K)
            return {"document": docs, "doc_scores": scores}

        results = vectorstore.similarity_search_with_relevance_scores(question, k=TOP_K)
        return {
            "document": [doc for doc, _ in results],
            "doc_scores": [score for _, score in results],
        }

    def generate_node(state: GraphState):
        if not state["document"]:
            # 재검색까지 실패해 근거가 0개 — 빈 컨텍스트로 LLM을 부르면 비용·지연만 들고 환각 위험.
            return {"answer": NO_CONTEXT_ANSWER, "sources": []}
        context = "\n\n".join(d.page_content for d in state["document"])
        messages = prompt.invoke({"context": context, "question": state["question"]}).to_messages()
        response = llm.invoke(messages)
        sources = _extract_sources(state["document"]) if state.get("is_relevant", True) else []
        return {
            "answer": response.content,
            "sources": sources,
        }

    def grade_docs_node(state: GraphState):
        top_score = max(state["doc_scores"], default=0.0)  # 후보 0개(빈 코퍼스 등)면 관련 없음
        is_relevant = top_score > RELEVANCE_THRESHOLD
        logger.debug("grade_docs top_score=%.3f threshold=%s -> is_relevant=%s", top_score, RELEVANCE_THRESHOLD, is_relevant)
        # top-1만 통과 기준으로 쓰고 나머지 top-k를 그대로 컨텍스트/출처에 흘려보내면,
        # 2~5등처럼 threshold 밑인 문서까지 답변 근거·출처로 섞여 들어간다 — 문서 단위로 다시 거른다.
        kept = [(d, s) for d, s in zip(state["document"], state["doc_scores"]) if s > RELEVANCE_THRESHOLD]
        return {
            "is_relevant": is_relevant,
            "document": [d for d, _ in kept],
            "doc_scores": [s for _, s in kept],
        }

    def rewrite_query_node(state: GraphState):
        current_query = state.get("rewritten_question") or state["question"]
        messages = rewrite_prompt.invoke({
            "question": state["question"],
            "rewritten_question": state.get("rewritten_question", ""),
        }).to_messages()
        response = llm.invoke(messages)
        logger.debug("rewrite_query attempt %d: %r -> %r", state.get('retry_count', 0) + 1, current_query, response.content)
        return {
            "rewritten_question": response.content,
            "retry_count": state.get("retry_count", 0) + 1,
        }

    return retrieve_node, generate_node, grade_docs_node, rewrite_query_node


def _unjudged_turn(state: StudySessionState, topic: str, next_topic: str | None) -> dict:
    """judge가 실패한 턴. 답은 `attempts`에 있으니 세션은 멈추지 않고 다음 주제로 넘어간다.

    answered · seedlings에는 넣지 않는다 — 통과도 🌱도 아직 모르기 때문이다. 그 주제의
    판정은 `rejudge` 작업이 `attempts`에 채운다(복습 일정도 거기서 읽는다).
    """
    pending = [t for t in state["pending"] if t != topic]
    out = {"pending": pending, "current_explanation": "", "followups": 0}
    if pending:
        question, dims = rubric.next_topic_question(next_topic)
        out["required_dims"] = list(dims)
        out["messages"] = [AIMessage(f"{JUDGE_UNAVAILABLE_MESSAGE} {question}")]
        return out
    out["awaiting_finalize"] = True
    out["messages"] = [AIMessage(f"{JUDGE_UNAVAILABLE_MESSAGE} {FINALIZE_CONFIRM_MESSAGE}")]
    return out


def make_study_node(judge_llm, gen_llm, search_sources):
    topic_extractor = apply_fallback(gen_llm, lambda m: m.with_structured_output(TopicList))

    def study_node(state: StudySessionState):
        last_user_msg = state["messages"][-1].content
        pending = state["pending"]
        current_topic = pending[0]
        next_topic = pending[1] if len(pending) > 1 else None
        conversation = flatten_conversation(state["messages"])
        prior_explanation = state.get("current_explanation", "")
        followups = state.get("followups", 0)
        full_explanation = f"{prior_explanation}\n{last_user_msg}" if prior_explanation else last_user_msg

        # 판정은 "기본값"이 아니라 이번 질문이 실제로 요구한 차원으로 한다.
        asked_dims = state.get("required_dims") or []
        # 판정보다 먼저 저장한다. 체크포인트는 이 노드가 끝난 뒤에 쓰이므로, 두 DB 사이에서
        # 죽어도 같은 turn_id의 재요청이 이 행을 갱신한다(새 행이 생기지 않는다).
        ids = telemetry.current()
        attempt_id = attempts.start(
            catalog.DEFAULT_USER_ID,
            thread_id=ids.get("thread_id") or "unthreaded",
            turn_id=ids.get("turn_id") or telemetry.new_turn_id(),
            topic=current_topic,
            question_text=_last_question(state["messages"]),
            required_dims=asked_dims,
            rule_version=rubric.DEFAULT_RULE_VERSION,
            wording=full_explanation,
            hinted=followups > 0,  # 꼬리질문을 본 뒤의 답인가
        )

        try:
            observation = observe_turn(judge_llm, current_topic, last_user_msg, conversation,
                                       explanation=full_explanation, required_dims=asked_dims)
        except Exception:
            # 폴백까지 전부 실패 — 답은 verdict NULL로 남아 있고 재판정을 큐에 넣는다.
            logger.exception("judge 전부 실패 — attempt %s를 재판정 큐에 넣는다", attempt_id)
            jobs.enqueue(catalog.DEFAULT_USER_ID, "rejudge", {"attempt_id": attempt_id},
                         dedup_key=f"rejudge:{attempt_id}", priority=jobs.PRIORITY_INTERACTIVE)
            return _unjudged_turn(state, current_topic, next_topic)

        result = decide(observation, followups, current_topic, next_topic, full_explanation,
                        rule_version=rubric.DEFAULT_RULE_VERSION)
        attempts.finish(attempt_id, observation=observation, result=result)
        logger.debug(
            "study turn topic=%r next_topic=%r followups=%d -> verdict=%s passed=%s stay=%s weak=%s next_question=%r",
            current_topic, next_topic, followups, result.verdict, result.passed, result.stay_on_topic,
            result.weak, result.next_question,
        )

        if result.stay_on_topic:
            out = {"current_explanation": full_explanation, "followups": followups + 1,
                   "required_dims": result.next_required_dims}
            if result.next_question:
                out["messages"] = [AIMessage(result.next_question)]
            return out

        new_state = apply_verdict(state, current_topic, result.outcome, full_explanation, weak=result.weak)
        out = {
            "pending": new_state["pending"],
            "answered": new_state["answered"],
            "seedlings": new_state["seedlings"],
            "current_explanation": "",
            "required_dims": result.next_required_dims,
            "followups": 0,
        }
        if not is_complete(new_state):
            if result.next_question:
                out["messages"] = [AIMessage(result.next_question)]
            return out

        out["awaiting_finalize"] = True
        out["messages"] = [AIMessage(FINALIZE_CONFIRM_MESSAGE)]
        return out

    def finalize_node(state: StudySessionState):
        enriched_seedlings = []
        for s in state["seedlings"]:
            try:
                paths = search_sources(s["topic"])
            except Exception:
                logger.exception("seedling 근거 검색 실패: %s", s["topic"])
                paths = []
            enriched_seedlings.append({**s, "source_paths": paths})

        topics = [a["topic"] for a in state["answered"]] + [s["topic"] for s in state["seedlings"]]
        payload = {
            "topic": state.get("umbrella") or ", ".join(topics),
            "learned": serialize_for_daily_note(
                {"answered": state["answered"], "seedlings": enriched_seedlings}
            ),
            "related_concepts": topics,
            "seedlings": [s["topic"] for s in state["seedlings"]],
        }
        raw_path = save_raw_session(**payload)

        try:
            path = write_daily_note(**payload)
            return {
                "awaiting_finalize": False,
                "saved_documents": [{"type": "dailynote", "file_name": path.name}],
                "messages": [AIMessage(f"오늘 학습 정리 끝, {path.name}으로 저장했어요")],
            }
        except Exception:
            logger.exception("write_daily_note 실패 — 원본은 %s에 보존됨", raw_path.name)

        return {
            "awaiting_finalize": False,
            "saved_documents": [{"type": "dailynote_raw", "file_name": raw_path.name}],
            "messages": [AIMessage(
                f"오늘 답변은 저장했는데({raw_path.name}) 노트 정리에는 실패했어요. "
                "잠시 후 다시 시도해주세요"
            )],
        }

    def confirm_topics_node(state: StudySessionState):
        selected = state.get("selected_topics")
        pending = state["pending"]

        if selected is None:
            kept = pending
        else:
            kept = [t for t in pending if t in selected]
            if not kept:
                return {
                    "awaiting_topic_confirm": True,  # 계속 확인 대기 유지
                    "messages": [AIMessage("체크된 주제가 없어요. 어떤 걸로 시작할지 직접 말해줄래요?")],
                }

        question, dims = recall_question(kept[0])
        return {
            "pending": kept,
            "required_dims": list(dims),
            "awaiting_topic_confirm": False,
            "selected_topics": None,
            "messages": [AIMessage(question)],
        }

    def confirm_finalize_node(state: StudySessionState):
        last_user_msg = state["messages"][-1].content
        messages = TOPIC_EXTRACT_PROMPT.invoke({"conversation": f"human: {last_user_msg}"}).to_messages()
        topics = topic_extractor.invoke(messages)

        # 이번 세션에서 이미 판정 끝난 토픽은 새 주제가 아니다.
        done = {a["topic"] for a in state["answered"]} | {s["topic"] for s in state["seedlings"]}
        fresh = [t for t in topics.topics if t not in done]

        if not fresh:
            return finalize_node(state)

        question, dims = recall_question(fresh[0])
        return {
            "pending": fresh,
            "required_dims": list(dims),
            "umbrella": state.get("umbrella") or topics.umbrella,
            "awaiting_finalize": False,
            "messages": [AIMessage(question)],
        }

    return study_node, finalize_node, confirm_finalize_node, confirm_topics_node
