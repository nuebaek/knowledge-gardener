import functools
import sqlite3

from langgraph.graph import START, StateGraph, END
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import ToolMessage

from app.core import index
from app.core.catalog import DEFAULT_USER_ID
from app.core.paths import CHECKPOINTS_DB
from app.core.telemetry import instrument_node
from app.rag.state import GraphState, StudySessionState
from app.rag.chain import (
    build_embeddings, build_llm, search_excerpt, search_source_paths, build_reranker,
)
from app.rag.nodes import make_nodes, make_agent_node, make_study_node
from app.rag.prompts import AGENT_SYSTEM_PROMPT, PROMPT, REWRITE_PROMPT


def route_after_grade(state: GraphState):
    if state.get("is_relevant", True):
        return "generate"
    if state.get("retry_count", 0) >= 2:
        return "generate"
    return "rewrite_query"


def check_pending(state: StudySessionState):
    if state.get("awaiting_finalize"):
        return "confirm_finalize"
    if state.get("awaiting_topic_confirm"):
        return "confirm_topics"
    return "study" if state.get("pending") else "agent"


def route_after_tools(state: StudySessionState):
    message = state["messages"][-1]
    if state.get("pending") or (isinstance(message, ToolMessage) and message.name == "answer_question"):
        return END
    return "agent"


def build_checkpointer(path=None) -> SqliteSaver:
    """대화 상태를 파일에 둔다 — 재시작해도 세션이 이어진다.

    `check_same_thread=False`: uvicorn은 요청을 스레드풀에서 처리하는데 체크포인터는
    프로세스 하나가 공유한다. 쓰기는 WAL + busy_timeout으로 줄을 세운다.
    """
    db = path or CHECKPOINTS_DB
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, check_same_thread=False)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    return SqliteSaver(conn)


def build_rag_graph(user_id: int = DEFAULT_USER_ID):
    """그 사용자의 활성 리비전 하나만 보는 QA 그래프. dense와 BM25가 같은 리비전이다.

    dense+BM25 후보를 cross-encoder로 재점수한다(RRF는 n=210 실측에서 기각됨,
    docs/2026-08-04-hybrid-search-design.md §4/§7) — 인덱스·리랭커는 그래프 빌드 시
    한 번만 만들고(코퍼스가 작아 매 요청 재구축은 낭비), 이후 매 질문마다 재사용.
    """
    embeddings = build_embeddings()
    index.ensure_revision(user_id, embeddings)
    # 활성 리비전이 없을 수 있다 — 자료가 아직 하나도 없거나, 첫 리비전이 검증에 걸려
    # 활성이 된 리비전이 없는 경우. 그때는 검색기 없이 그래프를 만들고 인출은 근거 0건으로
    # 답한다. 여기서 터뜨리면 그 사용자는 질문은 물론 자료를 올릴 화면조차 못 본다.
    revision = index.open_active(user_id, embeddings)
    llm = build_llm()
    reranker = build_reranker()

    retrieve_node, generate_node, grade_docs_node, rewrite_query_node = make_nodes(
        revision.vectorstore if revision else None, PROMPT, REWRITE_PROMPT, llm,
        bm25=revision.bm25 if revision else None,
        bm25_docs=revision.docs if revision else [],
        reranker=reranker,
        get_revision=lambda: index.open_active(user_id, embeddings),
    )

    graph = StateGraph(GraphState)
    graph.add_node("retrieve", instrument_node("retrieve", retrieve_node))
    graph.add_node("generate", instrument_node("generate", generate_node))
    graph.add_node("grade_docs", instrument_node("grade_docs", grade_docs_node))
    graph.add_node("rewrite_query", instrument_node("rewrite_query", rewrite_query_node))
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_docs")
    graph.add_conditional_edges(
        "grade_docs",
        route_after_grade,
        {"generate": "generate", "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)

    return graph.compile()


def build_agent_graph(llm=None, tools=None, checkpointer=None, search_sources=None, judge_llm=None,
                      search_excerpt_fn=None):
    from app.rag.tools import make_tools  # 순환 import 방지

    # 구조화 출력(판정·write_daily 주제 추출)은 추론을 끈다 — 같은 결과에 지연만 수십 배.
    # 실측(nemotron): judge 20~140s → 1~2s, 주제 추출 11.9s → 0.5s.
    # 회상 질문은 끄면 "주말 동안 공부한"처럼 맥락을 지어내 켬 유지. agent 도구 선택도 평가 전이라 켬.
    # Sonnet(build_judge_llm)은 오프라인 벤치마크 전용, 실사용 경로엔 안 태운다.
    fast_llm = llm if llm is not None else build_llm(reasoning=False)
    judge_llm = judge_llm if judge_llm is not None else fast_llm
    llm = llm if llm is not None else build_llm()
    tools = tools if tools is not None else make_tools(llm=fast_llm)  # llm은 write_daily 주제 추출에만 쓰임
    search_sources = search_sources if search_sources is not None else functools.partial(
        search_source_paths, DEFAULT_USER_ID
    )
    # 2칸의 힌트와 3칸의 발췌는 학습자가 올린 자료에서만 나온다.
    find_excerpt = search_excerpt_fn if search_excerpt_fn is not None else functools.partial(
        search_excerpt, DEFAULT_USER_ID
    )
    agent_node = make_agent_node(llm, tools, AGENT_SYSTEM_PROMPT)
    study_node, finalize_node, confirm_finalize_node, confirm_topics_node = make_study_node(
        judge_llm, fast_llm, search_sources, find_excerpt)

    graph = StateGraph(StudySessionState)
    graph.add_node("agent", instrument_node("agent", agent_node))
    graph.add_node("tools", instrument_node("tools", ToolNode(tools)))
    graph.add_node("study", instrument_node("study", study_node))
    graph.add_node("confirm_finalize", instrument_node("confirm_finalize", confirm_finalize_node))
    graph.add_node("confirm_topics", instrument_node("confirm_topics", confirm_topics_node))

    graph.add_conditional_edges(START, check_pending, {
        "agent": "agent", "study": "study",
        "confirm_finalize": "confirm_finalize", "confirm_topics": "confirm_topics",
    })
    graph.add_edge("study", END)
    graph.add_edge("confirm_finalize", END)
    graph.add_edge("confirm_topics", END)
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_conditional_edges("tools", route_after_tools, {END: END, "agent": "agent"})

    return graph.compile(checkpointer=checkpointer or build_checkpointer())
