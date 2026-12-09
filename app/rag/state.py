from typing import Annotated

from typing_extensions import TypedDict
from langchain_core.documents import Document
from langgraph.graph import MessagesState

class GraphState(TypedDict):
    question: str
    document: list[Document]
    answer: str
    sources: list[str]
    doc_scores: list[float]
    is_relevant: bool
    retry_count: int
    rewritten_question: str | None


def append_records(left, right):
    return (left or []) + (right or [])


class StudySessionState(MessagesState):
    pending: list[str]
    answered: list[dict]
    seedlings: list[dict]
    umbrella: str
    current_explanation: str
    required_dims: list[str]  # 지금 받은 질문이 요구한 차원 (질문 템플릿이 넣는다)
    followups: int
    awaiting_finalize: bool
    awaiting_topic_confirm: bool
    selected_topics: list[str] | None
    saved_documents: Annotated[list[dict], append_records]
    mindmaps: Annotated[list[str], append_records]
    sources: Annotated[list[list[str]], append_records]
