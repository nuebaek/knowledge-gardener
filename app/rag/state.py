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
    english_question: str | None  # 못 찾은 한국어 질문을 옮긴 영어 질문. 번역에 실패하면 None


def append_records(left, right):
    return (left or []) + (right or [])


class StudySessionState(MessagesState):
    pending: list[str]
    answered: list[dict]
    seedlings: list[dict]
    umbrella: str
    current_explanation: str
    required_dims: list[str]  # 지금 받은 질문이 요구한 차원 (질문 템플릿이 넣는다)
    ladder_step: int          # 지금 답하고 있는 질문이 사다리 몇 칸인가 (0=주제 여는 질문)
    asked_dim: str | None     # 그 질문이 겨눈 차원 — 다음 칸은 다른 차원으로 돌릴 수 있다
    asked_questions: list[str]  # 이 주제에서 이미 한 질문들. 비슷한 문장을 다시 내보내지 않는다
    topic_start: int          # 지금 주제를 연 질문이 messages의 몇 번째인가 — 판정 대화는 거기서부터
    shown_excerpt: bool       # 이 주제에서 자료 발췌를 보여준 적이 있나 — "도움 받아 통과"의 기준
    best_scores: dict[str, int]  # 이 주제에서 차원별로 받은 최고점 — "빠진 것"은 2점에 닿은 적 없는 것
    empty_nudges: int         # "ㅇㅇ"처럼 내용 없는 답에 다시 청한 횟수
    noted: list[str]          # 세션 중 물어본 다른 개념 — 리포트 뒤에 질의응답으로 잇는다
    skipped_topics: list[str]  # '다음 주제'로 건너뛴 주제 — 기록도 🌱도 없이 리포트에만 남는다
    awaiting_topic_confirm: bool
    selected_topics: list[str] | None
    saved_documents: Annotated[list[dict], append_records]
    mindmaps: Annotated[list[str], append_records]
    sources: Annotated[list[list[str]], append_records]
