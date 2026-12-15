from typing import Literal

from pydantic import BaseModel, Field

DIMS = ("definition", "mechanism", "application", "connection")  # 채점 네 차원(정의·원리·적용·연결)


class TopicList(BaseModel):
    topics: list[str]
    umbrella: str = ""


class DimScore(BaseModel):
    evidence: str = Field(description="이 점수의 근거가 된 사용자 발화 원문 인용. 없으면 빈 문자열")
    score: Literal[0, 1, 2]


class RubricResult(BaseModel):
    """judge LLM의 관찰 결과. 판정과 질문 문장은 chain.decide()가 코드로 만든다."""
    skipped: bool = Field(description="모른다/패스 등 설명 시도 자체가 없음")
    on_topic: bool = Field(True, description="설명이 topic에 대한 것인가. 다른 개념만 설명했으면 false")
    hedged: bool = Field(description="최신 발화에 스스로의 불확실성 표지(?, 음.., ~것 같은데, 들었어 등)가 있음")
    hedge_evidence: str = ""
    definition: DimScore
    mechanism: DimScore
    application: DimScore
    connection: DimScore


class RubricObservation(RubricResult):
    """저장·판정용 관찰 기록 = judge가 채운 RubricResult + 그 질문이 요구한 차원.

    `required_dims`는 질문 템플릿이 코드로 넣는다. judge에게 주는 스키마(= 프롬프트)는
    RubricResult 그대로 유지해, 요구 차원을 도입해도 저장된 평가 자료를 다시 돌리지
    않아도 되게 했다. 규칙 2에서 요구하지 않은 차원의 점수는 `미관찰`(None)이고 0점이
    아니다 — observed()로 꺼낸다.
    """
    required_dims: list[str] = []  # 빈 값 = rubric.DEFAULT_REQUIRED_DIMS

    @classmethod
    def of(cls, result: RubricResult, required_dims: list[str] | None = None) -> "RubricObservation":
        return cls(**result.model_dump(), required_dims=list(required_dims or []))

    def scores(self) -> dict[str, int]:
        """judge가 관찰한 네 차원의 원점수(판정 입력)."""
        return {d: getattr(self, d).score for d in DIMS}

    def evidence(self) -> dict[str, str]:
        return {d: getattr(self, d).evidence for d in DIMS}

    def observed(self) -> dict[str, int | None]:
        """요구하지 않은 차원은 None(미관찰) — 기록·표시용."""
        from app.domain import rubric
        return rubric.observed_scores(self.scores(), self.required_dims)

    @property
    def connection_quote(self) -> str:
        """'연결'을 요구하지 않은 질문에서도 늘 남는 관계 인용 — 지도 실선의 재료."""
        return (self.connection.evidence or "").strip()


class TurnResult(BaseModel):
    """study_node가 소비하는 결정. verdict는 태도(확신)만 — 통과 여부는 passed."""
    verdict: Literal["explained", "partial", "skip"]
    # 사다리 다음 칸. None = 이 주제는 끝(다음 주제로). 미달이면 반드시 지금보다 큰 값이다.
    next_step: int | None = None
    next_dim: str | None = None   # 그 칸에서 겨눌 차원
    assisted: bool = False        # 자료 발췌를 보고 설명해서 통과 — 맨 통과와 구분한다
    next_question: str | None = None
    # next_question이 요구하는 차원 — 다음 턴의 판정이 이 값을 쓴다. 질문을 만든 템플릿이
    # 들고 있던 것을 그대로 넘긴다("기본값으로 판정"이 아니라 "물어본 대로 판정").
    next_required_dims: list[str] = []
    passed: bool = True
    weak: list[str] = []
    rule_version: Literal[1, 2] = 2  # 1 = 합계 >= 4 (기존 평가 자료), 2 = 요구 차원 모두 2점

    @property
    def stay_on_topic(self) -> bool:
        """이 주제를 더 파는가 = 사다리에 다음 칸이 남았는가."""
        return self.next_step is not None

    @property
    def outcome(self) -> str:
        """기록 결과: 확신 있게 설명했어도 깊이 미달이면 🌱(partial).

        `assisted`는 "자료를 보고 설명해서 통과" — 맨 통과가 아니다. answered에 남기면서
        🌱도 같이 심어, 자료 없이도 나오는지 복습에서 다시 묻는다.
        """
        if self.assisted:
            return "assisted"
        return "partial" if self.verdict == "explained" and not self.passed else self.verdict


class ConverseRequest(BaseModel):
    """mode는 사용자가 입구 버튼으로 고른다 — 서버가 추측하지 않는다. 진행 중인 세션에서는
    mode와 상관없이 입력창의 말이 답이다. action은 화면의 버튼이 보낸다."""
    message: str
    thread_id: str
    mode: Literal["qa", "recall"] = "qa"
    action: Literal["hint", "skip", "next", "end", "answer", "explain_this", "mindmap"] | None = None
    topic: str | None = None   # explain_this: 설명해볼 주제(방금 한 질문)
    selected_topics: list[str] | None = None


class SavedDocument(BaseModel):
    type: str
    file_name: str


class SessionInfo(BaseModel):
    topic: str
    index: int
    total: int


class ConverseResponse(BaseModel):
    answer: str
    kind: Literal["answer", "report", "plain"] = "plain"
    saved_documents: list[SavedDocument] = []
    sources: list[str] = []
    recall: list[str] = []
    awaiting_topic_confirm: bool = False
    topics: list[str] = []
    session: SessionInfo | None = None   # 진행 중인 인출 세션(없으면 None)
    held: bool = False                   # 방금 말을 질문으로 보고 채점하지 않았다 — "답으로 채점하기" 버튼용
    noted: list[str] = []                # 세션이 끝났을 때, 그 세션 중에 메모한 개념
    mindmap_plaintext: str | None = None  # action=mindmap의 답 — 리포트 뒤 마인드맵 버튼


class ThreadMessage(BaseModel):
    role: str
    content: str


class ThreadHistoryResponse(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]