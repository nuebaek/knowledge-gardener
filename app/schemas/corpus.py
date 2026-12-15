from typing import Literal

from pydantic import BaseModel, Field


class CorpusResponse(BaseModel):
    count: int
    topics: list[str]


class IngestResponse(BaseModel):
    doc_id: str
    title: str
    duplicate: bool = False


class UrlRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2000)


class DocumentSummary(BaseModel):
    id: str
    title: str
    excerpt: str
    char_count: int
    created_at: str
    doc_type: str
    tags: list[str] = []
    frontmatter: dict[str, object] | None = None
    origin_url: str | None = None      # 앱에서 글 주소로 넣은 자료의 주소
    original_name: str | None = None   # 앱에서 파일로 넣은 자료의 원래 파일명
    uploaded: bool = False             # 앱에서 넣은 자료인가 — 지울 수 있는 자료
    indexed: bool = True               # 검색 색인에 반영됐나(아니면 "색인 중")


class DocumentDetail(BaseModel):
    id: str
    title: str
    content: str
    char_count: int
    created_at: str
    doc_type: str
    tags: list[str] = []
    frontmatter: dict[str, object] | None = None
    origin_url: str | None = None      # 앱에서 글 주소로 넣은 자료의 주소
    original_name: str | None = None   # 앱에서 파일로 넣은 자료의 원래 파일명
    uploaded: bool = False             # 앱에서 넣은 자료인가 — 지울 수 있는 자료
    indexed: bool = True               # 검색 색인에 반영됐나(아니면 "색인 중")


class TagRequest(BaseModel):
    name: str = Field(min_length=1, max_length=30)


class SearchHit(BaseModel):
    doc_id: str
    title: str
    section: str | None = None
    snippet: str
    match_start: int
    match_end: int


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class DocChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class DocChatRequest(BaseModel):
    question: str
    history: list[DocChatMessage] = []


class DocChatResponse(BaseModel):
    answer: str
