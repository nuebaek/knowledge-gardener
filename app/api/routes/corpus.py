from fastapi import APIRouter, File, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.services import corpus_service, ingest_service
from app.schemas.corpus import (
    CorpusResponse, DocChatRequest, DocChatResponse, DocumentDetail, DocumentSummary, IngestResponse,
    SearchResponse, TagRequest, UrlRequest,
)

router = APIRouter()


@router.get("/corpus", response_model=CorpusResponse)
def corpus() -> CorpusResponse:
    return corpus_service.get_corpus()


@router.get("/documents", response_model=list[DocumentSummary])
def documents(doc_type: str | None = None, tag: str | None = None) -> list[DocumentSummary]:
    return corpus_service.list_documents(doc_type=doc_type, tag=tag)


@router.get("/tags", response_model=list[str])
def tags() -> list[str]:
    return corpus_service.list_tags()


# 고정 경로(upload · url)는 아래 {doc_id:path} 라우트보다 먼저 등록해야 문서 id로 먹히지 않는다.
@router.post("/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)) -> IngestResponse:
    data = await file.read(ingest_service.MAX_FILE_BYTES + 1)  # 상한 + 1바이트만 읽어도 초과를 안다
    return await run_in_threadpool(ingest_service.add_file, file.filename or "", data)


@router.post("/documents/url", response_model=IngestResponse)
def add_document_url(body: UrlRequest) -> IngestResponse:
    return ingest_service.add_url(body.url)


@router.get("/documents/{doc_id:path}", response_model=DocumentDetail)
def document(doc_id: str) -> DocumentDetail:
    return corpus_service.get_document(doc_id)


@router.post("/documents/{doc_id:path}/tags", response_model=list[str])
def add_tag(doc_id: str, body: TagRequest) -> list[str]:
    return corpus_service.add_tag(doc_id, body.name)


@router.delete("/documents/{doc_id:path}/tags/{name}", response_model=list[str])
def remove_tag(doc_id: str, name: str) -> list[str]:
    return corpus_service.remove_tag(doc_id, name)


@router.get("/search", response_model=SearchResponse)
def search(q: str = "") -> SearchResponse:
    return corpus_service.search_documents(q)


@router.post("/documents/{doc_id:path}/ask", response_model=DocChatResponse)
def ask_about_document(doc_id: str, body: DocChatRequest) -> DocChatResponse:
    history = [{"role": m.role, "content": m.content} for m in body.history]
    answer = corpus_service.ask_about_document(doc_id, body.question, history)
    return DocChatResponse(answer=answer)


# {doc_id:path}가 태그 삭제 주소까지 삼키지 않게 태그 라우트보다 뒤에 둔다.
@router.delete("/documents/{doc_id:path}", status_code=204)
def delete_document(doc_id: str) -> None:
    ingest_service.delete(doc_id)
