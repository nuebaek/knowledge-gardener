import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.core import catalog
from app.services import corpus_service as corpus_controller
from app.api.routes.corpus import router


def _client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _seed(base, rel, content, doc_type, source_type, title):
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    catalog.upsert_document(catalog.DEFAULT_USER_ID, path, source_type=source_type, doc_type=doc_type, title=title)
    return rel


def test_documents_list_includes_writer_and_ingest_docs(isolated_corpus):
    _seed(isolated_corpus, "data/writer/til/a.md", "til content", "til", "writer", "A")
    _seed(isolated_corpus, "data/processed/b.md", "processed content", "processed", "ingest", "B")

    res = _client().get("/documents")
    assert res.status_code == 200
    assert {d["id"] for d in res.json()} == {"data/writer/til/a.md", "data/processed/b.md"}


def test_documents_filter_by_doc_type(isolated_corpus):
    _seed(isolated_corpus, "data/writer/til/a.md", "til content", "til", "writer", "A")
    _seed(isolated_corpus, "data/processed/b.md", "processed content", "processed", "ingest", "B")

    res = _client().get("/documents", params={"doc_type": "til"})
    assert [d["id"] for d in res.json()] == ["data/writer/til/a.md"]


def test_tag_add_filter_remove_roundtrip(isolated_corpus):
    doc_id = _seed(isolated_corpus, "data/writer/til/a.md", "til content", "til", "writer", "A")
    client = _client()

    detail = client.get(f"/documents/{doc_id}").json()
    assert detail["tags"] == []

    assert client.post(f"/documents/{doc_id}/tags", json={"name": "교육자료"}).json() == ["교육자료"]
    assert [d["id"] for d in client.get("/documents", params={"tag": "교육자료"}).json()] == [doc_id]

    assert client.delete(f"/documents/{doc_id}/tags/교육자료").json() == []
    assert client.get("/tags").json() == []  # orphan 태그도 같이 정리돼야 함


def test_get_document_not_in_catalog_returns_404(isolated_corpus):
    res = _client().get("/documents/does/not/exist.md")
    assert res.status_code == 404


def test_resolve_rejects_paths_outside_allowed_roots(isolated_corpus):
    """URL 레이어(TestClient)는 "../" 를 브라우저/클라이언트 단에서 정규화해버려서 진짜
    경로 탈출 시도를 흉내내기 어렵다 — 그래서 가드 함수(_resolve)를 직접 호출해서 검증."""
    with pytest.raises(HTTPException) as exc:
        corpus_controller._resolve("../../../../etc/passwd")
    assert exc.value.status_code == 404


def test_ask_about_document_returns_answer(isolated_corpus, monkeypatch):
    _seed(
        isolated_corpus, "data/processed/a.md",
        "---\ntitle: A\n---\ncontent about topic X",
        "processed", "ingest", "A",
    )
    monkeypatch.setattr(
        corpus_controller,
        "answer_document_question",
        lambda question, document_text, history: f"answered: {question} | doc={document_text} | history={history}",
    )

    res = _client().post(
        "/documents/data/processed/a.md/ask",
        json={"question": "X가 뭐야?", "history": [{"role": "user", "content": "이전 질문"}]},
    )

    assert res.status_code == 200
    body = res.json()
    assert "X가 뭐야?" in body["answer"]
    assert "content about topic X" in body["answer"]
    assert "이전 질문" in body["answer"]
    assert "title: A" not in body["answer"]  # frontmatter는 get_document()가 이미 벗겨서 넘겨야 함


def test_ask_about_document_404_for_missing_doc(isolated_corpus):
    res = _client().post(
        "/documents/data/processed/missing.md/ask",
        json={"question": "hi", "history": []},
    )
    assert res.status_code == 404


def test_ask_about_document_defaults_history_to_empty(isolated_corpus, monkeypatch):
    _seed(isolated_corpus, "data/processed/a.md", "content", "processed", "ingest", "A")
    monkeypatch.setattr(
        corpus_controller, "answer_document_question", lambda question, document_text, history: "ok"
    )

    res = _client().post("/documents/data/processed/a.md/ask", json={"question": "hi"})

    assert res.status_code == 200
    assert res.json() == {"answer": "ok"}


# --- 학습 기록: documents에는 없지만 목록 · 읽기는 계속 된다 -----------------------

NOTE = """---
date: 2026-12-09
topic: 드롭아웃
seedlings:
- 배치 정규화
---

> 드롭아웃은 뉴런을 무작위로 끄는 것
"""


def _seed_note(base, rel):
    """노트는 catalog에 등록하지 않는다 — upsert_document가 거부하는 게 정상이다."""
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(NOTE, encoding="utf-8")
    return rel


def test_학습_기록은_등록을_거부당한다(isolated_corpus):
    path = isolated_corpus / "data/writer/dailynote/2026-12-09-드롭아웃.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(NOTE, encoding="utf-8")

    uid = catalog.DEFAULT_USER_ID
    assert catalog.upsert_document(uid, path, source_type="writer", doc_type="dailynote",
                                   title="드롭아웃") is False
    assert catalog.list_documents(uid) == []
    assert catalog.fts_search(uid, "드롭아웃") == []


def test_학습_기록도_문서_목록에_보인다(isolated_corpus):
    """documents에서 빠졌어도 노트 라이브러리 · 폴더 탭 · 🌱 사이드바는 그대로 돌아야 한다
    — 프런트는 GET /documents 하나만 보기 때문이다."""
    doc_id = _seed_note(isolated_corpus, "data/writer/dailynote/2026-12-09-드롭아웃.md")
    _seed(isolated_corpus, "data/processed/b.md", "processed content", "processed", "ingest", "B")

    docs = _client().get("/documents").json()

    assert {d["id"] for d in docs} == {doc_id, "data/processed/b.md"}
    note = next(d for d in docs if d["id"] == doc_id)
    assert note["doc_type"] == "dailynote"          # 폴더 탭이 쓰는 값
    assert note["title"] == "드롭아웃"
    assert note["frontmatter"]["seedlings"] == ["배치 정규화"]  # 🌱 사이드바가 쓰는 값


def test_학습_기록_doc_type_필터도_된다(isolated_corpus):
    doc_id = _seed_note(isolated_corpus, "data/writer/dailynote/2026-12-09-드롭아웃.md")
    _seed(isolated_corpus, "data/processed/b.md", "processed content", "processed", "ingest", "B")

    res = _client().get("/documents", params={"doc_type": "dailynote"})
    assert [d["id"] for d in res.json()] == [doc_id]


def test_학습_기록_본문도_읽힌다(isolated_corpus):
    doc_id = _seed_note(isolated_corpus, "data/writer/dailynote/2026-12-09-드롭아웃.md")

    detail = _client().get(f"/documents/{doc_id}").json()
    assert "뉴런을 무작위로 끄는 것" in detail["content"]
    assert detail["doc_type"] == "dailynote"
    assert detail["tags"] == []


def test_학습_기록에는_태그를_못_붙인다(isolated_corpus):
    """태그는 documents에 달린다. 404("없는 문서")로 답하면 노트가 사라진 것처럼 보인다."""
    doc_id = _seed_note(isolated_corpus, "data/writer/dailynote/2026-12-09-드롭아웃.md")

    res = _client().post(f"/documents/{doc_id}/tags", json={"name": "교육자료"})
    assert res.status_code == 400
    assert "학습 기록" in res.json()["detail"]
