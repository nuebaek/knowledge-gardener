"""앱에서 자료 넣기 — 파일 · 글 주소 · 중복 · 실패 · 삭제 · 재색인."""
import asyncio

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.corpus import router
from app.core import catalog, index, jobs, paths, safe_fetch
from app.rag import chain
from app.rag.nodes import make_nodes
from app.services import ingest_service
from tests.test_index_revisions import KeywordEmbeddings

USER = catalog.DEFAULT_USER_ID
BODY = "# 트랜잭션 격리수준\n\n" + "격리수준은 동시에 실행되는 트랜잭션이 서로의 변경을 얼마나 볼 수 있는지 정한다. " * 5


@pytest.fixture
def lib(isolated_corpus, monkeypatch):
    """파일 · 색인 · 큐가 전부 tmp 밑으로 간다. 네트워크는 공인 IP로 풀리는 것처럼 꾸민다."""
    monkeypatch.setattr(paths, "RAW_DIR", isolated_corpus / "data" / "raw")
    monkeypatch.setattr(paths, "PROCESSED_DIR", isolated_corpus / "data" / "processed")
    monkeypatch.setattr(chain, "PROJECT_ROOT", isolated_corpus)
    monkeypatch.setattr(chain, "CHROMA_DIR", isolated_corpus / "chroma")
    monkeypatch.setattr(safe_fetch.socket, "getaddrinfo", lambda host, *a, **k: [(0, 0, 0, "", ("93.184.216.34", 0))])
    index.clear_cache()
    return isolated_corpus


def _client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _jobs():
    with catalog._connect() as conn:
        return [tuple(r) for r in conn.execute("SELECT kind, status FROM jobs")]


def _files(lib):
    root = lib / "data"
    return sorted(p.relative_to(lib).as_posix() for p in root.rglob("*") if p.is_file()) if root.exists() else []


def _serve(monkeypatch, handler):
    monkeypatch.setattr(safe_fetch, "_transport", httpx.MockTransport(handler))


# ---- 파일 -------------------------------------------------------------------------

def test_md_파일을_넣으면_원본_변환본_출처가_남고_재색인이_예약된다(lib):
    res = ingest_service.add_file("메모.md", BODY.encode())
    assert res.duplicate is False and res.title == "트랜잭션 격리수준"

    row = catalog.get_document(USER, res.doc_id)
    assert row["original_name"] == "메모.md" and row["origin_url"] is None
    assert row["raw_path"].startswith("data/raw/uploads/") and row["indexed_at"] is None
    assert len(_files(lib)) == 2
    assert _jobs() == [("reindex", "queued")]


def test_같은_파일을_또_넣으면_새로_만들지_않는다(lib):
    first = ingest_service.add_file("a.md", BODY.encode())
    again = ingest_service.add_file("복사본.md", BODY.encode())
    assert again.duplicate and again.doc_id == first.doc_id
    assert len(_files(lib)) == 2


def test_이름이_같고_내용이_다른_파일은_부딪히지_않는다(lib):
    a = ingest_service.add_file("a.md", BODY.encode())
    b = ingest_service.add_file("a.txt", (BODY + "다른 내용입니다. " * 20).encode())
    assert a.doc_id != b.doc_id


@pytest.mark.parametrize("name,data,reason", [
    ("a.exe", b"x" * 200, "pdf, md"),
    ("a.pdf", b"not a pdf" * 50, "PDF 파일이 아니에요"),
    ("a.docx", b"not zip" * 50, "docx 파일이 아니에요"),
    ("a.md", b"\x00\x01" * 200, "글자로 된 파일이 아니에요"),
    ("a.md", "짧다".encode(), "거의 없어요"),
    ("a.pdf", b"%PDF-1.4 broken", ""),  # 변환 실패든 글자 없음이든 422
])
def test_넣을_수_없는_파일은_사유와_함께_거부되고_흔적이_없다(lib, name, data, reason):
    with pytest.raises(Exception) as err:
        ingest_service.add_file(name, data)
    assert err.value.status_code == 422 and reason in err.value.detail
    assert _files(lib) == [] and _jobs() == []


def test_20MB를_넘으면_거부된다(lib):
    with pytest.raises(Exception) as err:
        ingest_service.add_file("a.md", b"a" * (ingest_service.MAX_FILE_BYTES + 1))
    assert "20MB" in err.value.detail


# ---- 글 주소 ----------------------------------------------------------------------

PARAS = [
    "격리수준은 트랜잭션이 서로의 변경을 얼마나 볼 수 있는지 정하는 설정이다. 격리가 약할수록 빠르지만 읽기 이상 현상이 생긴다.",
    "READ COMMITTED는 커밋된 데이터만 읽게 해서 더티 리드를 막는다. 같은 행을 두 번 읽을 때 값이 달라질 수 있다는 점은 남는다.",
    "REPEATABLE READ는 한 트랜잭션 안에서 같은 행을 다시 읽어도 같은 값을 보장한다. 새로 끼어드는 행(팬텀)은 구현마다 다르다.",
    "SERIALIZABLE은 트랜잭션을 한 줄로 세운 것처럼 동작하게 한다. 가장 안전하지만 동시 처리량이 가장 크게 떨어진다.",
]
HTML = ("<html><head><title>격리수준 정리</title></head><body><nav>홈 | 글목록 | 소개</nav><article><h1>격리수준 정리</h1>"
        + "".join(f"<p>{p}</p>" for p in PARAS)
        + "</article><footer>구독하기 | 댓글 남기기 | 저작권 안내</footer></body></html>")


def test_글_주소를_넣으면_본문이_자료가_되고_출처_주소가_남는다(lib, monkeypatch):
    _serve(monkeypatch, lambda req: httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=HTML))
    res = ingest_service.add_url("https://blog.example.com/post/1?utm_source=x#top")
    row = catalog.get_document(USER, res.doc_id)
    assert res.title == "격리수준 정리"
    assert row["origin_url"] == "https://blog.example.com/post/1"
    saved = (lib / res.doc_id).read_text(encoding="utf-8")
    assert "읽기 이상 현상" in saved
    assert "글목록" not in saved and "구독하기" not in saved  # 메뉴와 푸터는 자료가 아니다


def test_같은_글을_다른_꼴의_주소로_또_넣으면_중복이다(lib, monkeypatch):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, headers={"content-type": "text/html"}, text=HTML)

    _serve(monkeypatch, handler)
    first = ingest_service.add_url("https://Blog.example.com/post/1/")
    again = ingest_service.add_url("https://blog.example.com/post/1?utm_campaign=a")
    assert again.duplicate and again.doc_id == first.doc_id and len(calls) == 1


@pytest.mark.parametrize("url", ["ftp://a.com/x", "file:///etc/passwd", "http:///nohost"])
def test_http가_아닌_주소는_거부된다(lib, url):
    with pytest.raises(Exception) as err:
        ingest_service.add_url(url)
    assert err.value.status_code == 422


def test_내부_주소는_거부된다(lib, monkeypatch):
    monkeypatch.setattr(safe_fetch.socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("127.0.0.1", 0))])
    with pytest.raises(Exception) as err:
        ingest_service.add_url("http://localhost:8000/documents")
    assert "내부 주소" in err.value.detail


def test_공인_주소가_내부_주소로_넘기면_거부된다(lib, monkeypatch):
    """리다이렉트도 매번 같은 검사를 받는다."""
    resolved = {"good.example.com": "93.184.216.34", "evil.internal": "10.0.0.5"}
    monkeypatch.setattr(safe_fetch.socket, "getaddrinfo",
                        lambda host, *a, **k: [(0, 0, 0, "", (resolved[host], 0))])
    _serve(monkeypatch, lambda req: httpx.Response(302, headers={"location": "http://evil.internal/x"}))
    with pytest.raises(Exception) as err:
        ingest_service.add_url("https://good.example.com/a")
    assert "내부 주소" in err.value.detail and _files(lib) == []


def test_리다이렉트가_끝나지_않으면_멈춘다(lib, monkeypatch):
    _serve(monkeypatch, lambda req: httpx.Response(302, headers={"location": "https://a.example.com/loop"}))
    with pytest.raises(Exception) as err:
        ingest_service.add_url("https://a.example.com/loop")
    assert "넘어가요" in err.value.detail


def test_웹문서가_아니거나_너무_크면_거부된다(lib, monkeypatch):
    _serve(monkeypatch, lambda req: httpx.Response(200, headers={"content-type": "image/png"}, content=b"x"))
    with pytest.raises(Exception) as err:
        ingest_service.add_url("https://a.example.com/img")
    assert "웹 문서나 PDF" in err.value.detail

    monkeypatch.setattr(safe_fetch, "MAX_BYTES", 100)
    _serve(monkeypatch, lambda req: httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 500))
    with pytest.raises(Exception) as err:
        ingest_service.add_url("https://a.example.com/big")
    assert "너무 커요" in err.value.detail


def test_본문이_비어_있는_글은_등록하지_않는다(lib, monkeypatch):
    shell = "<html><head><title>앱</title></head><body><div id='root'></div><script>render()</script></body></html>"
    _serve(monkeypatch, lambda req: httpx.Response(200, headers={"content-type": "text/html"}, text=shell))
    with pytest.raises(Exception) as err:
        ingest_service.add_url("https://spa.example.com/post")
    assert err.value.status_code == 422 and _files(lib) == [] and _jobs() == []


# ---- 삭제 -------------------------------------------------------------------------

def test_넣은_자료를_지우면_원본_변환본_행이_없어지고_재색인이_예약된다(lib):
    res = ingest_service.add_file("a.md", BODY.encode())
    with catalog._connect() as conn:
        conn.execute("DELETE FROM jobs")
    ingest_service.delete(res.doc_id)
    assert _files(lib) == [] and catalog.get_document(USER, res.doc_id) is None
    assert _jobs() == [("reindex", "queued")]


def test_손으로_둔_자료는_지울_수_없다(lib):
    path = lib / "data" / "processed" / "hand.md"
    path.parent.mkdir(parents=True)
    path.write_text(BODY, encoding="utf-8")
    catalog.upsert_document(USER, path, source_type="ingest", doc_type="processed", title="손")
    with pytest.raises(Exception) as err:
        ingest_service.delete("data/processed/hand.md")
    assert err.value.status_code == 400 and path.exists()


# ---- 라우트 -----------------------------------------------------------------------

def test_라우트_업로드_목록_삭제(lib):
    client = _client()
    res = client.post("/documents/upload", files={"file": ("메모.md", BODY.encode(), "text/markdown")})
    assert res.status_code == 200
    doc_id = res.json()["doc_id"]

    listed = {d["id"]: d for d in client.get("/documents").json()}[doc_id]
    assert listed["uploaded"] is True and listed["indexed"] is False and listed["original_name"] == "메모.md"

    assert client.post("/documents/upload", files={"file": ("x.exe", b"x", "")}).status_code == 422
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get(f"/documents/{doc_id}").status_code == 404


def test_문서_삭제_라우트가_태그_삭제_라우트를_가리지_않는다(lib):
    client = _client()
    doc_id = client.post("/documents/upload", files={"file": ("a.md", BODY.encode(), "")}).json()["doc_id"]
    client.post(f"/documents/{doc_id}/tags", json={"name": "t"})
    assert client.delete(f"/documents/{doc_id}/tags/t").json() == []
    assert client.get(f"/documents/{doc_id}").status_code == 200  # 문서는 그대로


def test_라우트_글_주소(lib, monkeypatch):
    _serve(monkeypatch, lambda req: httpx.Response(200, headers={"content-type": "text/html"}, text=HTML))
    res = _client().post("/documents/url", json={"url": "https://blog.example.com/p"})
    assert res.status_code == 200 and res.json()["title"] == "격리수준 정리"


# ---- 재색인 · 질의응답이 새 색인을 읽는다 --------------------------------------------

def _run_reindex(monkeypatch):
    monkeypatch.setattr(chain, "build_embeddings", lambda *a, **k: KeywordEmbeddings())
    assert asyncio.run(jobs.run_once()) is True


def test_재색인_작업이_돌면_새_자료가_활성_색인에_들어가고_색인됨으로_바뀐다(lib, monkeypatch):
    res = ingest_service.add_file("a.md", BODY.encode())
    _run_reindex(monkeypatch)
    assert catalog.get_document(USER, res.doc_id)["indexed_at"] is not None
    opened = index.open_active(USER, KeywordEmbeddings())
    assert any("격리수준" in d.page_content for d in opened.docs)
    assert _jobs() == [("reindex", "succeeded")]


def test_재색인_중에_자료가_또_바뀌면_한_번_더_돈다(lib, monkeypatch):
    ingest_service.add_file("a.md", BODY.encode())
    builds = []
    real = index.build_revision

    def spy(user_id, embeddings):
        builds.append(1)
        if len(builds) == 1:  # 첫 색인이 도는 중에 사용자가 두 번째 자료를 넣는다
            ingest_service.add_file("b.md", (BODY + "파드는 쿠버네티스의 단위다. " * 20).encode())
        return real(user_id, embeddings)

    monkeypatch.setattr(index, "build_revision", spy)
    _run_reindex(monkeypatch)
    assert len(builds) == 2 and catalog.pending_reindex(USER) == []


def test_물러난_리비전은_바로_앞_것만_남긴다(lib):
    ingest_service.add_file("a.md", BODY.encode())
    emb = KeywordEmbeddings()
    for _ in range(4):
        index.build_revision(USER, emb)
    names = sorted(c.name for c in chain.build_chroma_client().list_collections())
    assert names == ["u1_r3", "u1_r4"]


def test_질의응답은_호출마다_그_시점의_활성_색인을_읽는다(lib):
    """자료를 넣어 새 리비전이 활성이 돼도 그래프를 다시 만들지 않고 새 자료가 검색된다."""
    emb = KeywordEmbeddings()
    ingest_service.add_file("a.md", BODY.encode())
    index.build_revision(USER, emb)
    retrieve, *_ = make_nodes(None, None, None, None, get_revision=lambda: index.open_active(USER, emb))
    before = retrieve({"question": "파드"})

    ingest_service.add_file("b.md", ("# 파드\n\n" + "파드는 쿠버네티스에서 배포하는 가장 작은 단위다. " * 8).encode())
    index.build_revision(USER, emb)
    after = retrieve({"question": "파드"})
    assert not any("파드" in d.page_content for d in before["document"])
    assert any("파드" in d.page_content for d in after["document"])


# ---- 재색인 비용: 바뀌지 않은 청크는 다시 임베딩하지 않는다 -----------------------------

class CountingEmbeddings(KeywordEmbeddings):
    def __init__(self, model_name="fake-v1"):
        self.model_name = model_name
        self.embedded: list[str] = []

    def embed_documents(self, texts):
        self.embedded += texts
        return super().embed_documents(texts)


def test_재색인은_새_청크만_임베딩하고_검색은_그대로_된다(lib):
    ingest_service.add_file("a.md", BODY.encode())
    first = CountingEmbeddings()
    index.build_revision(USER, first)
    assert first.embedded  # 첫 색인은 전부 임베딩

    ingest_service.add_file("b.md", ("# 파드\n\n" + "파드는 쿠버네티스에서 배포하는 가장 작은 단위다. " * 8).encode())
    second = CountingEmbeddings()
    index.build_revision(USER, second)
    assert len(second.embedded) == 1 and "파드" in second.embedded[0]  # b.md의 청크 하나뿐

    opened = index.open_active(USER, KeywordEmbeddings())
    assert {d.metadata["source"] for d in opened.docs} == {r["source_path"] for r in catalog.list_documents(USER)}
    hits = opened.vectorstore.similarity_search("파드", k=1)
    assert "파드" in hits[0].page_content


def test_임베딩_모델이_바뀌면_이전_벡터를_재사용하지_않는다(lib):
    ingest_service.add_file("a.md", BODY.encode())
    index.build_revision(USER, CountingEmbeddings("fake-v1"))
    other = CountingEmbeddings("fake-v2")
    index.build_revision(USER, other)
    assert other.embedded  # 다른 모델의 벡터를 섞으면 거리가 의미 없어진다


def test_색인을_만드는_중에_자료가_들어와도_그_리비전이_실패로_남지_않는다(lib, monkeypatch):
    ingest_service.add_file("a.md", BODY.encode())
    original = chain.load_split_docs

    def slow(rows):
        chunks = original(rows)
        ingest_service.add_file("b.md", (BODY + "끼어든 자료입니다. " * 30).encode())  # 목록을 읽은 뒤에 도착
        return chunks

    monkeypatch.setattr(index, "load_split_docs", slow)
    assert index.build_revision(USER, KeywordEmbeddings()) == 1
    with catalog._connect() as conn:
        assert conn.execute("SELECT status FROM index_revisions WHERE rev = 1").fetchone()[0] == "active"
    assert len(catalog.pending_reindex(USER)) == 1  # 끼어든 자료는 다음 재색인 몫
