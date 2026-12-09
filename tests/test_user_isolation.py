"""사용자 격리 — A의 질문이 B의 청크를 단 하나도 인용하지 않는다.

dense(Chroma) · BM25 · 전문 검색(documents_fts) 세 경로를 모두 확인한다. 한 경로만
막아도 다른 경로로 남의 노트가 새면 격리가 아니기 때문이다.
"""
from app.core import catalog, index
from app.rag import chain
from app.rag.chain import bm25_search
from tests.test_index_revisions import KeywordEmbeddings, embeddings, library, seed, sources  # noqa: F401

USER_A = 1
USER_B = 2

# 노트를 섹션 여러 개로 쓰는 이유: BM25(Okapi)는 어떤 단어가 코퍼스의 모든 문서에 있으면
# IDF가 0 이하로 떨어져 점수가 0이 된다. 청크가 한두 개뿐인 코퍼스에서는 무슨 단어로 찾아도
# 결과가 비어서, 격리가 되는지 안 되는지를 BM25로는 가를 수 없다.
A_NOTE = """# 트랜잭션

## 격리수준
격리수준을 올리면 잠금 범위가 넓어진다.

## 커밋
커밋은 변경을 확정한다.

## 롤백
롤백은 변경을 되돌린다.
"""

B_NOTE = """# 쿠버네티스

## 파드
파드는 쿠버네티스의 배포 단위다.

## 컨트롤러
컨트롤러는 죽은 것을 다시 만든다.

## 서비스
서비스는 접근 지점을 하나로 묶는다.
"""


def _two_users(base):
    seed(base, USER_A, "a/transaction.md", A_NOTE)
    seed(base, USER_B, "b/kubernetes.md", B_NOTE)
    index.build_revision(USER_A, embeddings())
    index.build_revision(USER_B, embeddings())


def test_사용자마다_자기_리비전을_갖는다(library):
    _two_users(library)
    assert index.active_revision(USER_A) == 1
    assert index.active_revision(USER_B) == 1
    names = {c.name for c in chain.build_chroma_client().list_collections()}
    assert {"u1_r1", "u2_r1"} <= names


def test_dense는_남의_청크를_돌려주지_않는다(library):
    _two_users(library)
    opened = index.open_active(USER_A, embeddings())

    # B의 노트에만 있는 단어로 물어도 A의 리비전에서는 B의 청크가 0건이다
    hits = opened.vectorstore.similarity_search("쿠버네티스 파드", k=10)
    assert sources(hits) == {"a/transaction.md"}
    assert all("파드" not in d.page_content for d in hits)


def test_BM25도_남의_청크를_돌려주지_않는다(library):
    _two_users(library)
    opened = index.open_active(USER_A, embeddings())

    hits = bm25_search(opened.bm25, opened.docs, "쿠버네티스 파드", k=10)
    assert hits == []  # A의 코퍼스에는 그 단어가 아예 없다

    own = bm25_search(opened.bm25, opened.docs, "격리수준", k=10)
    assert sources(own) == {"a/transaction.md"}


def test_전문_검색도_자기_자료만_본다(library):
    _two_users(library)
    assert catalog.fts_search(USER_A, "쿠버네티스") == []
    assert [h["source_path"] for h in catalog.fts_search(USER_B, "쿠버네티스")] == ["b/kubernetes.md"]
    assert [h["source_path"] for h in catalog.fts_search(USER_A, "격리수준")] == ["a/transaction.md"]


def test_카탈로그_목록도_자기_자료만_본다(library):
    _two_users(library)
    assert {r["source_path"] for r in catalog.list_documents(USER_A)} == {"a/transaction.md"}
    assert catalog.get_document(USER_A, "b/kubernetes.md") is None


def test_B의_리비전이_새로_만들어져도_A의_검색은_그대로다(library):
    """재색인이 다른 사용자의 활성 포인터를 건드리지 않는다."""
    _two_users(library)
    before = index.active_revision(USER_A)

    (library / "b/kubernetes.md").write_text(
        B_NOTE + "\n## 컨테이너\n파드 하나에 컨테이너 여러 개가 들어간다.\n", encoding="utf-8")
    catalog.upsert_document(USER_B, library / "b/kubernetes.md", source_type="writer",
                            doc_type="til", title="b")
    assert index.ensure_revision(USER_B, embeddings()) == 2

    assert index.active_revision(USER_A) == before
    opened = index.open_active(USER_A, embeddings())
    assert sources(opened.docs) == {"a/transaction.md"}


def test_dense와_BM25가_같은_리비전을_본다(library):
    """자료를 더한 뒤 두 검색기가 같은 리비전의 결과를 돌려준다 — 전에는 BM25만 옛 코퍼스였다."""
    seed(library, USER_A, "a/transaction.md", A_NOTE)
    index.build_revision(USER_A, embeddings())

    seed(library, USER_A, "a/embedding.md",
         "# 임베딩\n\n## 청크\n청크 하나가 임베딩 하나가 된다.\n\n## 크기\n청크 크기가 품질을 가른다.\n")
    assert index.ensure_revision(USER_A, embeddings()) == 2

    opened = index.open_active(USER_A, embeddings())
    # BM25는 dense 컬렉션에 들어간 청크를 그대로 읽으므로 두 집합이 같다
    stored = opened.vectorstore._collection.get(include=["metadatas"])
    assert sources(opened.docs) == {m["source"] for m in stored["metadatas"]}
    assert sources(opened.docs) == {"a/transaction.md", "a/embedding.md"}

    # 새로 더한 자료가 양쪽에서 다 찾힌다
    assert sources(bm25_search(opened.bm25, opened.docs, "청크 임베딩", k=5)) == {"a/embedding.md"}
    assert "a/embedding.md" in sources(opened.vectorstore.similarity_search("임베딩 청크", k=5))
