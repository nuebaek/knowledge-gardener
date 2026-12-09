"""색인 리비전 — 사용자별 컬렉션 · 교체 · 검증 실패 시 이전 리비전 유지."""
import math

import pytest
from langchain_core.embeddings import Embeddings

from app.core import catalog, index
from app.rag import chain

USER = catalog.DEFAULT_USER_ID


class KeywordEmbeddings(Embeddings):
    """고정 어휘 가방 벡터. 모델을 내려받지 않고도 dense 검색이 실제로 단어에 반응한다."""

    VOCAB = ("쿠버네티스", "파드", "트랜잭션", "격리수준", "임베딩", "청크")

    def _vec(self, text: str) -> list[float]:
        counts = [float(text.count(term)) for term in self.VOCAB]
        norm = math.sqrt(sum(c * c for c in counts))
        # 어휘가 하나도 없는 문장도 같은 차원의 벡터여야 한다 — 마지막 칸을 상수로 채운다
        return [c / norm for c in counts] + [0.0] if norm else [0.0] * len(self.VOCAB) + [1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture
def library(catalog_db, monkeypatch):
    """카탈로그와 Chroma를 같은 tmp_path 밑으로 옮기고, 리비전 캐시를 테스트마다 비운다.

    chain.py는 PROJECT_ROOT를 자기 모듈 안에 따로 갖고 있어서(catalog.BASE_DIR와는 별개)
    이것도 같이 옮겨야 청크 경로가 카탈로그의 source_path와 맞는다."""
    monkeypatch.setattr(chain, "PROJECT_ROOT", catalog_db)
    monkeypatch.setattr(chain, "CHROMA_DIR", catalog_db / "chroma")
    index.clear_cache()
    yield catalog_db
    index.clear_cache()


def seed(base, user_id: int, rel: str, body: str) -> str:
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    catalog.upsert_document(user_id, path, source_type="writer", doc_type="til", title=rel)
    return rel


def embeddings() -> KeywordEmbeddings:
    return KeywordEmbeddings()


def sources(docs) -> set[str]:
    return {d.metadata["source"] for d in docs}


def test_리비전_하나가_dense와_BM25를_함께_담는다(library):
    seed(library, USER, "a.md", "# 쿠버네티스\n\n파드는 쿠버네티스의 배포 단위다.")
    rev = index.build_revision(USER, embeddings())

    assert rev == 1
    assert index.active_revision(USER) == 1
    assert index.revision_status(USER, 1) == "active"

    opened = index.open_active(USER, embeddings())
    assert opened.rev == 1
    assert opened.bm25 is not None
    # dense와 BM25가 같은 청크 집합을 본다 — 같은 컬렉션에서 읽어오므로
    assert len(opened.docs) == opened.vectorstore._collection.count()


def test_컬렉션_이름이_사용자와_리비전을_담는다(library):
    seed(library, USER, "a.md", "쿠버네티스 메모")
    index.build_revision(USER, embeddings())
    client = chain.build_chroma_client()
    assert index.collection_name(USER, 1) == "u1_r1"
    assert "u1_r1" in {c.name for c in client.list_collections()}


def test_자료가_바뀌면_다음_리비전으로_교체된다(library):
    path_rel = seed(library, USER, "a.md", "# 트랜잭션\n\n격리수준은 네 단계다.")
    index.build_revision(USER, embeddings())

    (library / path_rel).write_text("# 트랜잭션\n\n격리수준을 올리면 임베딩 비용이 아니라 잠금이 늘어난다.", encoding="utf-8")
    catalog.upsert_document(USER, library / path_rel, source_type="writer", doc_type="til", title="a")
    assert catalog.pending_reindex(USER)  # 내용 해시가 바뀌어 재색인 대상이 됐다

    assert index.ensure_revision(USER, embeddings()) == 2
    assert index.active_revision(USER) == 2
    assert index.revision_status(USER, 1) == "retired"
    assert not catalog.pending_reindex(USER)

    opened = index.open_active(USER, embeddings())
    assert any("잠금이 늘어난다" in d.page_content for d in opened.docs)


def test_바뀐_게_없으면_리비전을_다시_만들지_않는다(library):
    seed(library, USER, "a.md", "쿠버네티스 메모")
    index.ensure_revision(USER, embeddings())
    assert index.ensure_revision(USER, embeddings()) == 1  # 두 번째 호출은 그대로


def test_검증_실패하면_이전_리비전이_활성으로_남는다(library):
    """카탈로그에는 있는데 디스크에서 사라진 자료 — 색인이 카탈로그와 어긋난 상태."""
    seed(library, USER, "a.md", "# 트랜잭션\n\n격리수준 메모")
    index.build_revision(USER, embeddings())

    seed(library, USER, "b.md", "# 쿠버네티스\n\n파드 메모")
    (library / "b.md").unlink()  # 카탈로그 행은 남고 파일만 없다

    assert index.build_revision(USER, embeddings()) == 1  # 활성은 여전히 r1
    assert index.active_revision(USER) == 1
    assert index.revision_status(USER, 2).startswith("failed:")
    # 실패한 리비전의 컬렉션은 남겨두지 않는다
    assert "u1_r2" not in {c.name for c in chain.build_chroma_client().list_collections()}


def test_활성_리비전이_없으면_검색_결과도_없다(library):
    assert index.open_active(USER, embeddings()) is None
    assert chain.search_source_paths(USER, "쿠버네티스") == []


def test_자료가_없어도_리비전은_만들어진다(library):
    """빈 라이브러리에서 기동해도 검색 경로가 터지지 않아야 한다."""
    assert index.build_revision(USER, embeddings()) == 1
    opened = index.open_active(USER, embeddings())
    assert opened.docs == [] and opened.bm25 is None


def test_활성_리비전이_없어도_그래프가_만들어지고_인출은_빈다(library, monkeypatch):
    """자료가 없거나 첫 리비전이 검증에 걸린 사용자 — 기동이 터지면 안 된다.

    전에는 build_rag_graph가 활성 리비전이 없을 때 None.vectorstore를 읽어
    AttributeError로 죽었다. 그러면 그 사용자는 자료를 올릴 화면조차 못 본다.
    """
    from app.rag import graph as graph_module

    # 카탈로그에는 있는데 파일이 없는 자료 → 첫 리비전이 검증에 걸려 활성이 되지 못한다
    seed(library, USER, "a.md", "# 트랜잭션\n\n격리수준 메모")
    (library / "a.md").unlink()

    monkeypatch.setattr(graph_module, "build_embeddings", embeddings)
    monkeypatch.setattr(graph_module, "build_llm", lambda *a, **k: None)
    monkeypatch.setattr(graph_module, "build_reranker", lambda: None)

    made = {}
    original = graph_module.make_nodes

    def spy(*args, **kwargs):
        nodes = original(*args, **kwargs)
        made["retrieve"] = nodes[0]
        return nodes

    monkeypatch.setattr(graph_module, "make_nodes", spy)

    assert graph_module.build_rag_graph(USER) is not None
    assert index.active_revision(USER) is None
    assert made["retrieve"]({"question": "격리수준"}) == {"document": [], "doc_scores": []}
