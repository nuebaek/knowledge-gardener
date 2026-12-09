"""사용자별 색인 리비전 — dense(Chroma)와 BM25를 한 리비전으로 함께 만든다.

전에는 BM25를 서버 기동 때 한 번 만들고 Chroma는 따로 증분 갱신했다. 자료가 바뀌면
두 검색기가 서로 다른 코퍼스를 보게 되고, 같은 질문에 한쪽은 새 문단, 다른 쪽은 지워진
문단을 돌려줄 수 있었다. 리비전은 그 둘을 하나로 묶는 단위다.

한 리비전은 만들어진 뒤 바뀌지 않는다. 자료가 바뀌면 다음 리비전을 처음부터 만들고,
카탈로그와 맞는지 확인한 뒤에야 활성 포인터를 옮긴다. 확인에 실패하면 이전 리비전이
계속 활성이라 검색은 멈추지 않는다.
"""
import logging
from datetime import datetime, timezone

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core import catalog
from app.rag.chain import build_chroma_client, build_bm25, load_split_docs

logger = logging.getLogger(__name__)


def collection_name(user_id: int, rev: int) -> str:
    return f"u{user_id}_r{rev}"


class Revision:
    """활성 리비전 하나를 열어 둔 것. dense와 BM25가 같은 청크 집합을 본다."""

    def __init__(self, user_id: int, rev: int, vectorstore, docs: list):
        self.user_id = user_id
        self.rev = rev
        self.vectorstore = vectorstore
        self.docs = docs
        # 빈 코퍼스에 BM25Okapi를 만들면 평균 문서 길이 계산에서 0으로 나눈다
        self.bm25 = build_bm25(docs) if docs else None


_open_cache: dict[tuple[int, int], Revision] = {}


def active_revision(user_id: int) -> int | None:
    with catalog._connect() as conn:
        row = conn.execute(
            "SELECT rev FROM index_revisions WHERE user_id = ? AND is_active = 1", (user_id,)
        ).fetchone()
    return row["rev"] if row else None


def revision_status(user_id: int, rev: int) -> str | None:
    with catalog._connect() as conn:
        row = conn.execute(
            "SELECT status FROM index_revisions WHERE user_id = ? AND rev = ?", (user_id, rev)
        ).fetchone()
    return row["status"] if row else None


def _next_rev(user_id: int) -> int:
    with catalog._connect() as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(rev), 0) + 1 AS rev FROM index_revisions WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return row["rev"]


def _verify(user_id: int, rev: int, chunks: list) -> str | None:
    """새 리비전이 카탈로그와 맞는지 본다. 어긋나면 그 이유, 맞으면 None.

    자료 수 · 내용 해시 · 청크 수를 셋 다 본다. 청크 메타데이터의 해시까지 보는 이유:
    자료 수만 맞춰도 "파일이 바뀌는 중에 읽어서 옛 내용이 들어간" 경우를 못 잡는다.
    """
    rows = catalog.list_documents(user_id)
    expected = {(r["source_path"], r["content_hash"]) for r in rows}
    indexed = {(c.metadata.get("source"), c.metadata.get("content_hash")) for c in chunks}
    # 본문이 없어 청크가 0개인 자료는 색인에 안 남는다 — 카탈로그에만 있는 건 정상.
    unexpected = indexed - expected
    if unexpected:
        return f"카탈로그에 없는 (자료, 해시) {len(unexpected)}건이 색인에 있다"

    client = build_chroma_client()
    stored = client.get_collection(collection_name(user_id, rev)).count()
    if stored != len(chunks):
        return f"청크 수가 다르다: 색인 {stored} vs 만든 청크 {len(chunks)}"

    sources = {s for s, _ in indexed}
    missing = {r["source_path"] for r in rows if r["char_count"] > 0} - sources
    if missing:
        return f"색인에 빠진 자료 {len(missing)}건"
    return None


def build_revision(user_id: int, embeddings) -> int | None:
    """새 리비전을 만들고, 카탈로그와 맞으면 활성 포인터를 옮긴다. 활성 리비전 번호를 돌려준다.

    ponytail: 리비전은 통째로 다시 만든다(바뀐 자료만 갈아끼우지 않는다). 리비전이
    불변이어야 교체가 원자적이기 때문이고, 지금 코퍼스 크기에서는 전체 재임베딩이
    몇 초다. 자료가 수천 건으로 늘면 바뀐 자료만 이전 리비전에서 복사해 오는 쪽으로.
    """
    rev = _next_rev(user_id)
    now = datetime.now(timezone.utc).isoformat()
    with catalog._connect() as conn:
        conn.execute(
            "INSERT INTO index_revisions (user_id, rev, created_at, status, is_active)"
            " VALUES (?, ?, ?, 'building', 0)",
            (user_id, rev, now),
        )

    rows = catalog.list_documents(user_id)
    chunks = load_split_docs(rows)
    client = build_chroma_client()
    name = collection_name(user_id, rev)
    if name in {c.name for c in client.list_collections()}:
        client.delete_collection(name)
    client.create_collection(name)
    vectorstore = Chroma(client=client, collection_name=name, embedding_function=embeddings)
    if chunks:
        vectorstore.add_documents(chunks)

    problem = _verify(user_id, rev, chunks)
    if problem is not None:
        # 이전 리비전이 그대로 활성이다 — 검색은 멈추지 않고, 실패만 행에 남는다.
        with catalog._connect() as conn:
            conn.execute(
                "UPDATE index_revisions SET status = ?, doc_count = ?, chunk_count = ?"
                " WHERE user_id = ? AND rev = ?",
                (f"failed: {problem}", len(rows), len(chunks), user_id, rev),
            )
        client.delete_collection(name)
        logger.error("리비전 %s 검증 실패 — %s", name, problem)
        return active_revision(user_id)

    # 교체는 한 트랜잭션 — 두 UPDATE가 _connect()의 커밋 하나로 함께 반영된다.
    # 중간 상태(활성이 둘이거나 하나도 없는 순간)가 다른 요청에 보이지 않는다.
    with catalog._connect() as conn:
        conn.execute(
            "UPDATE index_revisions SET status = 'retired', is_active = 0"
            " WHERE user_id = ? AND is_active = 1",
            (user_id,),
        )
        conn.execute(
            "UPDATE index_revisions SET status = 'active', is_active = 1, doc_count = ?,"
            " chunk_count = ? WHERE user_id = ? AND rev = ?",
            (len(rows), len(chunks), user_id, rev),
        )
    for row in rows:
        catalog.mark_indexed(user_id, row["source_path"])
    logger.info("리비전 %s 활성화 — 자료 %d건, 청크 %d개", name, len(rows), len(chunks))
    _open_cache.pop((user_id, rev), None)
    return rev


def ensure_revision(user_id: int, embeddings) -> int | None:
    """활성 리비전이 없거나 바뀐 자료가 있으면 새로 만든다. 기동 때 부른다."""
    if active_revision(user_id) is None or catalog.pending_reindex(user_id):
        return build_revision(user_id, embeddings)
    return active_revision(user_id)


def open_active(user_id: int, embeddings) -> Revision | None:
    """그 사용자의 활성 리비전만 연다. 없으면 None.

    BM25는 Chroma 컬렉션에 저장된 청크를 그대로 읽어 만든다 — 디스크를 다시 쪼개면
    그 사이 파일이 바뀌었을 때 두 검색기가 또 갈라진다. 같은 컬렉션에서 읽으면
    "dense와 BM25가 같은 리비전"이 구조로 보장된다.
    """
    rev = active_revision(user_id)
    if rev is None:
        return None
    cached = _open_cache.get((user_id, rev))
    if cached is not None:
        return cached

    name = collection_name(user_id, rev)
    client = build_chroma_client()
    vectorstore = Chroma(client=client, collection_name=name, embedding_function=embeddings)
    stored = client.get_collection(name).get(include=["documents", "metadatas"])
    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored["documents"], stored["metadatas"])
    ]
    revision = Revision(user_id, rev, vectorstore, docs)
    _open_cache[(user_id, rev)] = revision
    return revision


def clear_cache() -> None:
    _open_cache.clear()
