"""마이그레이션 러너 테스트 — 빈 DB · 마이그레이션 도입 전 DB · 멱등성 · 스키마 제약."""
import sqlite3

import pytest

from app.core import catalog

# 001 도입 전 catalog.py가 _SCHEMA로 직접 만들던 스키마 (user_id 없음)
PRE_MIGRATION_SCHEMA = """
CREATE TABLE documents (
    source_path  TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    source_type  TEXT NOT NULL,
    doc_type     TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    char_count   INTEGER NOT NULL,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    indexed_at   TEXT
);
CREATE TABLE tags (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE);
CREATE TABLE document_tags (
    source_path TEXT NOT NULL REFERENCES documents(source_path) ON DELETE CASCADE,
    tag_id      INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    PRIMARY KEY (source_path, tag_id)
);
CREATE INDEX idx_documents_doc_type ON documents(doc_type);
CREATE VIRTUAL TABLE documents_fts USING fts5(
    source_path UNINDEXED, title, body, tokenize='trigram'
);
"""

EXPECTED_TABLES = {
    "documents", "tags", "document_tags",
    "index_revisions", "topics", "sessions", "jobs",
    "attempts", "reviews", "concept_edges",
    "llm_calls", "node_spans", "eval_runs",
}

LATEST_VERSION = 2


def _tables(conn) -> set[str]:
    return {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }


def test_빈_DB_마이그레이션(catalog_db):
    """빈 DB에 전부 적용되고 user_version이 최신으로 올라간다."""
    with catalog._connect() as conn:
        assert EXPECTED_TABLES <= _tables(conn)
        assert conn.execute("PRAGMA user_version").fetchone()[0] == LATEST_VERSION
        # wiki_* 는 Phase 4b — 아직 없어야 한다
        assert not {t for t in _tables(conn) if t.startswith("wiki_")}


def test_WAL과_busy_timeout(catalog_db):
    with catalog._connect() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


def test_마이그레이션_도입_전_DB_업그레이드(catalog_db):
    """user_version=0 + 기존 스키마 + 행 몇 개 → 행이 살아남고 user_id가 채워진다."""
    conn = sqlite3.connect(catalog.DB_PATH)
    conn.executescript(PRE_MIGRATION_SCHEMA)
    conn.executemany(
        "INSERT INTO documents (source_path, title, source_type, doc_type, content_hash,"
        " char_count, created_at, updated_at) VALUES (?, ?, 'writer', 'til', 'h', 1, 'T', 'T')",
        [("a.md", "A"), ("b.md", "B")],
    )
    conn.commit()
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    conn.close()

    with catalog._connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == LATEST_VERSION
        rows = conn.execute("SELECT source_path, user_id FROM documents ORDER BY source_path").fetchall()
        assert [(r["source_path"], r["user_id"]) for r in rows] == [("a.md", 1), ("b.md", 1)]
        assert EXPECTED_TABLES <= _tables(conn)


def test_두_번_돌려도_no_op(catalog_db):
    with catalog._connect() as conn:
        first = _tables(conn), conn.execute("PRAGMA user_version").fetchone()[0]
    with catalog._connect() as conn:
        assert (_tables(conn), conn.execute("PRAGMA user_version").fetchone()[0]) == first
        # 세 번째 호출도 — ALTER TABLE이 다시 돌면 여기서 터진다
        assert catalog._migrate(conn) == LATEST_VERSION


def test_같은_thread_turn_중복_거부(catalog_db):
    """클라이언트 재시도로 기록이 두 번 쌓이는 걸 앱 코드가 아니라 스키마로 막는다."""
    sql = (
        "INSERT INTO attempts (user_id, thread_id, turn_id, rule_version, created_at)"
        " VALUES (1, 't1', 'turn1', 2, 'T')"
    )
    with catalog._connect() as conn:
        conn.execute(sql)
    with pytest.raises(sqlite3.IntegrityError):
        with catalog._connect() as conn:
            conn.execute(sql)


def test_attempts_accuracy_기본값_pending(catalog_db):
    with catalog._connect() as conn:
        conn.execute(
            "INSERT INTO attempts (user_id, thread_id, turn_id, rule_version, created_at)"
            " VALUES (1, 't2', 'turn1', 2, 'T')"
        )
        assert conn.execute("SELECT accuracy FROM attempts").fetchone()[0] == "pending"


def test_concept_edges_방향_없음(catalog_db):
    """src < dst가 아닌 행은 CHECK로 거부 — 같은 선이 두 방향으로 쌓이지 않는다."""
    with pytest.raises(sqlite3.IntegrityError):
        with catalog._connect() as conn:
            conn.execute(
                "INSERT INTO concept_edges (user_id, src_topic, dst_topic) VALUES (1, 9, 2)"
            )
    with catalog._connect() as conn:
        conn.execute("INSERT INTO concept_edges (user_id, src_topic, dst_topic) VALUES (1, 2, 9)")
        assert conn.execute("SELECT COUNT(*) FROM concept_edges").fetchone()[0] == 1
