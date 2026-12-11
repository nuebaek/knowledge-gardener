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

LATEST_VERSION = 7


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


def test_documents_fts에_user_id가_있다(catalog_db):
    """003이 FTS 테이블을 user_id 있는 것으로 갈아끼운다 — ALTER로는 못 넣는 컬럼."""
    with catalog._connect() as conn:
        columns = {r[1] for r in conn.execute("PRAGMA table_info(documents_fts)")}
        assert {"source_path", "user_id", "title", "body"} <= columns


def test_마이그레이션_도입_전_DB_업그레이드(catalog_db):
    """user_version=0 + 기존 스키마 + 행 몇 개 → 행이 살아남고 user_id가 채워진다."""
    conn = sqlite3.connect(catalog.DB_PATH)
    conn.executescript(PRE_MIGRATION_SCHEMA)
    conn.executemany(
        "INSERT INTO documents (source_path, title, source_type, doc_type, content_hash,"
        " char_count, created_at, updated_at) VALUES (?, ?, 'writer', 'til', 'h', 1, 'T', 'T')",
        [("a.md", "A"), ("b.md", "B")],
    )
    conn.executemany(
        "INSERT INTO documents_fts (source_path, title, body) VALUES (?, ?, ?)",
        [("a.md", "A", "본문 에이"), ("b.md", "B", "본문 비")],
    )
    conn.commit()
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    conn.close()

    with catalog._connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == LATEST_VERSION
        rows = conn.execute("SELECT source_path, user_id FROM documents ORDER BY source_path").fetchall()
        assert [(r["source_path"], r["user_id"]) for r in rows] == [("a.md", 1), ("b.md", 1)]
        assert EXPECTED_TABLES <= _tables(conn)
        # 003은 FTS 테이블을 새로 만들어 행을 옮긴다 — 본문이 날아가면 전문 검색이 조용히 빈다
        fts = conn.execute(
            "SELECT source_path, user_id, body FROM documents_fts ORDER BY source_path"
        ).fetchall()
        assert [(r["source_path"], r["user_id"], r["body"]) for r in fts] == [
            ("a.md", 1, "본문 에이"), ("b.md", 1, "본문 비")
        ]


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


def test_attempts_topic_label_열이_있다(catalog_db):
    """004 — 재판정이 judge 프롬프트에 넣을 주제 문자열. topics 정규화 전까지의 유일한 기록."""
    with catalog._connect() as conn:
        conn.execute(
            "INSERT INTO attempts (user_id, thread_id, turn_id, rule_version, created_at,"
            " topic_label) VALUES (1, 't3', 'turn1', 2, 'T', 'LoRA')"
        )
        assert conn.execute("SELECT topic_label FROM attempts").fetchone()[0] == "LoRA"


def test_attempts_accuracy_기본값_pending(catalog_db):
    with catalog._connect() as conn:
        conn.execute(
            "INSERT INTO attempts (user_id, thread_id, turn_id, rule_version, created_at)"
            " VALUES (1, 't2', 'turn1', 2, 'T')"
        )
        assert conn.execute("SELECT accuracy FROM attempts").fetchone()[0] == "pending"


def test_005는_이미_등록된_학습_기록을_걷어낸다(catalog_db):
    """005 이전에 돌던 서버가 등록해 둔 데일리노트 행 — 색인 · 전문검색 · 태그에서 함께 빠진다."""
    conn = sqlite3.connect(catalog.DB_PATH)
    conn.executescript(PRE_MIGRATION_SCHEMA)
    conn.executemany(
        "INSERT INTO documents (source_path, title, source_type, doc_type, content_hash,"
        " char_count, created_at, updated_at) VALUES (?, ?, 'writer', ?, 'h', 1, 'T', 'T')",
        [("data/writer/dailynote/2026-12-09-a.md", "A", "dailynote"),
         ("data/writer/weeklynote/2026-12-07.md", "W", "weeklynote"),
         ("data/processed/cs231n.md", "C", "processed")],
    )
    conn.executemany(
        "INSERT INTO documents_fts (source_path, title, body) VALUES (?, ?, '틀린 설명')",
        [("data/writer/dailynote/2026-12-09-a.md", "A"), ("data/processed/cs231n.md", "C")],
    )
    conn.execute("INSERT INTO tags (name) VALUES ('딥러닝')")
    conn.execute(
        "INSERT INTO document_tags (source_path, tag_id) VALUES"
        " ('data/writer/dailynote/2026-12-09-a.md', 1)"
    )
    conn.commit()
    conn.close()

    with catalog._connect() as conn:
        assert [r["doc_type"] for r in conn.execute("SELECT doc_type FROM documents")] == ["processed"]
        assert [r["source_path"] for r in conn.execute("SELECT source_path FROM documents_fts")] \
            == ["data/processed/cs231n.md"]
        assert conn.execute("SELECT COUNT(*) FROM document_tags").fetchone()[0] == 0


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


def test_실패한_마이그레이션은_전부_롤백(catalog_db, tmp_path, monkeypatch):
    """파일 하나가 중간에 깨지면 그 파일의 변경과 user_version 올림이 함께 롤백된다.

    롤백이 없으면 half_applied만 남고 버전은 그대로여서, 재실행이 '이미 있는 테이블'에
    걸려 영구히 막힌다. 여기서는 001까지만 적용된 상태가 그대로 유지돼야 한다.
    """
    fake = tmp_path / "migrations"
    fake.mkdir()
    (fake / "001_baseline.sql").write_text(
        (catalog.MIGRATIONS_DIR / "001_baseline.sql").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (fake / "002_broken.sql").write_text(
        "CREATE TABLE half_applied (x INTEGER);\n"
        "ALTER TABLE 존재하지_않는_테이블 ADD COLUMN y INTEGER;\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(catalog, "MIGRATIONS_DIR", fake)

    with pytest.raises(sqlite3.Error):
        with catalog._connect():
            pass

    # 러너를 빼고 직접 열어서 확인 — _connect()는 다시 마이그레이션을 시도한다
    conn = sqlite3.connect(catalog.DB_PATH)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert "half_applied" not in tables
        assert "documents" in tables  # 001은 살아 있다
    finally:
        conn.close()

    # 깨진 파일을 고치면 그 자리에서 다시 적용된다 (ALTER가 중복 실행되지 않았으므로)
    (fake / "002_broken.sql").write_text("CREATE TABLE 나중에_고침 (x INTEGER);\n", encoding="utf-8")
    with catalog._connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        assert "나중에_고침" in _tables(conn)
