import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import yaml

from app.core.paths import LIBRARY_DB, PROCESSED_DIR, PROJECT_ROOT, WRITER_DIR

BASE_DIR = PROJECT_ROOT
DB_PATH = LIBRARY_DB

# 단일 사용자 앱의 그 한 명. 저장 계층 함수는 user_id에 기본값을 두지 않는다 —
# 기본값이 있으면 사용자를 깜빡 넘기지 않은 호출이 조용히 1번 사용자의 자료를 읽는다.
# 호출하는 쪽에서 이 상수를 명시적으로 넘긴다.
DEFAULT_USER_ID = 1
_WRITER_TITLE_KEY = {"dailynote": "topic"}

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

# 학습 기록 — 사용자가 **자기 말로** 설명한 것. 자료가 아니다.
# documents에 넣지 않는다: 들어가면 색인(dense·BM25)과 전문검색에 함께 실려, 다음에 같은
# 개념을 물었을 때 자기가 틀리게 말한 문장이 "자료 근거"로 인용된다. 런타임 필터가 아니라
# 저장 위치로 막는 이유는, documents를 읽는 쪽이 앞으로 더 생기기 때문이다(위키 컴파일 등)
# — 읽는 쪽마다 필터를 기억해야 하면 언젠가 한 곳이 잊는다. 기록의 집은 attempts다.
LEARNING_RECORD_DOC_TYPES = frozenset({"dailynote", "weeklynote"})


def _migrate(conn: sqlite3.Connection) -> int:
    """PRAGMA user_version + 번호순 SQL 파일. 이미 적용된 버전은 건너뛰므로 두 번 돌려도
    no-op이다. 마이그레이션 도입 전에 생긴 DB는 user_version이 0인데 001의 테이블을 이미
    갖고 있으므로, documents 존재를 보고 v1으로 스탬프만 하고 002부터 적용한다.

    파일 하나와 그 user_version 올림은 **한 트랜잭션**이다. 중간에 실패하면 전부 롤백되고
    버전도 안 올라가므로, 다시 돌리면 그 파일을 처음부터 다시 시도한다. 이게 없으면
    executescript가 statement를 트랜잭션 없이 흘려서 절반만 적용된 DB에 버전은 그대로
    남고, 재실행이 이미 적용된 ALTER TABLE에 걸려 영구히 막힌다."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == 0 and conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'documents'"
    ).fetchone():
        version = 1
        conn.execute("PRAGMA user_version = 1")

    for path in sorted(MIGRATIONS_DIR.glob("[0-9]*.sql")):
        target = int(path.name.split("_", 1)[0])
        if target <= version:
            continue
        # PRAGMA는 바인딩을 못 받는다. target은 파일명에서 int()로 뽑은 값이라 안전하다.
        script = f"BEGIN;\n{path.read_text(encoding='utf-8')}\nPRAGMA user_version = {target};\nCOMMIT;"
        try:
            conn.executescript(script)
        except sqlite3.Error:
            conn.rollback()  # 트랜잭션이 없으면 no-op
            raise
        version = target
    return version


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    # 백그라운드 작업과 요청 경로가 같은 DB에 동시에 쓴다 (설계 §4-4)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    _migrate(conn)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _rel(path: Path) -> str:
    return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()


def strip_frontmatter(text: str) -> str:
    if not text.startswith("---"):
        return text
    parts = text.split("---", 2)
    return parts[2].lstrip("\n") if len(parts) == 3 else text


def upsert_document(user_id: int, path: Path, *, source_type: str, doc_type: str, title: str) -> bool:
    # 호출부(writer.save_docs · sync_from_disk)마다 같은 분기를 두지 않고 여기 한 곳에서
    # 막는다 — 새 호출부가 생겨도 학습 기록이 검색 대상이 될 길이 없다.
    if doc_type in LEARNING_RECORD_DOC_TYPES:
        return False
    content = path.read_text(encoding="utf-8")
    content_hash = sha256(content.encode("utf-8")).hexdigest()
    source_path = _rel(path)
    now = datetime.now(timezone.utc).isoformat()

    with _connect() as conn:
        row = conn.execute(
            "SELECT content_hash, created_at FROM documents WHERE user_id = ? AND source_path = ?",
            (user_id, source_path),
        ).fetchone()
        if row and row["content_hash"] == content_hash:
            return False

        conn.execute(
            """
            INSERT INTO documents
                (user_id, source_path, title, source_type, doc_type, content_hash, char_count, created_at, updated_at, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            ON CONFLICT(source_path) DO UPDATE SET
                title = excluded.title,
                content_hash = excluded.content_hash,
                char_count = excluded.char_count,
                updated_at = excluded.updated_at,
                indexed_at = NULL
            """,
            (
                user_id, source_path, title, source_type, doc_type, content_hash, len(content),
                row["created_at"] if row else now, now,
            ),
        )
        conn.execute("DELETE FROM documents_fts WHERE source_path = ?", (source_path,))
        conn.execute(
            "INSERT INTO documents_fts (source_path, user_id, title, body) VALUES (?, ?, ?, ?)",
            (source_path, user_id, title, strip_frontmatter(content)),
        )
    return True


def list_documents(user_id: int, *, doc_type: str | None = None, tag: str | None = None) -> list[sqlite3.Row]:
    query = """
        SELECT d.*, (
            SELECT GROUP_CONCAT(t.name) FROM document_tags dt JOIN tags t ON t.id = dt.tag_id
            WHERE dt.source_path = d.source_path
        ) AS tags
        FROM documents d
    """
    conditions, params = ["d.user_id = ?"], [user_id]
    if tag:
        conditions.append("""
            d.source_path IN (
                SELECT dt.source_path FROM document_tags dt JOIN tags t ON t.id = dt.tag_id
                WHERE t.name = ?
            )
        """)
        params.append(tag)
    if doc_type:
        conditions.append("d.doc_type = ?")
        params.append(doc_type)
    query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY d.updated_at DESC"

    with _connect() as conn:
        return conn.execute(query, params).fetchall()


def pending_reindex(user_id: int) -> list[sqlite3.Row]:
    """내용 해시가 바뀌어(또는 아직 한 번도 색인되지 않아) 새 리비전이 필요한 자료."""
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM documents WHERE user_id = ? AND indexed_at IS NULL", (user_id,)
        ).fetchall()


def mark_indexed(user_id: int, source_path: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE documents SET indexed_at = ? WHERE user_id = ? AND source_path = ?",
            (datetime.now(timezone.utc).isoformat(), user_id, source_path),
        )


def get_document(user_id: int, source_path: str) -> sqlite3.Row | None:
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM documents WHERE user_id = ? AND source_path = ?", (user_id, source_path)
        ).fetchone()


def set_origin(user_id: int, source_path: str, *, origin_url: str | None, original_name: str,
               raw_path: str, raw_sha256: str) -> None:
    """앱에서 넣은 자료의 출처를 남긴다. upsert_document 뒤에 부른다."""
    with _connect() as conn:
        conn.execute(
            "UPDATE documents SET origin_url = ?, original_name = ?, raw_path = ?, raw_sha256 = ?"
            " WHERE user_id = ? AND source_path = ?",
            (origin_url, original_name, raw_path, raw_sha256, user_id, source_path),
        )


def find_by(user_id: int, column: str, value: str) -> sqlite3.Row | None:
    """origin_url · raw_sha256 · content_hash로 이미 있는 자료를 찾는다(중복 검사)."""
    if column not in ("origin_url", "raw_sha256", "content_hash"):
        raise ValueError(column)
    with _connect() as conn:
        return conn.execute(
            f"SELECT * FROM documents WHERE user_id = ? AND {column} = ? LIMIT 1", (user_id, value)
        ).fetchone()


def prune_missing(user_id: int) -> list[str]:
    stale = [
        row["source_path"] for row in list_documents(user_id)
        if not (BASE_DIR / row["source_path"]).exists()
    ]
    for source_path in stale:
        delete_document(user_id, source_path)
    return stale


def delete_document(user_id: int, source_path: str) -> None:
    with _connect() as conn:
        conn.execute(
            "DELETE FROM documents WHERE user_id = ? AND source_path = ?", (user_id, source_path)
        )
        conn.execute(
            "DELETE FROM documents_fts WHERE source_path = ? AND user_id = ?",
            (source_path, user_id),
        )


def fts_search(user_id: int, query: str, limit: int = 100) -> list[dict]:
    """trigram 매치를 관련도(rank)순으로, source_path/title을 반환한다. title까지 여기서
    바로 뽑는 이유: 매치 건마다 get_document()를 따로 부르면 _connect()가 매번 새 커넥션을
    여는 비용이 매치 수만큼 쌓여, 매치가 많은(흔한) 검색어에서는 그 비용이 이 함수로
    아끼려던 전수 스캔 비용을 넘어서 버린다(실측으로 확인). title은 이미 documents_fts
    컬럼에 있으니 조인 없이 한 번의 조회로 끝낸다."""
    literal = '"' + query.replace('"', '""') + '"'
    with _connect() as conn:
        rows = conn.execute(
            "SELECT source_path, title FROM documents_fts"
            " WHERE documents_fts MATCH ? AND user_id = ? ORDER BY rank LIMIT ?",
            (literal, user_id, limit),
        ).fetchall()
    return [{"source_path": r["source_path"], "title": r["title"]} for r in rows]


# 태그 세 함수는 source_path만 받는다. tags·document_tags에는 user_id가 없고, 호출하는
# 쪽이 먼저 get_document(user_id, ...)로 그 자료가 내 것인지 확인한 뒤에만 부른다.
def list_tags(source_path: str) -> list[str]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT t.name FROM tags t JOIN document_tags dt ON dt.tag_id = t.id
            WHERE dt.source_path = ? ORDER BY t.name
            """,
            (source_path,),
        ).fetchall()
    return [r["name"] for r in rows]


def all_tags() -> list[str]:
    with _connect() as conn:
        rows = conn.execute("SELECT name FROM tags ORDER BY name").fetchall()
    return [r["name"] for r in rows]


def add_tag(source_path: str, name: str) -> list[str]:
    with _connect() as conn:
        conn.execute("INSERT OR IGNORE INTO tags (name) VALUES (?)", (name,))
        conn.execute(
            "INSERT OR IGNORE INTO document_tags (source_path, tag_id) "
            "SELECT ?, id FROM tags WHERE name = ?",
            (source_path, name),
        )
    return list_tags(source_path)


def remove_tag(source_path: str, name: str) -> list[str]:
    with _connect() as conn:
        conn.execute(
            "DELETE FROM document_tags WHERE source_path = ? "
            "AND tag_id = (SELECT id FROM tags WHERE name = ?)",
            (source_path, name),
        )
        conn.execute(
            "DELETE FROM tags WHERE name = ? AND id NOT IN (SELECT tag_id FROM document_tags)",
            (name,),
        )
    return list_tags(source_path)


def _fallback_title(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped if len(stripped) <= 60 else f"{stripped[:60]}…"
    return path.stem


def _writer_title(path: Path, doc_type: str) -> str:
    try:
        raw = path.read_text(encoding="utf-8")
        _, frontmatter, _ = raw.split("---", 2)
        meta = yaml.safe_load(frontmatter)
        if not isinstance(meta, dict):
            raise ValueError("frontmatter가 dict가 아님")
    except (ValueError, yaml.YAMLError):
        return _fallback_title(path)

    if doc_type == "weeklynote":
        topics = meta.get("topics") or []
        return f"{meta.get('date', path.stem)} 주간노트" + (f" · {topics[0]}" if topics else "")
    if doc_type == "til":
        keywords = meta.get("keywords") or []
        if keywords:
            return keywords[0]
        what = str(meta.get("what", path.stem))
        return what if len(what) <= 60 else f"{what[:60]}…"
    key = _WRITER_TITLE_KEY.get(doc_type)
    value = str(meta.get(key, path.stem)) if key else path.stem
    return value if len(value) <= 60 else f"{value[:60]}…"


def _processed_title(stem: str) -> str:
    words = stem.replace("_", "-").split("-")
    return " ".join(w if w.isdigit() else w.capitalize() for w in words)


def sync_from_disk(user_id: int) -> dict:
    upserted = 0
    for doc_type_dir in sorted(p for p in WRITER_DIR.iterdir() if p.is_dir()) if WRITER_DIR.exists() else []:
        for path in sorted(doc_type_dir.glob("*.md")):
            upserted += upsert_document(
                user_id, path, source_type="writer", doc_type=doc_type_dir.name,
                title=_writer_title(path, doc_type_dir.name),
            )
    for path in sorted(PROCESSED_DIR.glob("**/*.md")) if PROCESSED_DIR.exists() else []:
        upserted += upsert_document(
            user_id, path, source_type="ingest", doc_type="processed", title=_processed_title(path.stem)
        )

    pruned = prune_missing(user_id)
    return {"upserted": upserted, "pruned": len(pruned)}
