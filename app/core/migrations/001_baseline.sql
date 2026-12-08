-- v1: catalog.py가 _SCHEMA로 직접 만들던 기존 스키마. 마이그레이션 도입 전에 생긴 DB는
-- 러너가 documents 테이블 존재를 보고 v1으로 스탬프하므로 이 파일을 다시 돌리지 않는다.
CREATE TABLE IF NOT EXISTS documents (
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

CREATE TABLE IF NOT EXISTS tags (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS document_tags (
    source_path TEXT NOT NULL REFERENCES documents(source_path) ON DELETE CASCADE,
    tag_id      INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    PRIMARY KEY (source_path, tag_id)
);

CREATE INDEX IF NOT EXISTS idx_documents_doc_type ON documents(doc_type);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    source_path UNINDEXED, title, body, tokenize='trigram'
);
