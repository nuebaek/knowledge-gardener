-- v2: 설계 §4-4 스키마. wiki_* 는 Phase 4b에서 들어온다.
-- 콘텐츠 테이블은 전부 user_id를 가진다. 기존 행은 기본 로컬 사용자(1)로 채워진다.

ALTER TABLE documents ADD COLUMN user_id INTEGER NOT NULL DEFAULT 1;
CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_user_source ON documents(user_id, source_path);

-- 색인 리비전. Chroma 컬렉션 u<user>_r<rev>, BM25도 같은 단위
CREATE TABLE index_revisions (
    user_id     INTEGER NOT NULL,
    rev         INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    doc_count   INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL,
    is_active   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, rev)
);

-- 주제 정규화의 단일 지점
CREATE TABLE topics (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id   INTEGER NOT NULL,
    label     TEXT NOT NULL,
    norm_key  TEXT NOT NULL,
    wiki_slug TEXT,
    embedding BLOB,
    UNIQUE (user_id, norm_key)
);

-- 세션 단위 리포트 · 재개
CREATE TABLE sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL,
    thread_id   TEXT NOT NULL UNIQUE,
    status      TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    finished_at TEXT
);

-- 백그라운드 작업 큐. dedup_key로 같은 작업 두 번 돌지 않게 막는다
CREATE TABLE jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL,
    kind         TEXT NOT NULL,
    payload_json TEXT,
    dedup_key    TEXT UNIQUE,
    priority     INTEGER NOT NULL DEFAULT 0,
    status       TEXT NOT NULL DEFAULT 'queued'
                 CHECK (status IN ('queued', 'processing', 'succeeded', 'failed')),
    attempts     INTEGER NOT NULL DEFAULT 0,
    last_error   TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE INDEX idx_jobs_user_priority ON jobs(user_id, priority);

-- 모든 인출 시도의 원장. 지표의 유일한 출처. append-only
CREATE TABLE attempts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL,
    topic_id      INTEGER,
    thread_id     TEXT NOT NULL,
    turn_id       TEXT NOT NULL,
    question_text TEXT,
    required_dims TEXT,
    hinted        INTEGER NOT NULL DEFAULT 0,
    wording       TEXT,
    rubric_json   TEXT,
    verdict       TEXT,
    passed        INTEGER,
    weak_dims     TEXT,
    rule_version  INTEGER NOT NULL,
    next_question TEXT,
    accuracy      TEXT NOT NULL DEFAULT 'pending'
                  CHECK (accuracy IN ('pending', 'match', 'mismatch', 'n/a')),
    prompt_hash   TEXT,
    model         TEXT,
    created_at    TEXT NOT NULL,
    UNIQUE (thread_id, turn_id)
);

-- 복습 큐: 현재 상태만
CREATE TABLE reviews (
    user_id      INTEGER NOT NULL,
    topic_id     INTEGER NOT NULL,
    due_at       TEXT NOT NULL,
    interval_idx INTEGER NOT NULL DEFAULT 0,
    streak       INTEGER NOT NULL DEFAULT 0,
    fail_count   INTEGER NOT NULL DEFAULT 0,
    state        TEXT NOT NULL DEFAULT 'active'
                 CHECK (state IN ('active', 'awaiting_check', 'hold')),
    hold_reason  TEXT CHECK (hold_reason IS NULL OR hold_reason IN ('mismatch', 'fail_limit')),
    PRIMARY KEY (user_id, topic_id)
);
CREATE INDEX idx_reviews_due ON reviews(user_id, due_at);

-- 설명 지도의 선. 방향 없음 — src_topic < dst_topic로만 저장
CREATE TABLE concept_edges (
    user_id    INTEGER NOT NULL,
    src_topic  INTEGER NOT NULL,
    dst_topic  INTEGER NOT NULL,
    attempt_id INTEGER,
    evidence   TEXT,
    PRIMARY KEY (user_id, src_topic, dst_topic),
    CHECK (src_topic < dst_topic)
);

-- 관측
CREATE TABLE llm_calls (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id         TEXT,
    node              TEXT,
    profile           TEXT,
    provider          TEXT,
    model             TEXT,
    quant             TEXT,
    latency_ms        INTEGER,
    ttft_ms           INTEGER,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    fallback_from     TEXT,
    error_kind        TEXT,
    schema_ok         INTEGER,
    prompt_hash       TEXT,
    created_at        TEXT NOT NULL
);

CREATE TABLE node_spans (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id  TEXT,
    turn_id    TEXT,
    node       TEXT,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);

-- 평가 이력
CREATE TABLE eval_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    suite        TEXT NOT NULL,
    git_sha      TEXT,
    prompt_hash  TEXT,
    model        TEXT,
    quant        TEXT,
    rule_version INTEGER,
    profile      TEXT,
    metrics_json TEXT,
    created_at   TEXT NOT NULL
);
