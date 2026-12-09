-- v3: documents_fts에 user_id를 넣는다. 사용자별 자료가 들어오면 전문 검색도
-- 자기 자료만 봐야 하는데, 이 테이블에는 user_id가 없어서 걸러낼 방법이 없었다.
--
-- FTS5 가상 테이블은 ALTER TABLE ADD COLUMN이 안 된다. 새 테이블을 만들어 기존 행을
-- 옮기고 이름을 바꾼다. body는 documents에 없고 이 테이블에만 있으므로, 디스크를 다시
-- 읽지 않고 옛 테이블에서 그대로 복사한다.
CREATE VIRTUAL TABLE documents_fts_v3 USING fts5(
    source_path UNINDEXED, user_id UNINDEXED, title, body, tokenize='trigram'
);

INSERT INTO documents_fts_v3 (source_path, user_id, title, body)
SELECT f.source_path, COALESCE(d.user_id, 1), f.title, f.body
FROM documents_fts f LEFT JOIN documents d ON d.source_path = f.source_path;

DROP TABLE documents_fts;
ALTER TABLE documents_fts_v3 RENAME TO documents_fts;
