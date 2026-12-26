-- 앱에서 넣은 자료의 출처. 메타는 md frontmatter가 아니라 여기 둔다 — frontmatter는
-- 청크에 그대로 들어가 검색 재료와 발췌 후보가 된다. 기존 자료(손으로 둔 것)는 전부 NULL.
ALTER TABLE documents ADD COLUMN origin_url TEXT;
ALTER TABLE documents ADD COLUMN original_name TEXT;
ALTER TABLE documents ADD COLUMN raw_path TEXT;
ALTER TABLE documents ADD COLUMN raw_sha256 TEXT;
