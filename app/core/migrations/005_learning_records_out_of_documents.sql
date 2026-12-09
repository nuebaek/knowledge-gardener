-- 근거 오염 차단: 학습 기록(데일리노트·위클리노트)은 검색 대상 문서가 아니다.
-- documents는 "내가 올린 자료"만 담는다. 학습자의 설명은 attempts에만 있다.
-- 이미 등록된 행을 빼낸다 — 필터를 하나 더 두는 게 아니라 저장 위치를 되돌리는 것이다.
-- 노트 파일 자체는 디스크에 그대로 있고, corpus_service가 거기서 읽어 계속 보여준다.
-- (FTS 행을 먼저 치운다. documents_fts는 external content 테이블이 아니라 별도 fts5
--  테이블이라, documents에서 빠져도 같이 사라지지 않는다.)
DELETE FROM documents_fts WHERE source_path IN (
    SELECT source_path FROM documents WHERE doc_type IN ('dailynote', 'weeklynote')
);
DELETE FROM document_tags WHERE source_path IN (
    SELECT source_path FROM documents WHERE doc_type IN ('dailynote', 'weeklynote')
);
DELETE FROM documents WHERE doc_type IN ('dailynote', 'weeklynote');
