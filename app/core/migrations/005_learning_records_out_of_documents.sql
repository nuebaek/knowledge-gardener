-- 근거 오염 차단: 학습 기록(데일리노트·위클리노트)은 검색 대상 문서가 아니다.
-- documents는 "내가 올린 자료"만 담는다. 학습자의 설명은 attempts에만 있다.
-- 이미 등록된 행을 빼낸다 — 필터를 하나 더 두는 게 아니라 저장 위치를 되돌리는 것이다.
-- 노트 파일 자체는 디스크에 그대로 있고, corpus_service가 거기서 읽어 계속 보여준다.
-- (FTS 행을 먼저 치운다. documents_fts는 external content 테이블이 아니라 별도 fts5
--  테이블이라, documents에서 빠져도 같이 사라지지 않는다.)

-- 활성 색인 리비전은 이 행들로 만들어졌다. 즉 학습자의 문장이 그 안에 청크로 들어 있고,
-- documents에서 행을 빼는 것만으로는 거기서 사라지지 않는다 — 리비전은 불변이고,
-- ensure_revision()은 "활성 리비전이 없거나 재색인 대기 자료가 있을 때"만 새로 만드는데
-- 삭제된 행은 둘 중 어느 쪽에도 나타나지 않는다. 그래서 학습 기록을 담은 리비전을 여기서
-- 직접 내린다: 활성이 아니게 되면 다음 기동의 ensure_revision()이 새 리비전을 만들고,
-- 그동안에도 그 리비전은 한 번도 질문에 답하지 않는다(재색인이 실패해도 마찬가지다).
-- **DELETE보다 먼저** 돌아야 한다 — 행이 사라진 뒤에는 무엇을 담았는지 알 수 없다.
UPDATE index_revisions SET status = 'retired', is_active = 0
WHERE is_active = 1
  AND user_id IN (SELECT user_id FROM documents WHERE doc_type IN ('dailynote', 'weeklynote'));

DELETE FROM documents_fts WHERE source_path IN (
    SELECT source_path FROM documents WHERE doc_type IN ('dailynote', 'weeklynote')
);
DELETE FROM document_tags WHERE source_path IN (
    SELECT source_path FROM documents WHERE doc_type IN ('dailynote', 'weeklynote')
);
DELETE FROM documents WHERE doc_type IN ('dailynote', 'weeklynote');
