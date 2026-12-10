-- 판정 재실행(jobs의 rejudge)에는 judge 프롬프트에 넣을 주제 문자열이 필요하다.
-- attempts.topic_id는 topics 테이블을 가리키지만 주제 정규화는 아직 들어오지 않았고,
-- 그때까지는 가리킬 행이 없다. 정규화가 들어오면 topic_id를 채우고 이 열은 그
-- 시점의 원문 라벨로 남는다(지우지 않는다 — 정규화 전에 쌓인 시도의 유일한 주제 기록).
ALTER TABLE attempts ADD COLUMN topic_label TEXT;
