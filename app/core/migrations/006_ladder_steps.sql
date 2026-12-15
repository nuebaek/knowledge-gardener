-- 사다리 칸을 기록한다. 지금까지는 "힌트를 봤나"(hinted) 하나뿐이어서, 열린 되묻기(1칸)와
-- 힌트+좁힌 질문(2칸)이 구분되지 않았다. 칸이 남아야 "두 번째 되묻기에서 통과율이 오르나"를
-- 나중에 측정할 수 있다.
ALTER TABLE attempts ADD COLUMN ladder_step INTEGER NOT NULL DEFAULT 0;
-- 질문 문장을 누가 썼나: template · llm · llm_rejected(LLM이 썼지만 검사에서 떨어져 템플릿).
-- 탈락률이 곧 품질 지표다. 판정을 로컬 모델로 내릴 때 전후 비교의 기준이 된다.
ALTER TABLE attempts ADD COLUMN question_source TEXT;
-- 3칸에서 보여준 자료 발췌의 출처. 자료를 보고 한 답은 "스스로 꺼낸 것"이 아니므로
-- 지표에서 구분해야 하고, 복습도 다르게 잡아야 한다.
ALTER TABLE attempts ADD COLUMN excerpt_path TEXT;
-- 메타 발화의 종류: NULL(보통 답) · meta("설명했잖아") · give_up("몰라").
-- 내용 없는 답("ㅇㅇ")은 아예 행을 남기지 않는다 — 답이 아니라서 지표의 분모를 오염시킨다.
ALTER TABLE attempts ADD COLUMN meta_reply TEXT;
