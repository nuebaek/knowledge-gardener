-- LLM이 쓴 질문이 검사기에서 떨어진 이유를 남긴다. 지금까지는 question_source에
-- "llm_rejected"만 남아서, 전부 떨어진 세션을 보고도 원인(새 용어 노출인지, 두 문장인지,
-- 시간 초과인지)을 알 수 없어 모델을 다시 돌려가며 재현해야 했다.
ALTER TABLE attempts ADD COLUMN question_reject_reason TEXT;
