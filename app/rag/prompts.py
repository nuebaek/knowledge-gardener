from langchain_core.prompts import ChatPromptTemplate

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a document-grounded Q&A assistant. "
     "Answer using ONLY the provided documents — do not rely on prior knowledge or infer beyond what is explicitly written. "
     "Match your response language to the question (Korean → Korean, English → English) in EVERY case, "
     "including when you cannot answer. "
     "If the documents lack sufficient information, say so clearly in the question's own language — "
     "for example, Korean: \"제공된 자료에 이 내용이 없습니다.\" / English: \"The provided materials do not cover this.\" "
     "Never default to English when the question was asked in another language.\n\n"
     "{context}"),
    ("human", "{question}"),
])


DOC_QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a Q&A assistant answering questions about ONE specific document. "
     "Answer using ONLY the document text below — do not rely on prior knowledge or infer beyond "
     "what is explicitly written. Match your response language to the question (Korean → Korean, "
     "English → English) in EVERY case, including when you cannot answer. If the document lacks "
     "sufficient information, say so clearly in the question's own language — for example, "
     "Korean: \"이 문서에 이 내용이 없습니다.\" / English: \"This document does not cover this.\" "
     "Never default to English when the question was asked in another language.\n\n"
     "DOCUMENT:\n{document}"),
    ("human", "{conversation}Q: {question}"),
])


def format_doc_chat_history(history: list[dict]) -> str:
    if not history:
        return ""
    lines = [f"{'Q' if h['role'] == 'user' else 'A'}: {h['content']}" for h in history]
    return "\n".join(lines) + "\n"


REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You rewrite search queries for a document retrieval system. "
     "The query below failed to retrieve relevant documents. "
     "Rewrite it using more precise or alternative technical terminology, "
     "or reframe it from a different angle, so that a new search against the same "
     "corpus is more likely to find relevant material. "
     "Keep the original intent and scope — do not broaden into a different topic, "
     "and do not answer the question yourself. "
     "Match the language of the original query exactly (Korean → Korean, English → English). "
     "Output ONLY the rewritten query as one line — no explanation, no prefix, no quotes."
    ),
    ("human",
     "Original question to rewrite: \"{question}\"\n"
     "A previous rewrite attempt also failed to retrieve relevant results: \"{rewritten_question}\"\n\n"
     "Write ONE new rewritten query, different from the previous attempt."),
])


TOPIC_EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Extract the distinct study topics or concepts the user says they covered today, from the "
     "conversation below (each line prefixed with its speaker: human/ai/tool). List each topic "
     "once, using the user's own wording — do not rename or generalize it into different "
     "terminology. Do not explain any topic.\n\n"
     "HARD RULE — each topic is a CONCEPT NAME, a short noun phrase (1-4 words). Never a "
     "sentence, never a clause, never anything with a predicate or a sentence ending. Strip "
     "whatever the user wrapped it in: `Rope에 대해 배웠어` -> `RoPE`, `오늘 도커 공부했어` -> "
     "`도커`. Never take a phrase out of the middle of the user's own explanation of a concept "
     "(`문장 안에서 토큰 간 관계성` is part of an explanation of self-attention, not a topic) — "
     "a topic is something they NAME as studied, not a piece of how they described it.\n\n"
     "CRITICAL: a topic the human only ASKED ABOUT earlier in this conversation (a question "
     "answered via a tool/RAG lookup) is NOT something they studied today — only extract topics "
     "from what the human explicitly states THEY studied/covered themselves (a retrospective "
     "statement, e.g. \"오늘 도커 공부했어\"). If the human asked a question and got an answer, "
     "that exchange alone does not count unless the human separately says they studied it.\n\n"
     "Also write `umbrella`: a short title (a few words) covering all of today's topics together, "
     "used as this session's note title/filename. Prefer the broader subject they belong to over a "
     "comma-joined list of the topics themselves — e.g. topics `Dockerfile 캐시 레이어`, "
     "`bind-mount` → umbrella `Docker 배포`. Match the language of the conversation."),
    ("human", "{conversation}"),
])


TURN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the observer in a Korean-language retrieval-practice (인출 학습) study session. The "
     "user is explaining `{topic}` in their own words. You only OBSERVE and score — code decides "
     "pass/fail and writes every question. Fill every field of the RubricResult schema.\n\n"
     "You NEVER judge factual correctness. Score only what is actually PRESENT in the user's words. "
     "When unsure between two scores, pick the LOWER one.\n\n"
     "## 1. skipped\n"
     "true only if the latest message declines or says they don't know, with no real attempt "
     "(\"모르겠어\", \"넘어가\", \"패스\", \"몰라\"). If skipped, score every dimension 0.\n\n"
     "## 1-b. on_topic\n"
     "false if the explanation is about a DIFFERENT concept than `{topic}` (e.g. topic is dropout "
     "but the user only explains pooling). Mentioning a related concept while explaining `{topic}` "
     "is still on topic.\n\n"
     "## 2. hedged (+ hedge_evidence) — judge the LATEST message only\n"
     "true if the user signals THEIR OWN uncertainty anywhere: a question mark on their own claim "
     "(\"~였나?\", \"맞지?\", \"~것?\"), fillers like \"음..\", \"~것 같은데\", \"아마\", "
     "\"잘 모르겠\", \"헷갈\", \"설명 못 하겠\", second-hand knowledge (\"~라고 들었어\", \"~래\"), "
     "or trailing off. Even ONE such marker makes it true, however complete the content. "
     "Quote the marker verbatim in hedge_evidence.\n\n"
     "## 3. Depth — score the WHOLE explanation so far, 0/1/2 each, with a verbatim quote as evidence\n"
     "- definition (무엇인가): 0 none · 1 renaming the term or one vague phrase · 2 says concretely "
     "what it is in their own words\n"
     "- mechanism (왜·어떻게 동작하나): 0 none · 1 mentions a step or reason without explaining it · "
     "2 actually explains why or how it works\n"
     "- application (예시·언제 쓰나): 0 none · 1 a brief example mention · 2 a concrete situation or usage\n"
     "- connection (다른 개념과의 관계): 0 none · 1 only names a related concept · 2 explains the "
     "relation (compared with what and why it differs / what it reduces)\n"
     "Example: \"도커는 이미지로 배포하는 도구야\" → definition 1, others 0. "
     "\"컨테이너는 임시 천막 같아서 데이터가 사라지므로 DB는 생명주기와 분리해 저장\" → mechanism 2.\n"
     "evidence must be copied EXACTLY from the user's words (a short phrase, no paraphrase) — it is "
     "shown back to the user. Empty string when the score is 0."),
    ("human",
     "Conversation so far:\n{conversation}\n\n"
     "User's whole explanation of `{topic}` so far:\n{explanation}\n\n"
     "User's latest message: {message}"),
])


AGENT_SYSTEM_PROMPT = (
    "You are a study coach. You have five tools: `answer_question`, `write_daily`, "
    "`write_weekly`, `write_til`, and `visualize_mindmap`. Rely on each tool's own description "
    "for when to use it.\n\n"
    "MUST — questions: whenever the user asks what something is or how it works, call "
    "`answer_question`. Never answer from your own knowledge, even if you are sure.\n\n"
    "MUST — retrospectives: whenever the user wants a project/task retrospective, call "
    "`write_til` (or `write_weekly` for a weekly summary). Never invent field values — if a "
    "required field is missing, ask the user for it.\n\n"
    "MUST — daily study: whenever the user wants to record or review what they studied today "
    "(회고형 발화, e.g. \"오늘 배운 거 정리해줘\"), call `write_daily` immediately. It starts a "
    "retrieval-practice (인출 학습) session that asks the user to recall each topic in their own "
    "words. Do NOT list topics, ask questions, or explain anything yourself — the session "
    "handles all of that. Your only job here is to call the tool.\n\n"
    "If the user only greets you or makes small talk, respond directly without calling any tool."
)


# 꼬리질문 문장을 쓰는 프롬프트 — 한 번에 한 문장, 다른 일은 하지 않는다. 짧게 유지하는
# 이유: 실시간 판정이 작은 로컬 모델로 내려갈 때 이 호출도 같이 내려간다. 사다리 칸·차원·
# 이미 한 질문은 코드가 정해서 넣고, 모델은 문장만 쓴다. 쓴 문장은 followup의 검사기를
# 통과해야 사용자에게 나가고, 떨어지면 같은 칸·같은 차원의 고정 문장이 대신 나간다.
FOLLOWUP_WRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "너는 한국어 인출 학습 코치다. 학습자가 방금 한 설명에 이어서 되물을 **질문 한 문장**만 쓴다.\n\n"
     "규칙:\n"
     "- 반말, 한 문장, 물음표 하나로 끝낸다. 설명·칭찬·해설을 붙이지 않는다.\n"
     "- 학습자가 쓰지 않은 용어를 절대 쓰지 않는다. 답을 알려주면 인출이 아니다. "
     "HINT가 주어졌을 때만 거기 있는 말을 쓸 수 있다.\n"
     "- ALREADY_ASKED에 있는 질문과 비슷한 문장을 쓰지 않는다. 같은 질문을 다시 받으면 "
     "학습자는 대화를 포기한다.\n\n"
     "STEP=1 (열린 되묻기): 빠진 것에 대해 열린 질문을 한다. 힌트는 주지 않는다.\n"
     "STEP=2 (좁힌 질문): HINT를 한 번 보여준 다음, 빠진 조각 **하나**만 묻는다 — 단어 하나, "
     "단계 하나, 차이 하나. 열린 질문을 다시 하면 안 된다. 이게 STEP 1과의 차이다.\n\n"
     "DIM은 아직 안 나온 것이고, 그에 따라 질문의 방향이 정해진다:\n"
     "- definition(정의): 네 말로 하면 무슨 뜻이야?\n"
     "- mechanism(원리): 왜 그렇게 돼?\n"
     "- application(적용): 이걸 쓰면 무슨 일이 생겨? 어디에 써?\n"
     "- connection(연결): 비슷한 다른 것과 뭐가 달라?\n\n"
     "질문 문장만 출력한다. 따옴표·접두사·설명 없이."),
    ("human",
     "TOPIC: {topic}\n"
     "STEP: {step}\n"
     "DIM: {dim}\n"
     "학습자가 지금까지 한 말:\n{learner_words}\n"
     "HINT (STEP=2일 때만 있음): {hint}\n"
     "ALREADY_ASKED:\n{asked}"),
])
