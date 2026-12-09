import functools
import logging
import os
import re
import time
from functools import lru_cache

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from rank_bm25 import BM25Okapi

from app.core import catalog, telemetry
from app.core.paths import CHROMA_DIR, PROJECT_ROOT
from app.rag.prompts import (
    DOC_QA_PROMPT, RECALL_QUESTION_PROMPT, TURN_PROMPT, format_doc_chat_history,
)
from app.schemas.rag import RubricResult, TurnResult

load_dotenv()

logger = logging.getLogger(__name__)

CHROMA_COLLECTION = "cs231n_v2"
EMBED_MODEL = os.getenv("EMBED_MODEL", "dragonkue/multilingual-e5-small-ko-v2")
TOP_K = 5
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.47"))
RRF_K = int(os.getenv("RRF_K", "60"))


DIMS = ("definition", "mechanism", "application", "connection")
# 깊이 합(0~8) 기준선. 라벨 54건에서 "원리 필수" 조건은 정의·비교형 개념(401 vs 403 등)을
# 부당하게 막아(explained 6건) 뺐다 — 합계만 본다.
PASS_DEPTH = int(os.getenv("PASS_DEPTH", "4"))
# decide()의 판정 규칙 버전. 규칙이나 PASS_DEPTH를 바꾸면 올린다 — 이게 안 올라가면
# 규칙이 다른 두 실행의 지표가 같은 라벨로 섞여 비교가 조용히 무의미해진다.
RULE_VERSION = 1
MAX_FOLLOWUPS = 2  # 같은 토픽 꼬리질문 상한 — 없으면 judge가 계속 얕다고 할 때 무한 질문


# 질문 문장은 LLM이 쓰지 않는다 — 가장 약한 항목 + 사용자 원문 인용으로 코드가 만든다.
# "사용자가 한 말만 쓴다"·"답을 흘리지 않는다"가 구조로 보장되고, judge 출력도 짧아진다.
# (추론 끈 judge에 질문까지 쓰게 하면 새 용어를 꺼내거나 사용자 문장을 되돌려주는 게 관찰됨)
FOLLOW_UP_ORDER = ("mechanism", "application", "connection", "definition")  # 동점이면 앞쪽을 묻는다
FOLLOW_UP_ASK = {
    "definition": "그게 정확히 뭔지 한 문장으로 정의해볼래?",
    "mechanism": "그게 왜, 어떻게 그렇게 되는지 과정을 설명해볼래?",
    "application": "그걸 실제로 언제, 어떤 상황에서 쓰는지 예를 들어볼래?",
    "connection": "그걸 비슷한 다른 개념과 비교하면 뭐가 다른지 설명해볼래?",
}
OFF_TOPIC_ASK = "지금 설명은 {topic}보다는 다른 얘기 같아. {topic}에 대해 아는 대로 다시 설명해볼래?"
NEXT_TOPIC_ASK = (
    "좋아. 다음은 {topic}. 네 말로 설명해볼래?",
    "이번엔 {topic}에 대해 기억나는 대로 설명해줄래?",
    "다음으로 {topic}, 어떻게 이해했는지 말해볼래?",
)
QUOTE_MAX = 40


def _quote(r: RubricResult, explanation: str) -> str | None:
    """점수가 가장 높은 항목의 근거 인용 — 실제 설명에 있는 문장일 때만(지어낸 인용 차단)."""
    flat = " ".join(explanation.split())
    for d in sorted(DIMS, key=lambda d: -getattr(r, d).score):
        q = " ".join(getattr(r, d).evidence.split()).strip("\"'“”")
        if q and q in flat:
            return q if len(q) <= QUOTE_MAX else q[:QUOTE_MAX].rstrip() + "…"
    return None


def follow_up_question(topic: str, dim: str, quote: str | None) -> str:
    lead = f'방금 "{quote}"라고 했는데,' if quote else f"{topic} 얘기를 조금 더 해보자."
    return f"{lead} {FOLLOW_UP_ASK[dim]}"


def next_topic_question(topic: str | None) -> str | None:
    return NEXT_TOPIC_ASK[len(topic) % len(NEXT_TOPIC_ASK)].format(topic=topic) if topic else None


def decide(r: RubricResult, followups: int, topic: str, next_topic: str | None,
           explanation: str = "") -> TurnResult:
    """LLM은 관찰만, 판정과 질문은 여기서. verdict=태도, passed=깊이, stay_on_topic=꼬리질문 여부."""
    next_q = next_topic_question(next_topic)
    if r.skipped:
        return TurnResult(verdict="skip", passed=False, next_question=next_q)
    # 다른 개념을 설명했으면 깊이 점수는 이 토픽의 이해가 아니다 — 0으로 본다.
    scores = {d: getattr(r, d).score if r.on_topic else 0 for d in DIMS}
    passed = sum(scores.values()) >= PASS_DEPTH
    verdict = "partial" if r.hedged else "explained"
    low = min(scores.values())
    if not passed and followups < MAX_FOLLOWUPS:
        if not r.on_topic:
            q = OFF_TOPIC_ASK.format(topic=topic)
        else:
            dim = next(d for d in FOLLOW_UP_ORDER if scores[d] == low)
            q = follow_up_question(topic, dim, _quote(r, explanation))
        return TurnResult(verdict=verdict, stay_on_topic=True, passed=False, next_question=q)
    weak = [d for d, s in scores.items() if s == low] if low < 2 else []
    return TurnResult(verdict=verdict, passed=passed, weak=weak, next_question=next_q)


def study_turn(llm, topic, next_topic, message, conversation, explanation=None, followups=0) -> TurnResult:
    judge = apply_fallback(llm, lambda m: m.with_structured_output(RubricResult))
    explanation = explanation or message
    messages = TURN_PROMPT.invoke({
        "topic": topic,
        "message": message,
        "explanation": explanation,
        "conversation": conversation,
    }).to_messages()
    return decide(judge.invoke(messages), followups, topic, next_topic, explanation)


@lru_cache(maxsize=1)
def build_embeddings(model_name: str | None = None):
    from langchain_huggingface import HuggingFaceEmbeddings

    name = model_name or EMBED_MODEL
    model_kwargs = {
        "device": "cuda" if os.getenv("USE_CUDA", "false").lower() == "true" else "cpu",
        "model_kwargs": {"use_safetensors": True},
    }
    encode_kwargs = {"normalize_embeddings": True}
    query_encode_kwargs = dict(encode_kwargs)
    # e5 계열은 query:/passage: 접두사 없이 쓰면 성능이 눈에 띄게 떨어진다.
    if "-e5-" in name:
        model_kwargs["prompts"] = {"query": "query: ", "passage": "passage: "}
        encode_kwargs["prompt_name"] = "passage"
        query_encode_kwargs["prompt_name"] = "query"
    return HuggingFaceEmbeddings(
        model_name=name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
        query_encode_kwargs=query_encode_kwargs,
    )


def build_chroma_client():
    # 임베디드 모드만 쓴다 — 단일 컨테이너+볼륨 배포(Fly.io)에선 별도 Chroma 서버가 필요 없다.
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _make_splitters():
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    char_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return header_splitter, char_splitter


def _split_path(path, header_splitter, char_splitter) -> list:
    # source는 sync_index()의 delete(where={"source": ...})와 맞아야 하므로 상대경로 유지.
    source = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    sections = header_splitter.split_text(path.read_text(encoding="utf-8"))
    for sec in sections:
        sec.metadata["source"] = source
    chunks = char_splitter.split_documents(sections)
    for chunk in chunks:
        inject_header_context(chunk)
    return chunks


def load_split_docs(rows=None):
    header_splitter, char_splitter = _make_splitters()
    if rows is None:
        rows = catalog.list_documents()
    split_docs = []
    for row in rows:
        path = PROJECT_ROOT / row["source_path"]
        if not path.exists():
            continue
        split_docs.extend(_split_path(path, header_splitter, char_splitter))
    return split_docs


def section_path(meta) -> str:
    return " > ".join(p for p in (meta.get("h1"), meta.get("h2"), meta.get("h3")) if p)


def section_key(meta) -> str:
    return f"{meta.get('source', '?')}#{section_path(meta)}"


def inject_header_context(doc) -> None:
    prefix = section_path(doc.metadata)
    if prefix and not doc.page_content.lstrip().startswith("#"):
        doc.page_content = f"{prefix}\n\n{doc.page_content}"


def sync_index(vectorstore) -> int:
    header_splitter, char_splitter = _make_splitters()
    pending = catalog.pending_reindex()
    for row in pending:
        path = PROJECT_ROOT / row["source_path"]
        if not path.exists():
            continue
        vectorstore.delete(where={"source": row["source_path"]})
        chunks = _split_path(path, header_splitter, char_splitter)
        if chunks:
            vectorstore.add_documents(chunks)
        catalog.mark_indexed(row["source_path"])
    return len(pending)


_vectorstore_cache: dict = {}


def get_vectorstore(embeddings, collection: str = CHROMA_COLLECTION):
    if collection in _vectorstore_cache:
        return _vectorstore_cache[collection]
    vectorstore = _build_vectorstore(embeddings, collection)
    _vectorstore_cache[collection] = vectorstore
    return vectorstore


def _build_vectorstore(embeddings, collection: str) -> "Chroma":
    client = build_chroma_client()
    existing = {c.name for c in client.list_collections()}
    if collection in existing and client.get_collection(collection).count() > 0:
        vectorstore = Chroma(client=client, collection_name=collection, embedding_function=embeddings)
        sync_index(vectorstore)
        return vectorstore

    if collection in existing:
        client.delete_collection(collection)

    rows = catalog.list_documents()
    vectorstore = Chroma.from_documents(
        load_split_docs(rows), embeddings, client=client, collection_name=collection,
    )
    for row in rows:
        catalog.mark_indexed(row["source_path"])
    return vectorstore


_TOKEN_RE = re.compile(r"[A-Za-z0-9가-힣]+")

# 체언/용언 어간만 남기고 조사(JX/JKO/...)·어미(EC/ETM/...)는 버린다 — "학습을"/"학습이"/
# "학습하는"이 전부 다른 토큰이 되던 문제(정규식은 조사·어미까지 통째로 묶어서 봄)의 원인.
_CONTENT_TAGS = {"NNG", "NNP", "NNB", "NP", "NR", "VV", "VA", "VX", "VCP", "VCN", "SL", "SH", "SN"}


@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi
    return Kiwi()


def _tokenize(text: str) -> list[str]:
    morphs = (t.form for t in _kiwi().tokenize(text) if t.tag in _CONTENT_TAGS)
    return [piece for form in morphs for piece in _TOKEN_RE.findall(form.lower())]


def build_bm25(docs: list) -> BM25Okapi:
    return BM25Okapi([_tokenize(d.page_content) for d in docs])


def bm25_search(bm25: BM25Okapi, docs: list, query: str, k: int) -> list:
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in ranked[:k] if scores[i] > 0]


def _doc_key(doc) -> str:
    return f"{doc.metadata.get('source', '?')}::{doc.page_content[:80]}"


def hybrid_merge(dense_docs: list, bm25_docs: list, k: int, rrf_k: int = 60) -> list:
    """Reciprocal Rank Fusion — 프로덕션에서는 안 씀(rerank_docs로 대체), eval 비교용으로만 유지."""
    scores: dict[str, float] = {}
    docs_by_key: dict[str, object] = {}
    for source in (dense_docs, bm25_docs):
        for rank, doc in enumerate(source, 1):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1 / (rrf_k + rank)
            docs_by_key.setdefault(key, doc)
    ranked_keys = sorted(scores, key=scores.get, reverse=True)
    return [docs_by_key[key] for key in ranked_keys[:k]]


RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_POOL_K = 15


@lru_cache(maxsize=1)
def build_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, max_length=512)


def rerank_docs(reranker, query: str, dense_docs: list, bm25_docs: list, k: int) -> tuple[list, list]:
    """dense+BM25 후보 풀을 cross-encoder로 reranking한다."""
    seen, pool = set(), []
    for doc in dense_docs + bm25_docs:
        key = (doc.metadata.get("source", "?"), doc.page_content[:80])
        if key not in seen:
            seen.add(key)
            pool.append(doc)
    if not pool:
        return [], []
    scores = reranker.predict([(query, doc.page_content) for doc in pool])
    ranked = sorted(zip(pool, scores), key=lambda pair: pair[1], reverse=True)[:k]
    return [doc for doc, _ in ranked], [float(score) for _, score in ranked]


def search_source_paths(query: str, k: int = TOP_K) -> list[str]:
    vectorstore = get_vectorstore(build_embeddings())
    docs = vectorstore.similarity_search(query, k=k)
    return _extract_sources(docs)


def _provider() -> str:
    return os.getenv("LLM_PROVIDER", "openrouter").lower()


def _exaone_llm():
    # LG EXAONE API는 OpenAI 호환 — 전용 SDK 없이 ChatOpenAI로 붙는다.
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("EXAONE_MODEL", "k-exaone_v2.5"),
        base_url=os.getenv("EXAONE_BASE_URL", "https://api.exaone.ai/v1"),
        api_key=os.getenv("EXAONE_API_KEY"),
        # 추론은 끌 수 없고 API 기본값이 max — 판정 1회 ~21초라 대화용으론 low로 낮춘다.
        reasoning_effort=os.getenv("EXAONE_REASONING_EFFORT", "low"),
        max_retries=0,
    )


@lru_cache(maxsize=2)
def build_llm(reasoning: bool = True):
    """reasoning=False는 OpenRouter에서만 의미가 있다(판정·주제 추출용). 다른 제공처는 무시."""
    provider = _provider()
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "gemma4:e2b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    if provider == "exaone":
        return _exaone_llm()
    # 기본: OpenRouter 무료 모델. 무료 엔드포인트는 제공처 혼잡 시 429가 잦아 폴백(EXAONE)이 전제다.
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free"),
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_retries=0,
        timeout=60,  # 무료 엔드포인트가 응답 없이 붙잡고 있으면 폴백으로 넘어가도록
        # 추론을 켜면 judge 1회 3천~2만 토큰·20~140초, 끄면 ~200토큰·1~2초(10건 정확도 동일).
        # 답변 생성·질의 재작성·agent 도구 선택은 켬/끔 비교 전이라 기본값(켬) 유지.
        extra_body=None if reasoning else {"reasoning": {"enabled": False}},
    )


@lru_cache(maxsize=1)
def build_exaone_fallback_llm():
    """primary 실패(429 등) 시 먼저 시도할 EXAONE. primary가 이미 exaone이거나 키가 없으면 스킵."""
    if _provider() == "exaone" or not os.getenv("EXAONE_API_KEY"):
        return None
    return _exaone_llm()


@lru_cache(maxsize=1)
def build_judge_llm():
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(
        model=os.getenv("LLM_JUDGE_MODEL", "claude-sonnet-5"),
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_retries=0,
    )


@lru_cache(maxsize=1)
def default_llm():
    return apply_fallback(build_llm())


_PROVIDER_BY_CLASS = {"ChatOllama": "ollama", "ChatAnthropic": "anthropic"}


def _model_name(m) -> str:
    return getattr(m, "model", None) or getattr(m, "model_name", None) or type(m).__name__


def _provider_of(m) -> str:
    """관측용 제공처 이름. OpenRouter와 EXAONE은 둘 다 ChatOpenAI라서 클래스로는 못 가른다
    — base_url로 구분하고, 나머지는 클래스 이름으로 떨어진다."""
    base = str(getattr(m, "openai_api_base", "") or getattr(m, "base_url", "") or "")
    if "openrouter" in base:
        return "openrouter"
    if "exaone" in base:
        return "exaone"
    return _PROVIDER_BY_CLASS.get(type(m).__name__, type(m).__name__.lower())


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _invoke_chain(chain, input):
    """폴백 체인을 순서대로 시도하고 `llm_calls` 1행을 남긴다.

    논리적 호출 하나에 한 행이다. 폴백이 돌았으면 그 한 행이 "무엇이 왜 실패해서 누가
    답했는지"를 담는다 — `fallback_from`은 직전에 실패한 모델, `error_kind`는 그 실패
    이유. `latency_ms`는 실패한 시도까지 합한 벽시계 시간인데, 턴이 실제로 지불한 지연이
    그것이기 때문이다(폴백 모델 혼자만의 지연은 레이턴시 예산에 쓸 수 없다).
    """
    start = time.perf_counter()
    last_exc = None
    for i, (provider, name, m) in enumerate(chain):
        try:
            result = m.invoke(input)
        except Exception as exc:
            logger.warning("LLM 호출 실패, 다음으로 폴백: %s -> %s: %s", name, type(exc).__name__, exc)
            last_exc = exc
            continue
        if i > 0:
            logger.warning("LLM 폴백 성공: %s (앞서 %d개 실패, 마지막 에러: %s)", name, i, last_exc)
        telemetry.record_llm_call(
            provider=provider, model=name, latency_ms=_ms(start), prompt=input, result=result,
            fallback_from=chain[i - 1][1] if i else None,
            error_kind=telemetry.error_kind(last_exc),
        )
        return result

    provider, name, _ = chain[-1]
    telemetry.record_llm_call(
        provider=provider, model=name, latency_ms=_ms(start), prompt=input,
        fallback_from=chain[-2][1] if len(chain) > 1 else None,
        error_kind=telemetry.error_kind(last_exc),
    )
    raise last_exc


def apply_fallback(model, configure=lambda m: m, fallback=None):
    """모델(+폴백)을 계측된 러너로 감싼다. 폴백이 없어도 감싸는 이유: 이게 모든 LLM 호출이
    지나는 유일한 지점이라, 여기서 빠지면 그 호출은 관측에서 사라진다."""
    raw_models = [model]
    if isinstance(model, BaseChatModel) or fallback is not None:
        fb = fallback if fallback is not None else [build_exaone_fallback_llm()]
        raw_models += [f for f in (fb if isinstance(fb, list) else [fb]) if f is not None]
    chain = [(_provider_of(m), _model_name(m), configure(m)) for m in raw_models]
    return RunnableLambda(functools.partial(_invoke_chain, chain))


def answer_document_question(question: str, document_text: str, history: list[dict]) -> str:
    llm = apply_fallback(build_llm())
    chain = DOC_QA_PROMPT | llm | StrOutputParser()
    return chain.invoke({
        "document": document_text,
        "conversation": format_doc_chat_history(history),
        "question": question,
    })


def generate_recall_question(llm, topic: str, conversation: str) -> str:
    messages = RECALL_QUESTION_PROMPT.invoke(
        {"conversation": conversation, "topic": topic}
    ).to_messages()
    return apply_fallback(llm).invoke(messages).content


def _format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def _extract_sources(docs):
    sources = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        if src not in sources:
            sources.append(src)
    return sources


def ingest():
    embeddings = build_embeddings()
    vectorstore = get_vectorstore(embeddings)
    print(f"인덱싱 완료: {vectorstore._collection.count()}개 청크")


if __name__ == "__main__":
    ingest()
