import contextvars
import functools
import logging
import os
import re
import threading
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
from app.domain import excerpt as excerpt_text
from app.domain import rubric
from app.rag.prompts import (
    DOC_QA_PROMPT, FOLLOWUP_WRITE_PROMPT, TRANSLATE_PROMPT, TURN_PROMPT, format_doc_chat_history,
)
from app.schemas.rag import RubricObservation, RubricResult, TurnResult

load_dotenv()

logger = logging.getLogger(__name__)

EMBED_MODEL = os.getenv("EMBED_MODEL", "dragonkue/multilingual-e5-small-ko-v2")
TOP_K = 5
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.47"))
RRF_K = int(os.getenv("RRF_K", "60"))


# 판정 규칙·질문 템플릿은 app/domain/rubric.py(LLM·DB 없는 순수 함수)에 있다.
# 여기서 재노출하는 것은 기존 import 경로(scripts/eval 등)를 깨지 않기 위한 것.
DIMS = rubric.DIMS
PASS_DEPTH = rubric.PASS_DEPTH
MAX_FOLLOWUPS = rubric.MAX_FOLLOWUPS
RULE_VERSION = rubric.DEFAULT_RULE_VERSION  # 제품 기본 = 2 (요구 차원 모두 2점)
next_topic_question = rubric.next_topic_question
recall_question = rubric.recall_question


def decide(r: RubricResult, ladder_step: int, topic: str, next_topic: str | None,
           explanation: str = "", required_dims=None, rule_version: int = rubric.DEFAULT_RULE_VERSION,
           *, skipped: bool = False, last_dim: str | None = None, assisted: bool = False):
    """judge 관찰값 → 판정. 규칙 자체는 domain.rubric.decide가 가진다.

    요구 차원이 이미 붙은 관찰(RubricObservation)을 그대로 받을 수 있다 — 저장된
    `rubric_json`을 다시 판정할 때(재판정) LLM 없이 이 경로만 탄다.
    """
    obs = r if isinstance(r, RubricObservation) else RubricObservation.of(r, required_dims)
    return rubric.decide(
        rule_version, obs.scores(), obs.required_dims, obs.hedged,
        skipped=obs.skipped or skipped, on_topic=obs.on_topic, ladder_step=ladder_step,
        topic=topic, next_topic=next_topic, evidence=obs.evidence(), explanation=explanation,
        last_dim=last_dim, assisted=assisted,
    )


def observe_turn(llm, topic, message, conversation, explanation=None,
                 required_dims=None) -> RubricObservation:
    """judge를 한 번 부른다 — 관찰만. 판정은 decide()가 따로 한다.

    관찰과 판정이 갈라진 이유: 그 사이에 사용자 답을 `attempts`에 먼저 저장해야 하고,
    judge가 전부 실패한 턴은 저장된 답만 남기고 판정을 뒤로 미뤄야 한다.
    judge에게 주는 스키마는 RubricResult 그대로다(프롬프트 불변) — 요구 차원은 코드가 붙인다.
    """
    judge = apply_fallback(llm, lambda m: m.with_structured_output(RubricResult))
    messages = TURN_PROMPT.invoke({
        "topic": topic,
        "message": message,
        "explanation": explanation or message,
        "conversation": conversation,
    }).to_messages()
    return RubricObservation.of(judge.invoke(messages), required_dims)


def study_turn(llm, topic, next_topic, message, conversation, explanation=None, ladder_step=0,
               required_dims=None, rule_version: int = rubric.DEFAULT_RULE_VERSION) -> TurnResult:
    """관찰 + 판정을 한 번에 — 저장이 필요 없는 호출부(평가 스크립트 등)용."""
    explanation = explanation or message
    obs = observe_turn(llm, topic, message, conversation, explanation, required_dims)
    return decide(obs, ladder_step, topic, next_topic, explanation, rule_version=rule_version)


@lru_cache(maxsize=1)
def build_embeddings(model_name: str | None = None):
    """같은 모델은 프로세스에서 한 번만 올린다. 재색인이 서버 안에서 돌게 되면서, 호출마다
    모델을 새로 올리면 검색용 · 색인용이 따로 메모리를 차지해 피크가 두 배가 된다."""
    return _embeddings_for(model_name or EMBED_MODEL)


@functools.cache
def _embeddings_for(name: str):
    from langchain_huggingface import HuggingFaceEmbeddings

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


def _row_value(row, key):
    """sqlite3.Row와 평범한 dict를 함께 받는다 — 평가 스크립트는 dict로 행을 만든다."""
    try:
        return row[key]
    except (IndexError, KeyError):
        return None


def _split_path(path, header_splitter, char_splitter, content_hash=None) -> list:
    # source는 카탈로그의 source_path와 같은 상대경로여야 한다(리비전 검증이 둘을 맞춰 본다).
    source = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    sections = header_splitter.split_text(path.read_text(encoding="utf-8"))
    for sec in sections:
        sec.metadata["source"] = source
        if content_hash is not None:
            sec.metadata["content_hash"] = content_hash
    chunks = char_splitter.split_documents(sections)
    for chunk in chunks:
        inject_header_context(chunk)
    return chunks


def load_split_docs(rows):
    """카탈로그 행 목록을 청크로 쪼갠다. 행은 호출하는 쪽이 사용자별로 골라 넘긴다."""
    header_splitter, char_splitter = _make_splitters()
    split_docs = []
    for row in rows:
        path = PROJECT_ROOT / row["source_path"]
        if not path.exists():
            continue
        split_docs.extend(_split_path(
            path, header_splitter, char_splitter, _row_value(row, "content_hash"),
        ))
    return split_docs


def section_path(meta) -> str:
    return " > ".join(p for p in (meta.get("h1"), meta.get("h2"), meta.get("h3")) if p)


def section_key(meta) -> str:
    return f"{meta.get('source', '?')}#{section_path(meta)}"


def inject_header_context(doc) -> None:
    prefix = section_path(doc.metadata)
    if prefix and not doc.page_content.lstrip().startswith("#"):
        doc.page_content = f"{prefix}\n\n{doc.page_content}"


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


def search_source_paths(user_id: int, query: str, k: int = TOP_K) -> list[str]:
    """그 사용자의 활성 리비전에서만 찾는다. 리비전이 없으면 결과도 없다."""
    from app.core import index  # 순환 import 방지 (index가 chain의 청크·BM25를 쓴다)

    revision = index.open_active(user_id, build_embeddings())
    if revision is None:
        return []
    return _extract_sources(revision.vectorstore.similarity_search(query, k=k))


def search_excerpt(user_id: int, query: str, dim: str | None = None) -> tuple[str, str]:
    """그 사용자의 자료에서 이 주제를 가장 잘 말하는 한 문장과 그 문서 경로. 없으면 ("", "").

    2칸의 힌트와 3칸의 발췌는 둘 다 **학습자가 올린 자료**에서만 나온다. 모델이 아는 지식을
    힌트로 쓰면 검증하지 않은 사실을 알려주는 것이고, 그건 이 제품이 하지 않는 일이다.

    청크 하나의 첫머리를 그대로 쓰지 않는다 — 제목줄·링크 문법이 그대로 나간다. 가까운 청크
    몇 개에서 마크다운을 걷어내고, 남은 문장 중 주제어와 가장 겹치는 문장을 고른다
    (`domain.excerpt`). 쓸 만한 문장이 없으면 발췌가 없는 것으로 친다.
    """
    from app.core import index  # 순환 import 방지

    revision = index.open_active(user_id, build_embeddings())
    if revision is None:
        return "", ""
    hits = revision.vectorstore.similarity_search_with_relevance_scores(query, k=EXCERPT_CHUNKS)
    close = [doc for doc, score in hits if score > RELEVANCE_THRESHOLD]
    if not close:
        return "", ""   # 가까운 대목이 없으면 지어내지 않는다 — 없다고 말하고 🌱로 남긴다
    sentence, rank = excerpt_text.pick_excerpt(
        [(d.page_content, section_path(d.metadata)) for d in close], query, dim)
    if not sentence:
        return "", ""
    # 출처는 청크 메타데이터의 `source`(카탈로그 source_path와 같은 상대경로)다. 예전에는
    # 없는 키 `source_path`를 읽다가 늘 "자료"로 떨어졌다.
    return sentence, (close[rank].metadata or {}).get("source", "")


EXCERPT_CHUNKS = 3


FOLLOWUP_TIMEOUT = float(os.getenv("FOLLOWUP_TIMEOUT", "2.0"))


def call_with_deadline(fn, seconds: float):
    """fn()을 seconds 안에 못 받으면 TimeoutError. 포기한 호출은 daemon 스레드에 남겨 둔다.

    RunnableConfig에는 timeout 키가 없다(tags·metadata·callbacks·run_name·max_concurrency·
    recursion_limit·configurable·run_id뿐) — config로 넘기면 조용히 무시된다. 모델마다
    시간 제한을 넣는 방법이 다르고 테스트의 가짜 모델에는 아예 없으니, 호출 쪽에서 센다.

    새 스레드는 contextvar를 물려받지 않는다. 지금 값을 복사해 넘겨야 `llm_calls`에
    대화(thread_id)와 단계(node) 이름이 남는다.
    """
    box: dict = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 — 그대로 호출부로 올린다
            box["error"] = exc

    context = contextvars.copy_context()
    worker = threading.Thread(target=context.run, args=(run,), daemon=True, name="llm-deadline")
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise TimeoutError(f"{seconds}초 안에 응답이 없다")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def make_followup_writer(llm):
    """followup.build_question에 넘길 "문장 한 개 써주는 함수". 실패·지연은 호출부에서 템플릿으로.

    판정 호출에 합치지 않고 따로 부른다: 질문을 쓸지 말지가 판정 결과에 달려 있어 합치면
    넘어가는 턴에서도 쓰이지 않을 문장을 매번 만들게 되고, 무엇보다 같은 호출에서 채점까지
    시키면 채점이 흔들린다(판정 프롬프트는 52건 사람 라벨로 맞춰 둔 것이라 건드리지 않는다).

    **모델 폴백을 달지 않는다**(fallback=[]). 이 호출의 폴백은 템플릿이기 때문이다. 폴백
    모델을 달면 주 모델이 느릴 때 평균 70초짜리 길로 들어가, 2초면 끝났어야 할 되묻기 턴이
    그만큼 멈춘다 — 사용자에게는 템플릿 질문 하나가 1분 넘게 기다리는 것보다 낫다.
    계측은 그대로 둔다(apply_fallback을 통과하는 호출만 관측에 남는다).
    추론은 꺼진 모델을 받는다(graph가 fast_llm을 넘긴다) — 문장 한 줄에 추론은 낭비다.
    """
    writer = apply_fallback(llm, fallback=[])

    def write(*, step, dim, quote, hint, topic, learner_words, asked):
        messages = FOLLOWUP_WRITE_PROMPT.invoke({
            "topic": topic, "step": step, "dim": dim, "hint": hint or "(없음)",
            "learner_words": learner_words, "asked": "\n".join(asked) or "(없음)",
        }).to_messages()
        reply = call_with_deadline(lambda: writer.invoke(messages), FOLLOWUP_TIMEOUT)
        text = getattr(reply, "content", reply)
        return text if isinstance(text, str) else ""

    return write


TRANSLATE_TIMEOUT = 5.0  # 두 번의 시도를 합친 시간


def has_hangul(text: str) -> bool:
    return re.search("[가-힣]", text) is not None


# "설명해줘"를 질문이 아니라 부탁으로 옮긴 것. "List"는 답도 이 낱말로 시작할 수 있어서
# ("List comprehension is ...") the가 이어질 때만 받는다.
_REQUEST = re.compile(r"(please )?(explain|describe|define|summarize|compare|tell me|list the)\b", re.IGNORECASE)


def is_english_question(text: str, source: str) -> bool:
    """번역 결과를 검색어로 써도 되나. 모델이 질문에 답해 버리거나 설명을 붙인 출력을 거른다.

    물음표로 끝나는 질문과, "Explain X."처럼 한 문장짜리 부탁을 받는다.
    """
    is_question = text.endswith("?")
    is_request = _REQUEST.match(text) is not None and re.search(r"[.!?]\s", text) is None
    return ((is_question or is_request) and "\n" not in text and not has_hangul(text)
            and len(text) <= max(120, 4 * len(source)))


def to_english_question(llm, question: str) -> str:
    """한국어 질문·부탁·낱말을 영어 질문 한 줄로 옮긴다. 못 옮기거나 늦으면 예외를 올린다.

    검사에서 떨어지면 한 번만 다시 시킨다. 사용자가 답을 기다리는 중이라 느린 예비 모델로는
    넘어가지 않는다(fallback=[]). llm은 추론을 끈 모델을 넘긴다.
    """
    translator = apply_fallback(llm, fallback=[])
    messages = TRANSLATE_PROMPT.invoke({"question": question}).to_messages()

    def translate():
        for _ in range(2):
            english = translator.invoke(messages).content.strip()
            if is_english_question(english, question):
                return english
        raise ValueError("번역이 두 번 다 검사에서 떨어졌다")

    return call_with_deadline(translate, TRANSLATE_TIMEOUT)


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
    """reasoning=False는 OpenRouter에서만 의미가 있다(판정·주제 추출·번역용). 다른 제공처는 무시."""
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
        # 답변 생성은 켬/끔 비교 전이라 기본값(켬) 유지.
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
    from app.core import index

    rev = index.build_revision(catalog.DEFAULT_USER_ID, build_embeddings())
    print(f"인덱싱 완료: 활성 리비전 r{rev}")


if __name__ == "__main__":
    ingest()
