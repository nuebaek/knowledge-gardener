"""한국어 질문으로 못 찾으면 영어 질문으로 바꿔 한 번 더 찾는다.

앱이 쓰는 그래프(build_rag_graph)를 그대로 돌리고 모델과 색인만 가짜로 바꾼다.
"""
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.core import catalog
from app.rag import chain, graph as graph_module
from app.rag.prompts import NO_CONTEXT_ANSWER, NO_CONTEXT_ANSWER_EN
from app.services.rag_service import converse

ENGLISH = "What is batch normalization?"
SOURCE = "data/processed/neural-networks-2.md"


class FakeLLM:
    """준비한 답을 순서대로 돌려준다(마지막은 반복). 예외를 넣으면 던진다."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(reply)

    def with_structured_output(self, schema):
        return self   # 설명하기 노드가 만들어질 때만 불린다. 이 파일의 대화는 거기로 가지 않는다


class EnglishStore:
    """영어 자료만 있는 색인 — 한글이 섞인 질문은 기준을 넘지 못한다."""

    def __init__(self, has_answer=True):
        self.has_answer = has_answer
        self.queries = []

    def similarity_search_with_relevance_scores(self, query, k):
        self.queries.append(query)
        found = self.has_answer and not chain.has_hangul(query)
        return [(Document(page_content="Batch normalization ...", metadata={"source": SOURCE}),
                 0.9 if found else 0.1)]


@pytest.fixture
def ask(monkeypatch, isolated_writer):
    """질문들을 한 대화에서 차례로 보내고 마지막 응답을 돌려준다. 500이면 HTTPException이 난다."""
    def run(*questions, translator, store=None, answer="배치 정규화는 ..."):
        answerer = answer if isinstance(answer, FakeLLM) else FakeLLM(answer)
        revision = SimpleNamespace(vectorstore=store or EnglishStore(), bm25=None, docs=[])
        monkeypatch.setattr(graph_module, "build_embeddings", lambda: None)
        monkeypatch.setattr(graph_module, "build_reranker", lambda: None)
        monkeypatch.setattr(graph_module.index, "ensure_revision", lambda *a: 1)
        monkeypatch.setattr(graph_module.index, "open_active", lambda *a: revision)
        monkeypatch.setattr(graph_module, "build_llm",
                            lambda reasoning=True: answerer if reasoning else translator)
        agent = graph_module.build_agent_graph()
        for question in questions:
            response = converse(agent, question, "t1")
        return response
    return run


def _rows(table, node):
    with sqlite3.connect(catalog.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(f"SELECT * FROM {table} WHERE node = ? ORDER BY id", (node,)).fetchall()


# ---------------- 번역 결과 검사 ----------------

@pytest.mark.parametrize("text, ok", [
    (ENGLISH, True),
    ("Batch normalization normalizes activations.", False),   # 질문이 아니라 답
    ("What is it?\nIt is a layer?", False),                   # 두 줄
    ("What is 배치 정규화?", False),                            # 한글이 남음
    ("What is " + "very " * 30 + "long?", False),             # 짧은 질문에 120자를 넘김
    ("", False),
    # 한 문장짜리 부탁도 받는다
    ("Explain batch normalization.", True),
    ("Please describe batch normalization", True),
    ("Compare batch normalization and layer normalization.", True),
    ("List the types of normalization.", True),
    ("Explain batch normalization. It normalizes activations.", False),   # 부탁 뒤에 답을 붙임
    ("Explain batch normalization.\nIt normalizes activations.", False),
    ("Explain 배치 정규화.", False),
    ("Explain " + "very " * 30 + "long things.", False),
    ("Explained variance is a ratio.", False),                # 부탁이 아니라 답
    ("List comprehension is a concise way to build a list.", False),
])
def test_영어_질문이나_부탁_한_문장만_검색어로_받는다(text, ok):
    assert chain.is_english_question(text, "배치 정규화") is ok


def test_긴_질문은_원문의_네_배까지_받는다():
    text = "What is " + "very " * 30 + "long?"
    assert chain.is_english_question(text, "가" * 50)


# ---------------- 번역하고 다시 찾기 ----------------

def test_못_찾은_한국어_질문은_영어로_바꿔_한_번_더_찾는다(ask):
    store, answerer = EnglishStore(), FakeLLM("배치 정규화는 ...")

    res = ask("배치 정규화가 뭐야?", translator=FakeLLM(ENGLISH), store=store, answer=answerer)

    assert store.queries == ["배치 정규화가 뭐야?", ENGLISH]
    assert res.kind == "answer" and res.sources == [SOURCE]
    # 답변은 영어로 옮긴 질문이 아니라 원래 질문에 한다 — 그래야 한국어로 답한다
    assert answerer.prompts[0][-1].content == "배치 정규화가 뭐야?"


@pytest.mark.parametrize("text", ["배치 정규화 설명해줘", "배치 정규화"])
def test_부탁과_낱말도_영어_질문으로_바꿔_찾는다(ask, text):
    store, translator = EnglishStore(), FakeLLM(ENGLISH)

    res = ask(text, translator=translator, store=store)

    assert translator.prompts[0][-1].content == f"<question>{text}</question>"
    assert store.queries == [text, ENGLISH]
    assert res.sources == [SOURCE]


def test_번역이_검사에서_떨어지면_한_번_다시_시킨다(ask):
    store, translator = EnglishStore(), FakeLLM("배치 정규화는 층의 입력을 맞춘다", ENGLISH)

    res = ask("배치 정규화가 뭐야?", translator=translator, store=store)

    assert len(translator.prompts) == 2 and store.queries[-1] == ENGLISH
    assert res.sources == [SOURCE]


def test_영어_질문은_번역하지_않고_영어로_없다고_답한다(ask):
    store, translator = EnglishStore(has_answer=False), FakeLLM(ENGLISH)

    res = ask("How do I cook pasta?", translator=translator, store=store)

    assert translator.prompts == [] and len(store.queries) == 1
    assert res.answer == NO_CONTEXT_ANSWER_EN and res.kind == "plain"


def test_이어_묻기는_앞_질문을_붙여_옮긴다(ask):
    translator = FakeLLM("What is dropout?", "What is dropout and why does it work?")

    ask("드롭아웃이 뭐야?", "왜 효과가 있어?", translator=translator)

    assert translator.prompts[1][-1].content == "<question>드롭아웃이 뭐야? 왜 효과가 있어?</question>"


def test_없다고_답한_뒤에도_이어_묻기는_앞_질문을_붙인다(ask):
    store = EnglishStore(has_answer=False)

    ask("드롭아웃이 뭐야?", "왜 효과가 있어?", translator=FakeLLM(ENGLISH), store=store)

    assert store.queries[2] == "드롭아웃이 뭐야? 왜 효과가 있어?"


# ---------------- 없다는 답과 번역 실패 ----------------

def test_영어로도_못_찾으면_없다고_답하고_출처와_버튼을_뺀다(ask):
    store, answerer = EnglishStore(has_answer=False), FakeLLM("불리면 안 된다")

    res = ask("된장찌개 끓이는 법 알려줘", translator=FakeLLM(ENGLISH), store=store, answer=answerer)

    assert res.answer == NO_CONTEXT_ANSWER
    assert res.kind == "plain" and res.sources == []   # 화면은 kind가 answer일 때만 버튼을 붙인다
    assert answerer.prompts == []


@pytest.mark.parametrize("sentence", [NO_CONTEXT_ANSWER, NO_CONTEXT_ANSWER_EN + "\n"])
def test_찾은_문단에_답이_없다고_해도_출처와_버튼을_뺀다(ask, sentence):
    res = ask("배치 정규화가 뭐야?", translator=FakeLLM(ENGLISH), answer=sentence)

    assert res.kind == "plain" and res.sources == [] and "출처" not in res.answer


def test_일부만_없다고_한_답은_출처를_유지한다(ask):
    res = ask("배치 정규화가 뭐고 누가 만들었어?", translator=FakeLLM(ENGLISH),
              answer=f"배치 정규화는 ... 만든 사람은 {NO_CONTEXT_ANSWER}")

    assert res.kind == "answer" and res.sources == [SOURCE]


@pytest.mark.parametrize("reply, calls", [
    (RuntimeError("429 Too Many Requests"), 1),
    ("Batch normalization normalizes activations.", 2),   # 검사에서 두 번 다 떨어짐
])
def test_번역에_실패하면_없다고_답하지_않고_오류로_알린다(ask, monkeypatch, reply, calls):
    backup = FakeLLM(ENGLISH)
    monkeypatch.setattr(chain, "build_exaone_fallback_llm", lambda: backup)
    store, translator = EnglishStore(), FakeLLM(reply)

    with pytest.raises(HTTPException) as error:   # 화면은 500이면 오류 문구와 "다시 보내기"를 보여 준다
        ask("배치 정규화가 뭐야?", translator=translator, store=store)

    assert error.value.status_code == 500
    assert len(translator.prompts) == calls and len(store.queries) == 1
    assert backup.prompts == []   # 예비 모델로 넘어가지 않는다


def test_번역이_늦으면_기다리지_않고_오류로_알린다(ask, monkeypatch):
    class Slow(FakeLLM):
        def invoke(self, messages):
            time.sleep(1)
            return super().invoke(messages)

    monkeypatch.setattr(chain, "TRANSLATE_TIMEOUT", 0.1)

    with pytest.raises(HTTPException) as error:
        ask("배치 정규화가 뭐야?", translator=Slow(ENGLISH))

    assert error.value.status_code == 500
    (span,) = _rows("node_spans", "translate")
    assert span["latency_ms"] < 1000
    # 포기한 호출이 다음 테스트의 DB에 기록하지 않게 끝날 때까지 기다린다
    for thread in threading.enumerate():
        if thread.name == "llm-deadline":
            thread.join()


def test_다시_보내면_앞_질문을_붙이지_않고_원래_질문으로_찾는다(ask):
    """실패한 질문도 대화에는 남는다. 다시 보낸 같은 질문에 그것이 붙으면 같은 말로 두 번 찾게 된다."""
    store = EnglishStore()
    with pytest.raises(HTTPException):
        ask("배치 정규화 설명해줘", translator=FakeLLM(RuntimeError("번역 모델 오류")), store=store)

    res = ask("배치 정규화 설명해줘", translator=FakeLLM(ENGLISH), store=store)   # 같은 대화(t1)에 다시 보낸다

    assert store.queries == ["배치 정규화 설명해줘", "배치 정규화 설명해줘", ENGLISH]
    assert res.sources == [SOURCE]


# ---------------- 기록 ----------------

def test_번역_단계의_횟수와_시간이_대화와_단계_이름으로_남는다(ask):
    """번역은 시간 제한 때문에 새 스레드에서 돈다. 거기서도 어느 대화의 어느 단계인지 남아야 한다."""
    ask("배치 정규화가 뭐야?", translator=FakeLLM("한글 답", ENGLISH))

    (span,) = _rows("node_spans", "translate")
    assert span["thread_id"] == "t1" and span["turn_id"]
    assert [call["thread_id"] for call in _rows("llm_calls", "translate")] == ["t1", "t1"]
