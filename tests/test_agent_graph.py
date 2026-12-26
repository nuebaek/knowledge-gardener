"""세션 경계 시나리오 — 입구(mode)와 버튼(action)으로 나뉜 대화가 무너지지 않는지 본다.

오너 QA에서 무너졌던 대화를 그대로 남긴 것이다. 아래는 원래의 머리말:

에이전트 그래프의 '전이'를 검사하는 통합 테스트.

단위 테스트(test_study_session.py)가 기록 로직을, 여기서는 그 기록이 그래프·서비스 경로를
타고 나갈 때(라우팅, 응답 조립)를 검사한다. LLM은 전부 가짜라 결정적이고, 임베딩/벡터스토어도
안 탄다(qa_graph를 주입하므로).
"""
import pytest
from langchain_core.messages import AIMessage

from app.core import catalog
from app.domain.rubric import recall_question
from app.rag.graph import build_agent_graph
from app.schemas.rag import DimScore, RubricResult, TopicList
from app.services.rag_service import converse


# ---------------- 가짜 LLM ----------------

class _Structured:
    """with_structured_output(TopicList)이 돌려주는 러너. 큐가 비면 마지막 값을 반복한다."""

    def __init__(self, queue):
        self.queue = list(queue)

    def invoke(self, messages):
        return self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]


class _TurnResults:
    """with_structured_output(RubricResult)이 돌려주는 러너 — study_turn(판정 1회 호출)용.
    verdict는 순서대로 소비한다(마지막은 반복). 질문 문장은 decide()가 코드로 만든다."""

    def __init__(self, verdicts):
        self.verdicts = list(verdicts)

    def invoke(self, messages):
        verdict = self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
        # verdict 라벨을 같은 결과가 나오는 루브릭 관찰값으로 바꾼다(깊이 4 = 통과).
        score = 0 if verdict == "skip" else 2
        dims = {k: DimScore(evidence="", score=score if k in ("definition", "mechanism") else 0)
                for k in ("definition", "mechanism", "application", "connection")}
        return RubricResult(skipped=verdict == "skip", hedged=verdict == "partial", **dims)


class FakeLLM:
    """구조화 출력(TopicList, RubricResult) 갈래를 한 객체로 흉내낸다. 갈래 구분은 실제로 들어온
    스키마로 하므로, 배선이 어긋나면 여기서 드러난다. 질문은 전부 코드 템플릿이라 이 fake를 안 탄다."""

    def __init__(self, *, topics=(), umbrella="", verdicts=("explained",)):
        self.topics = list(topics)
        self.umbrella = umbrella
        self.verdicts = list(verdicts)

    def invoke(self, messages):
        return AIMessage("")   # 꼬리질문 작성기가 부르는 자리 — 빈 문장은 검사에서 탈락해 템플릿으로 떨어진다

    def with_structured_output(self, schema):
        if schema is TopicList:
            return _Structured([TopicList(topics=self.topics, umbrella=self.umbrella)])
        if schema is RubricResult:
            return _TurnResults(self.verdicts)
        raise AssertionError(f"예상하지 못한 스키마: {schema}")


class _FakeQAGraph:
    def invoke(self, payload):
        return {"answer": "합성곱은 ...", "sources": ["data/processed/convolutional-networks.md"]}


EXCERPT = ("레이어 캐시는 변경 없는 층을 다시 쓰는 것이다", "data/processed/docker.md")
RETRO = "오늘 도커 공부했어. 레이어 캐시, bind-mount"


@pytest.fixture
def make_graph(isolated_writer):
    def _build(excerpt=EXCERPT, **kwargs):
        return build_agent_graph(llm=FakeLLM(**kwargs), qa_graph=_FakeQAGraph(),
                                 judge_llm=FakeLLM(**kwargs),
                                 search_excerpt_fn=lambda topic, dim=None: excerpt)
    return _build


def _recall(graph, thread, text=RETRO, **kw):
    return converse(graph, text, thread, mode="recall", **kw)


def _start_session(graph, thread="s", topics=None):
    """회고 입력 → 주제 확인 카드 → 시작. 첫 질문 응답을 돌려준다."""
    card = _recall(graph, thread)
    assert card.awaiting_topic_confirm
    return _recall(graph, thread, "이 주제로 시작", selected_topics=topics)


def _attempts():
    with catalog._connect() as conn:
        return [tuple(r) for r in conn.execute("SELECT topic_label, verdict FROM attempts ORDER BY id")]


def _state(graph, thread):
    return graph.get_state({"configurable": {"thread_id": thread}}).values


TOPICS = dict(topics=["레이어 캐시", "bind-mount"], umbrella="Docker 배포")


# ---------------- 1. 새 대화에서 질의응답 ----------------

def test_새_대화에서_질의응답은_세션_없이_자료로_곧장_답한다(make_graph):
    graph = make_graph(**TOPICS)

    res = converse(graph, "합성곱이 뭐야", "q1", mode="qa")

    assert res.kind == "answer"
    assert res.answer == "합성곱은 ...\n\n(출처: data/processed/convolutional-networks.md)"
    assert res.sources == ["data/processed/convolutional-networks.md"]
    assert res.session is None and not res.awaiting_topic_confirm
    assert not _state(graph, "q1").get("pending")


def test_회고_입력은_주제_확인_카드로_이어진다(make_graph):
    graph = make_graph(**TOPICS)

    res = _recall(graph, "r1")

    assert res.awaiting_topic_confirm and res.topics == ["레이어 캐시", "bind-mount"]
    assert res.session is None   # 카드를 확인하기 전엔 세션이 아니다


def test_지어낸_주제로는_세션을_열지_않는다(make_graph):
    graph = make_graph(topics=["파인튜닝"])

    res = _recall(graph, "r2", "오늘 Transformers 공부했어")

    assert not res.awaiting_topic_confirm and not _state(graph, "r2").get("pending")
    assert "파인튜닝" not in res.answer


# ---------------- 2. 세션 중 "설명해줘" ----------------

def test_세션_중_지금_주제를_설명해달라면_힌트와_같다(make_graph):
    graph = make_graph(**TOPICS)
    first = _start_session(graph)
    assert first.answer == recall_question("레이어 캐시")[0]
    assert first.session.topic == "레이어 캐시" and (first.session.index, first.session.total) == (1, 2)

    res = _recall(graph, "s", "레이어 캐시 설명해줘")

    assert "레이어 캐시는 변경 없는 층" in res.answer      # 자료를 보여주고 내 말로 해보게 한다
    assert res.held and res.session.topic == "레이어 캐시"
    assert _attempts() == []                                 # 답이 아니라 채점도 기록도 없다
    assert _state(graph, "s")["ladder_step"] >= 2


def test_지시어뿐인_요청도_지금_주제로_본다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph)

    res = _recall(graph, "s", "그거 다시 알려줘")

    assert res.held and "레이어 캐시는 변경 없는 층" in res.answer and res.noted == []
    assert _state(graph, "s").get("noted") in (None, [])


# ---------------- 3. 세션 중 다른 개념 질문 ----------------

def test_세션_중_다른_개념을_물으면_메모하고_질문을_다시_보여준다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph)

    res = _recall(graph, "s", "어텐션 뭐야")

    assert "세션 끝나고 이어서 하자" in res.answer
    assert recall_question("레이어 캐시")[0] in res.answer   # 하던 질문이 그대로 다시 나온다
    assert res.held and res.session.topic == "레이어 캐시"
    assert _state(graph, "s")["noted"] == ["어텐션"]
    assert _attempts() == []


def test_질문으로_오인한_말은_답으로_채점하기로_보낼_수_있다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph)
    held = _recall(graph, "s", "어텐션 뭐야")
    assert held.held

    res = converse(graph, "어텐션 뭐야", "s", mode="recall", action="answer")

    assert not res.held and _attempts() and _attempts()[0][0] == "레이어 캐시"   # 판별을 건너뛰고 채점됐다


def test_물음표만_붙은_불확실한_답은_질문이_아니라_답이다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph)

    res = _recall(graph, "s", "층을 재사용하는 거 아닌가?")

    assert not res.held and len(_attempts()) == 1


# ---------------- 4. 새로고침 / 새 채팅 ----------------

def test_새_채팅은_이전_세션과_이어지지_않는다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph, "old")

    fresh = converse(graph, "합성곱이 뭐야", "new", mode="qa")

    assert fresh.kind == "answer" and fresh.session is None
    assert _state(graph, "old")["pending"] == ["레이어 캐시", "bind-mount"]   # 옛 스레드는 그대로 남을 뿐
    assert not _state(graph, "new").get("pending")


def test_낡은_버튼은_그래프를_돌리지_않고_알려준다(make_graph):
    graph = make_graph(**TOPICS)

    res = converse(graph, "힌트 볼래", "gone", mode="recall", action="hint")

    assert "진행 중인 세션이 없어요" in res.answer and _attempts() == []


# ---------------- 5. 모르겠어 · 다음 주제 · 끝내기 · 힌트 버튼 ----------------

def test_힌트_버튼은_한_칸_내려가_자료를_보여준다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph)

    res = converse(graph, "힌트 볼래", "s", mode="recall", action="hint")

    assert "레이어 캐시는 변경 없는 층" in res.answer and res.session.topic == "레이어 캐시"
    assert _attempts() == [] and _state(graph, "s")["shown_excerpt"] is True


def test_모르겠어는_자료를_보여주고_skip으로_기록해_씨앗으로_남긴다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph)

    res = converse(graph, "모르겠어", "s", mode="recall", action="skip")

    assert "자료에는 이렇게 있어" in res.answer and "레이어 캐시는 변경 없는 층" in res.answer
    assert recall_question("bind-mount")[0] in res.answer     # 다음 주제 질문
    assert res.recall == ["레이어 캐시"] and res.session.topic == "bind-mount"
    assert _attempts() == [("레이어 캐시", "skip")]


def test_모르겠어_때_자료가_없으면_없다고_말한다(make_graph):
    graph = make_graph(excerpt=("", ""), **TOPICS)
    _start_session(graph)

    res = converse(graph, "모르겠어", "s", mode="recall", action="skip")

    assert "문장은 없어" in res.answer and res.recall == ["레이어 캐시"]


def test_다음_주제는_기록도_씨앗도_없이_건너뛴다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph)

    res = converse(graph, "다음 주제로 갈래", "s", mode="recall", action="next")

    assert recall_question("bind-mount")[0] in res.answer
    assert res.recall == [] and _attempts() == []
    state = _state(graph, "s")
    assert state["skipped_topics"] == ["레이어 캐시"] and state["seedlings"] == []


def test_끝내기는_말하던_주제를_씨앗으로_안_다룬_주제는_따로_남기고_리포트를_만든다(make_graph, isolated_writer):
    graph = make_graph(**TOPICS)
    _start_session(graph)
    converse(graph, "층을 재사용해서", "s", mode="recall", action="answer")   # 얕은 답 하나
    done = _state(graph, "s")

    res = converse(graph, "세션 끝낼래", "s", mode="recall", action="end")

    assert res.kind == "report" and res.session is None
    assert "### 다루지 못한 주제" in res.answer and "bind-mount" in res.answer
    assert [d.type for d in res.saved_documents] == ["dailynote"] or done["answered"] == []


def test_손으로_친_그만은_끝내기와_같다(make_graph):
    graph = make_graph(**TOPICS)
    _start_session(graph)

    res = _recall(graph, "s", "그만")

    assert res.kind == "report" and res.session is None and not _state(graph, "s")["pending"]


# ---------------- 6. 세션 끝 리포트 자동 생성 ----------------

def _finish_session(graph, thread="s"):
    _start_session(graph, thread)
    _recall(graph, thread, "변경 없는 층을 재사용해서 빌드가 빨라져")
    return _recall(graph, thread, "호스트 디렉터리를 컨테이너에 그대로 붙이는 것")


def test_마지막_주제를_끝내면_묻지_않고_리포트를_저장한다(make_graph, isolated_writer):
    graph = make_graph(**TOPICS)

    last = _finish_session(graph)

    assert last.kind == "report" and "저장할까요" not in last.answer
    assert "### 설명한 것" in last.answer and "변경 없는 층을 재사용해서 빌드가 빨라져" in last.answer
    assert [d.type for d in last.saved_documents] == ["dailynote"]
    saved = (isolated_writer / "dailynote" / last.saved_documents[0].file_name).read_text(encoding="utf-8")
    assert "호스트 디렉터리를 컨테이너에 그대로 붙이는 것" in saved
    assert last.session is None and _state(graph, "s")["pending"] == []


def test_리포트에_빠진_차원과_자료_발췌와_메모한_개념이_담긴다(make_graph, isolated_writer):
    graph = make_graph(**TOPICS)
    _start_session(graph)
    _recall(graph, "s", "어텐션 뭐야")                       # 메모
    converse(graph, "모르겠어", "s", mode="recall", action="skip")
    last = converse(graph, "그만", "s", mode="recall", action="end")

    assert "### 다시 꺼내볼 것" in last.answer and "빠진 것: 정의, 원리" in last.answer
    assert '자료: "레이어 캐시는 변경 없는 층을 다시 쓰는 것이다" (data/processed/docker.md)' in last.answer
    assert "### 메모한 개념" in last.answer and last.noted == ["어텐션"]


def test_같은_이름의_리포트는_덮어쓰지_않고_번호를_붙인다(make_graph, isolated_writer):
    graph = make_graph(**TOPICS)

    first = _finish_session(graph, "a")
    second = _finish_session(graph, "b")

    names = {first.saved_documents[0].file_name, second.saved_documents[0].file_name}
    assert len(names) == 2 and any(n.endswith("-2.md") for n in names)


def test_기록할_설명이_없으면_파일을_만들지_않는다(make_graph, isolated_writer):
    graph = make_graph(**TOPICS)
    _start_session(graph)

    res = converse(graph, "그만", "s", mode="recall", action="end")

    assert res.kind == "report" and res.saved_documents == []


# ---------------- 7. 질의응답 → 내 말로 설명해보기 ----------------

def test_질의응답_답에서_바로_인출_세션을_시작한다(make_graph):
    graph = make_graph(**TOPICS)
    converse(graph, "RoPE가 뭐야", "q", mode="qa")

    res = converse(graph, "RoPE 내 말로 설명해볼게", "q", mode="recall",
                   action="explain_this", topic="RoPE가 뭐야")

    assert res.answer == recall_question("RoPE")[0]          # 주제 추출 없이, 카드 없이 곧장 첫 질문
    assert res.session.topic == "RoPE" and not res.awaiting_topic_confirm
    follow = _recall(graph, "q", "회전으로 위치를 넣는 방식이야")   # 이제 입력창의 말은 답이다
    assert len(_attempts()) == 1 and not follow.held


def test_주제를_못_떼면_세션을_열지_않고_직접_말해달라고_한다(make_graph):
    graph = make_graph(**TOPICS)

    res = converse(graph, "그 긴 질문을 내 말로 설명해볼게", "q", mode="recall",
                   action="explain_this", topic="트랜스포머에서 위치 정보를 넣는 여러 방식은 어떻게 다른지 알려줘")

    assert res.session is None and "직접 말해줄래요" in res.answer


# ---------------- 질의응답 후속 질문 ----------------

def test_짧은_후속_질문은_직전_질문을_붙여_검색한다(isolated_writer):
    asked = []

    class _Spy(_FakeQAGraph):
        def invoke(self, payload):
            asked.append(payload["question"])
            return super().invoke(payload)

    fake = FakeLLM()
    graph = build_agent_graph(llm=fake, qa_graph=_Spy(), judge_llm=fake)

    converse(graph, "합성곱이 뭐야", "f", mode="qa")
    converse(graph, "그건 왜?", "f", mode="qa")
    converse(graph, "이번에는 전혀 다른 긴 질문을 해 볼게요 어텐션이 뭔가요", "f", mode="qa")

    assert asked == ["합성곱이 뭐야", "합성곱이 뭐야 그건 왜?", "이번에는 전혀 다른 긴 질문을 해 볼게요 어텐션이 뭔가요"]


# ---------------- 리포트 뒤 마인드맵 ----------------

def test_리포트_뒤_마인드맵_버튼은_그_리포트로_마인드맵을_만든다(make_graph, monkeypatch):
    from app.services import rag_service
    seen = []
    monkeypatch.setattr(rag_service, "generate_mindmap_plaintext",
                        lambda docs: seen.append(docs) or "- 레이어 캐시")
    graph = make_graph(**TOPICS)
    report = _finish_session(graph, "m")

    res = converse(graph, "마인드맵 보기", "m", mode="recall", action="mindmap")

    assert res.mindmap_plaintext == "- 레이어 캐시" and seen == [[report.answer]]


def test_리포트가_없으면_마인드맵을_만들지_않는다(make_graph):
    res = converse(make_graph(**TOPICS), "마인드맵 보기", "none", mode="qa", action="mindmap")

    assert res.mindmap_plaintext is None and "리포트가 아직 없어요" in res.answer


def test_화면_파일은_브라우저가_매번_변경_여부를_확인한다():
    """Cache-Control이 없으면 브라우저가 옛 app.js·style.css를 계속 써서 새 버튼이 안 눌린다."""
    from fastapi.testclient import TestClient
    from app.main import app

    for path in ("/", "/app.js", "/style.css"):
        assert TestClient(app).get(path).headers["cache-control"] == "no-cache", path
