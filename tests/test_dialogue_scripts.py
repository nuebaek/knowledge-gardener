"""대본 대화 — 사용자가 12월 10일에 실제로 겪은 두 대화를 그대로 다시 돌린다.

여기서 고정하는 것은 하나다: **같은 질문이 두 번 나오지 않는다.** 그 밖에 넘어갈 때
피드백이 붙는지, "설명했잖아"를 알아듣는지, "몰라"에 바로 넘기지 않는지, 자료가 없으면
지어내지 않는지도 같은 대본에서 본다.

판정 LLM은 턴마다 미리 정한 관찰값을 내는 가짜다 — 질문 문장이 코드·템플릿에서 나오는지
보려는 것이라 실제 모델을 태우면 오히려 흔들린다. 꼬리질문 문장을 쓰는 LLM도 가짜이고,
기본값은 "검사기에서 떨어지는 문장"이다(= 템플릿 폴백, 품질 하한선).
"""
from langchain_core.messages import AIMessage, HumanMessage

from app.domain import followup
from app.rag.nodes import make_study_node
from app.schemas.rag import DimScore, RubricResult


def _obs(depth=(0, 0, 0, 0), skipped=False, hedged=False, evidence=("", "", "", "")):
    (d, m, a, c), (de, me, ae, ce) = depth, evidence
    return RubricResult(
        skipped=skipped, hedged=hedged, on_topic=True,
        definition=DimScore(evidence=de, score=d), mechanism=DimScore(evidence=me, score=m),
        application=DimScore(evidence=ae, score=a), connection=DimScore(evidence=ce, score=c),
    )


class _Judge:
    def __init__(self, observations):
        self.queue = list(observations)
        self.seen = []          # 판정에 실제로 넘어간 설명 — 내용이 버려지지 않았는지 본다

    def invoke(self, messages):
        self.seen.append(" ".join(getattr(m, "content", str(m)) for m in messages))
        return self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]


class _LLM:
    """judge 스키마는 큐를 내고, 그 밖의 호출(꼬리질문 문장 쓰기)은 writer가 받는다."""

    def __init__(self, observations, writer=None):
        self._judge = _Judge(observations)
        self._writer = writer or (lambda messages: AIMessage("음 그건 좀 더 설명이 필요해."))

    def with_structured_output(self, schema):
        return self._judge

    def invoke(self, messages, **kwargs):
        return self._writer(messages)


class Dialogue:
    """한 스레드를 턴 단위로 돌리고 봇 발화를 모은다."""

    def __init__(self, topics, observations, *, excerpt=("", ""), writer=None):
        llm = _LLM(observations, writer)
        node, *_ = make_study_node(llm, llm,
                                   search_sources=lambda t: [], search_excerpt=lambda t: excerpt)
        self.node = node
        self.judged = llm._judge.seen
        first, dims = followup.FRAMES, None
        from app.domain.rubric import recall_question
        question, dims = recall_question(topics[0])
        self.state = {
            "messages": [HumanMessage("오늘 공부한 거 정리해줘"), AIMessage(question)],
            "pending": list(topics), "answered": [], "seedlings": [],
            "required_dims": list(dims), "ladder_step": 0,
        }
        self.said = [question]

    def say(self, text: str) -> str:
        self.state["messages"] = self.state["messages"] + [HumanMessage(text)]
        out = self.node(self.state)
        self.state = {**self.state, **out,
                      "messages": self.state["messages"] + list(out.get("messages") or [])}
        answer = out["messages"][0].content if out.get("messages") else ""
        self.said.append(answer)
        return answer

    @property
    def repeated(self) -> bool:
        """봇이 사실상 같은 질문을 두 번 했는가."""
        return any(followup.similarity(a, b) >= followup.DUP_THRESHOLD
                   for i, a in enumerate(self.said) for b in self.said[i + 1:])


# ---------------- 대화 1: 셀프 어텐션 ("설명했잖아" 포함) ----------------

def test_self_attention_dialogue_never_repeats_a_question():
    """예전 흐름: 1·2번째 꼬리질문이 글자까지 같았고, "설명했는데 방금"에 그냥 넘어갔다."""
    d = Dialogue(
        ["셀프 어텐션", "멀티 헤드 어텐션"],
        [
            _obs(depth=(2, 1, 0, 0), evidence=("토큰 간 관계성을 계산", "", "", "")),  # 1칸으로
            _obs(depth=(2, 1, 0, 0), evidence=("토큰 간 관계성을 계산", "", "", "")),  # 2칸으로
            _obs(depth=(2, 1, 0, 0), evidence=("토큰 간 관계성을 계산", "", "", "")),  # 3칸으로
            _obs(depth=(2, 2, 0, 0), evidence=("q, k, v 행렬이 생성된다", "", "", "")),  # 통과
        ],
        excerpt=("Query와 Key의 내적으로 각 토큰 쌍의 유사도를 구한다.", "week-05-attention.md"),
    )

    a1 = d.say("셀프어텐션은 문장 안에서 토큰 간 관계성을 계산해서 다음 단어를 예측할 수 있도록 하는 메커니즘")
    a2 = d.say("각각의 관계성을 계산하고 그 계산을 할 때에 있어서 q, k, v 행렬이 생성된다!")
    a3 = d.say("설명했는데 방금")
    a4 = d.say("아 q랑 k 내적해서 점수 내고 그걸 v에 섞는 거구나")

    assert not d.repeated                      # ← 사용자가 겪은 그 문제
    assert a2 != a1
    # "설명했잖아"는 먼저 인정하고, 그 다음 질문은 자료 발췌를 출처와 함께 보여준다
    assert a3.startswith("아, 맞다")
    assert "week-05-attention.md" in a3 and "Query와 Key의 내적" in a3
    # 넘어갈 때 맞은 것을 인용하고 다음 주제를 같은 메시지에서 묻는다
    assert '"q, k, v 행렬이 생성된다"까지는 나왔어' in a4
    assert "멀티 헤드 어텐션" in a4
    # 자료를 보고 설명해 통과한 것은 맨 통과가 아니다 — answered에도, 🌱에도 남는다
    assert d.state["answered"][0]["topic"] == "셀프 어텐션"
    assert d.state["seedlings"][0]["assisted"] is True


def test_content_free_reply_is_not_graded_as_an_explanation():
    """예전 흐름: "ㅇㅇ"이 누적 설명의 점수를 물려받아 설명으로 통과했다."""
    judge = _Judge([_obs(depth=(2, 1, 0, 0), evidence=("회전 방식", "", "", ""))])
    llm = _LLM([_obs(depth=(2, 1, 0, 0), evidence=("회전 방식", "", "", ""))])
    llm._judge = judge
    node, *_ = make_study_node(llm, llm, search_sources=lambda t: [],
                               search_excerpt=lambda t: ("", ""))
    state = {"messages": [HumanMessage("RoPE는 위치인코딩의 종류로, 회전 방식이야")],
             "pending": ["RoPE"], "answered": [], "seedlings": [],
             "required_dims": ["definition", "mechanism"], "ladder_step": 0}
    out = node(state)
    state = {**state, **out, "messages": state["messages"] + out["messages"]}

    before = len(judge.queue), out["ladder_step"]
    state["messages"] = state["messages"] + [HumanMessage("ㅇㅇ")]
    nudge = node(state)

    assert "아직 설명이 안 나왔어" in nudge["messages"][0].content
    assert "ladder_step" not in nudge            # 칸을 올리지도 내리지도 않는다
    assert nudge["empty_nudges"] == 1
    assert (len(judge.queue), before[1]) == before   # 판정을 부르지 않았다


# ---------------- 대화 2: RoPE ("몰라" 포함, 자료 없음) ----------------

def test_rope_dialogue_walks_down_the_ladder_on_dont_know():
    """예전 흐름: 주제가 "Rope에 대해 배웠어"였고 같은 꼬리질문이 두 번 왔다."""
    d = Dialogue(
        ["RoPE"],
        [_obs(depth=(2, 0, 0, 0), evidence=("위치인코딩의 종류", "", "", "")),
         _obs(depth=(0, 0, 0, 0))],
        excerpt=("토큰의 위치 m에 비례한 각도만큼 회전시키므로 내적에 상대 위치만 남는다.",
                 "week-06-positional-encoding.md"),
    )

    a1 = d.say("RoPE는 위치인코딩의 종류로, 회전 방식이야")
    a2 = d.say("몰라")
    a3 = d.say("잘 모르겠어")
    a4 = d.say("역시 모르겠어")

    assert not d.repeated
    assert a1 != a2 != a3
    # "몰라"에 바로 넘기지 않고 힌트 칸 -> 자료 발췌 칸으로 내려갔다
    assert "자료에는" in a2
    assert "week-06-positional-encoding.md" in a3 and "네 말로 설명해볼래" in a3
    # 마지막 칸까지 가고 나서 닫힌다 — 그리고 🌱로 남는다
    assert "RoPE" not in d.state["pending"]
    assert [s["topic"] for s in d.state["seedlings"]] == ["RoPE"]
    assert a4


def test_without_a_matching_excerpt_it_says_so_instead_of_making_one_up():
    d = Dialogue(["RoPE", "ALiBi"],
                 [_obs(depth=(2, 0, 0, 0), evidence=("위치인코딩의 종류", "", "", ""))],
                 excerpt=("", ""))

    d.say("RoPE는 위치인코딩의 종류로, 회전 방식이야")
    a2 = d.say("몰라")
    a3 = d.say("그래도 모르겠어")

    assert not d.repeated
    assert followup.NO_MATERIAL_MESSAGE in a3     # 지어낸 발췌 대신 없다고 말한다
    assert "ALiBi" in a3                          # 그리고 다음 주제로
    assert [s["topic"] for s in d.state["seedlings"]] == ["RoPE"]
    assert d.state["answered"] == []              # 도움 받아 통과도 아니다


def test_an_accepted_llm_question_is_what_the_learner_sees():
    """검사기를 통과한 LLM 문장은 그대로 나간다 — 템플릿은 하한선일 뿐이다."""
    written = "그 관계성을 무엇으로 계산하는 거야?"
    d = Dialogue(["셀프 어텐션"],
                 [_obs(depth=(2, 1, 0, 0), evidence=("토큰 간 관계성을 계산", "", "", ""))],
                 writer=lambda messages: AIMessage(written))
    assert d.say("셀프어텐션은 토큰 간 관계성을 계산하는 메커니즘") == written


def test_a_meta_reply_that_also_carries_content_keeps_the_content():
    """"아까 말했잖아" 뒤에 새 설명이 붙어 있으면 그건 메타가 아니라 답이다."""
    d = Dialogue(["셀프 어텐션", "멀티 헤드 어텐션"],
                 [_obs(depth=(2, 1, 0, 0), evidence=("토큰 간 관계성을 계산", "", "", "")),
                  _obs(depth=(2, 1, 0, 0), evidence=("q랑 k를 내적해서 점수를 내고", "", "", ""))])

    d.say("셀프어텐션은 토큰 간 관계성을 계산하는 메커니즘")
    answer = d.say("아까 말했잖아, q랑 k를 내적해서 점수를 내고 softmax 해서 v에 곱하는 거야")

    assert "softmax 해서 v에 곱하는" in d.judged[-1]          # 판정에 들어갔다
    assert "softmax 해서 v에 곱하는" in d.state["current_explanation"]   # 쌓였다
    assert answer.startswith("아, 맞다")                      # 인정은 그대로 붙는다
    assert not d.repeated
