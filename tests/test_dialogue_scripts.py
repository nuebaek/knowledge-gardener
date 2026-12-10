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


def _obs(depth=(0, 0, 0, 0), skipped=False, hedged=False, evidence=("", "", "", ""),
         on_topic=True):
    (d, m, a, c), (de, me, ae, ce) = depth, evidence
    return RubricResult(
        skipped=skipped, hedged=hedged, on_topic=on_topic,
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


# 오너가 2026-12-10에 로컬에서 겪은 RoPE 대화. 판정 관찰값은 그 세션의 attempts 4~7행에
# 저장된 rubric_json 그대로이고, 학습자 발화도 그 행의 wording에서 왔다. 자료에는 RoPE
# 문서가 없어서 발췌는 없다.
ROPE_TURNS = [
    ("음 일단 트랜스포머에서 positional encoding을 해야해. 위치 정보가 있어야 문장의 의미를 알 수 있으니까.\n"
     "그 위치 인코딩을 하는 방법 중에 하나로, 다른 절대 위치 상대 위치 인코딩도 있지만 이 rope는 "
     "회전으로 해서 절대와 상대의 장점을 합친 방법론으로 알고 있어",
     _obs(depth=(1, 2, 0, 1), hedged=True,
          evidence=("위치 정보가 있어야 문장의 의미를 알 수 있으니까.",
                    "회전으로 해서 절대와 상대의 장점을 합친 방법론으로", "",
                    "다른 절대 위치 상대 위치 인코딩도 있지만"))),
    ("그니까 그 의미를 차원으로 해서 인코딩 임베딩을 하잖아 queen, king, woman, man 매핑하는게 임베딩해서 이해를 하구\n"
     "절대로 하면 길이는 비교적 더 짧게 할 수 있지만 관계적으로는 큰 장점이 없고 상대로 하면 "
     "서로 관계를 알 수 있어서 좋은데 길이가 길어짐",
     _obs(depth=(1, 1, 1, 1), hedged=True,
          evidence=("그니까 그 의미를 차원으로 해서 인코딩 임베딩을 하잖아 queen, king, woman, man 매핑하는게 "
                    "임베딩해서 이해를 하구",
                    "그 위치 인코딩을 하는 방법 중에 하나로", "절대로 하면 길이는 비교적 더 짧게 할 수 있지만",
                    "다른 절대 위치 상대 위치 인코딩도 있지만"))),
    ("잘모르겠ㅇ", _obs(skipped=True, hedged=True, on_topic=False)),
    ("위치 인코딩 방법 중 한 종류로, 차원을 회전시켜서 관계적인 위치를 상대적으로 더 잘 이해시키는 방법론",
     _obs(depth=(2, 2, 1, 1),
          evidence=("위치 인코딩 방법 중 한 종류로, 차원을 회전시켜서 관계적인 위치를 상대적으로 더 잘 "
                    "이해시키는 방법론", "차원을 회전시켜서", "", ""))),
]


def test_the_rope_dialogue_the_owner_had_without_any_material():
    """자료에 없는 주제에서 포기했을 때 — 되묻지 않고, 없다고 말하고, 🌱로 남긴다."""
    d = Dialogue(["RoPE", "ALiBi"], [obs for _, obs in ROPE_TURNS], excerpt=("", ""))
    said = [d.say(text) for text, _ in ROPE_TURNS]

    assert not d.repeated
    # 1칸 인용은 조사로 끝나지 않는다("방법론으로"라고 → "방법론"이라고)
    assert '"회전으로 해서 절대와 상대의 장점을 합친 방법론"이라고' in said[0]
    # 2칸 힌트는 읽을 수 없는 조각을 인용하지 않는다 — 인용을 빼고 좁힌 질문만 한다
    assert "queen" not in said[1] and "…" not in said[1]
    # 포기에 "딴 얘기 같아"로 되묻지 않는다. 자료에 없으니 없다고 말하고 넘어간다
    assert "다른 얘기 같아" not in said[2]
    assert followup.NO_MATERIAL_MESSAGE in said[2]
    assert [s["topic"] for s in d.state["seedlings"]] == ["RoPE"]
    # 자료를 보여준 적이 없으니 다음 주제의 통과는 "도움 받아 통과"가 아니다
    assert "자료를 보고 정리했네" not in said[3]
    assert [a["topic"] for a in d.state["answered"]] == ["ALiBi"]
    assert [s["topic"] for s in d.state["seedlings"]] == ["RoPE"]


def test_an_off_topic_answer_does_not_use_up_a_ladder_rung():
    """딴 얘기에는 사다리를 내리지 않고 되묻는다 — 그 칸의 질문은 아직 하지 않았으니까."""
    d = Dialogue(["RoPE", "ALiBi"],
                 [_obs(depth=(1, 0, 0, 0), evidence=("위치인코딩의 종류", "", "", "")),
                  _obs(depth=(0, 0, 0, 0), on_topic=False),
                  _obs(depth=(0, 0, 0, 0), on_topic=False)],
                 excerpt=("Query와 Key를 회전시켜 상대 위치를 담는다.", "week-06.md"))

    d.say("RoPE는 위치인코딩의 종류야")
    assert d.state["ladder_step"] == 1
    a2 = d.say("어제 점심에 뭐 먹었는지 얘기하자면")
    assert "다른 얘기 같아" in a2
    assert d.state["ladder_step"] == 1        # 칸이 올라가지 않았다
    a3 = d.say("아무튼 그 식당이 맛있었어")
    assert a3 != a2                            # 같은 되물음을 두 번 하지 않는다
    assert d.state["ladder_step"] == 2         # 두 번째부터는 사다리를 내려간다


def test_a_pass_right_after_the_material_hint_counts_as_assisted():
    """자료 발췌를 보여준 뒤의 통과는 2칸이어도 "도움 받아 통과"다 — 칸 번호가 기준이 아니다."""
    d = Dialogue(["RoPE", "ALiBi"],
                 [_obs(depth=(1, 0, 0, 0), evidence=("위치인코딩의 종류", "", "", "")),
                  _obs(depth=(1, 0, 0, 0), evidence=("위치인코딩의 종류", "", "", "")),
                  _obs(depth=(2, 2, 0, 0), evidence=("회전시켜 상대 위치를 담는다", "회전시켜", "", ""))],
                 excerpt=("Query와 Key를 회전시켜 상대 위치를 담는다.", "week-06.md"))

    d.say("RoPE는 위치인코딩의 종류야")
    hinted = d.say("음 위치를 넣는 방법이라는 것 말고는 모르겠는데")
    assert "자료에는" in hinted                                    # 2칸에서 자료를 보여줬다
    passed = d.say("Query와 Key를 회전시켜 상대 위치를 담는다는 거야")

    assert "자료를 보고 정리했네" in passed
    assert [s["topic"] for s in d.state["seedlings"]] == ["RoPE"]   # 🌱도 같이 심긴다
    assert [a["topic"] for a in d.state["answered"]] == ["RoPE"]
