import logging

from langchain_core.messages import AIMessage
from app.core import attempts, catalog, jobs, telemetry
from app.domain import excerpt as excerpt_text
from app.domain import followup, rubric, topics as topic_rules
from app.domain.rubric import recall_question
from app.rag.chain import (
    _extract_sources, apply_fallback, TOP_K, RELEVANCE_THRESHOLD, decide, observe_turn,
    bm25_search, rerank_docs, RERANK_POOL_K, has_hangul, make_followup_writer, to_english_question,
)
from app.rag.prompts import NO_CONTEXT_ANSWER, NO_CONTEXT_ANSWER_EN, TOPIC_EXTRACT_PROMPT
from app.rag.state import GraphState, StudySessionState
from app.rag.study_session import (
    apply_verdict, build_report, flatten_conversation, is_complete, new_session,
)
from app.schemas.rag import RubricObservation, RubricResult, DimScore, TurnResult, TopicList
from app.writer.writer import write_session_report

logger = logging.getLogger(__name__)

# 번역에 실패해 영어 자료를 찾아보지 못한 답 — 자료에 없다고 단정하지 않는다.
ENGLISH_UNCHECKED_ANSWER = "영어 자료까지는 확인하지 못했어요."
NO_TOPIC_MESSAGE = "정리할 학습 주제를 찾지 못했어요. 뭘 공부했는지 조금 더 말해줄래요?"
# judge가 전부 실패한 턴 — 답은 저장됐고 판정만 뒤로 밀렸다는 걸 사용자에게 그대로 말한다.
JUDGE_UNAVAILABLE_MESSAGE = "답은 저장했어요. 판정이 지금 안 돼서 나중에 다시 할게요."


def _last_question(messages) -> str:
    """사용자가 답한 그 질문. 마지막 발화(사용자 답) 앞의 가장 최근 AI 발화다."""
    for m in reversed(messages[:-1]):
        if isinstance(m, AIMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


FOLLOWUP_MAX_LEN = 15
FOLLOWUP_LEADS = ("그거", "그건", "그게", "이거", "이건", "저거", "왜", "어떻게")


def _with_previous_question(messages) -> str:
    """"그건 왜?"처럼 앞 질문에 기대는 짧은 질문이면 검색어 앞에 직전 질의응답 질문을 붙인다(LLM 없이)."""
    question = messages[-1].content
    if len(messages) < 3 or not (len(question.strip()) <= FOLLOWUP_MAX_LEN
                                 or question.strip().startswith(FOLLOWUP_LEADS)):
        return question
    last_ai, previous = messages[-2], messages[-3]
    # answer는 근거를 찾은 답, plain은 자료에 없다는 답 — 둘 다 질의응답의 답이다
    if isinstance(last_ai, AIMessage) and last_ai.additional_kwargs.get("kind") in ("answer", "plain"):
        return f"{previous.content} {question}"
    return question


def make_qa_node(qa_graph):
    """질의응답 입구 — 도구를 고르는 LLM 없이 질문을 곧장 자료 검색 그래프로 보낸다."""
    def qa_node(state: StudySessionState):
        result = qa_graph.invoke({"question": _with_previous_question(state["messages"])})
        sources = result.get("sources", [])
        if sources:
            text, kind = f"{result['answer']}\n\n(출처: {', '.join(sources)})", "answer"
        else:
            # 자료에 없다는 답 — plain이면 화면이 출처도 "이거 내 말로 설명해보기" 버튼도 붙이지 않는다
            text, kind = result["answer"], "plain"
        return {"sources": [sources], "messages": [AIMessage(text, additional_kwargs={"kind": kind})]}

    return qa_node


def make_nodes(vectorstore, prompt, llm, translate_llm, bm25=None, bm25_docs=None, reranker=None,
               get_revision=None):
    """get_revision이 있으면 검색 때마다 그 시점의 활성 리비전을 읽는다. 자료를 넣어 새 리비전이
    활성이 돼도 재시작 없이 새 색인을 보게 하려는 것이다. 없으면 넘겨받은 검색기를 그대로 쓴다."""
    llm = apply_fallback(llm)

    def retrieve_node(state: GraphState):
        vs, bm, bm_docs = vectorstore, bm25, bm25_docs
        if get_revision is not None:
            revision = get_revision()
            vs, bm, bm_docs = (revision.vectorstore, revision.bm25, revision.docs) if revision else (None, None, [])
        if vs is None:
            # 활성 리비전이 없는 사용자 — 찾을 코퍼스가 없으니 근거 0건.
            # generate_node가 이 상태를 "자료에 없다"로 답한다.
            return {"document": [], "doc_scores": []}

        question = state.get("english_question") or state["question"]

        if reranker is not None and bm is not None:
            dense_hits = vs.similarity_search(question, k=RERANK_POOL_K)
            bm25_hits = bm25_search(bm, bm_docs, question, RERANK_POOL_K)
            docs, scores = rerank_docs(reranker, question, dense_hits, bm25_hits, TOP_K)
            return {"document": docs, "doc_scores": scores}

        results = vs.similarity_search_with_relevance_scores(question, k=TOP_K)
        return {
            "document": [doc for doc, _ in results],
            "doc_scores": [score for _, score in results],
        }

    def generate_node(state: GraphState):
        if not state["document"]:
            # 재검색까지 실패해 근거가 0개 — 빈 컨텍스트로 LLM을 부르면 비용·지연만 들고 환각 위험.
            if not has_hangul(state["question"]):
                answer = NO_CONTEXT_ANSWER_EN
            elif state.get("english_question"):
                answer = NO_CONTEXT_ANSWER
            else:
                answer = ENGLISH_UNCHECKED_ANSWER
            return {"answer": answer, "sources": []}
        context = "\n\n".join(d.page_content for d in state["document"])
        messages = prompt.invoke({"context": context, "question": state["question"]}).to_messages()
        response = llm.invoke(messages)
        # 문단은 찾았지만 답이 될 내용은 없었다 — 근거로 쓰지 않은 문서를 출처로 보이지 않는다.
        no_answer = response.content.strip() in (NO_CONTEXT_ANSWER, NO_CONTEXT_ANSWER_EN)
        return {
            "answer": response.content,
            "sources": [] if no_answer else _extract_sources(state["document"]),
        }

    def grade_docs_node(state: GraphState):
        top_score = max(state["doc_scores"], default=0.0)  # 후보 0개(빈 코퍼스 등)면 관련 없음
        is_relevant = top_score > RELEVANCE_THRESHOLD
        logger.debug("grade_docs top_score=%.3f threshold=%s -> is_relevant=%s", top_score, RELEVANCE_THRESHOLD, is_relevant)
        # top-1만 통과 기준으로 쓰고 나머지 top-k를 그대로 컨텍스트/출처에 흘려보내면,
        # 2~5등처럼 threshold 밑인 문서까지 답변 근거·출처로 섞여 들어간다 — 문서 단위로 다시 거른다.
        kept = [(d, s) for d, s in zip(state["document"], state["doc_scores"]) if s > RELEVANCE_THRESHOLD]
        return {
            "is_relevant": is_relevant,
            "document": [d for d, _ in kept],
            "doc_scores": [s for _, s in kept],
        }

    def translate_node(state: GraphState):
        return {"english_question": to_english_question(translate_llm, state["question"])}

    return retrieve_node, generate_node, grade_docs_node, translate_node


def _merge_best(best, observation) -> dict[str, int]:
    """이 주제에서 차원별로 지금까지 받은 가장 높은 점수. 딴 얘기 점수는 이 주제의 것이 아니다."""
    merged = dict(best or {})
    if getattr(observation, "on_topic", True):
        for d, sc in observation.scores().items():
            merged[d] = max(merged.get(d, 0), sc)
    return merged


def _still_weak(dims, best) -> list[str]:
    """요구 차원 중 아직 2점에 닿은 적 없는 것. 멘트·기록·리포트가 모두 이 기준을 쓴다."""
    return [d for d in rubric.required_dims(dims) if (best or {}).get(d, 0) < rubric.PASS_SCORE]


def make_study_node(judge_llm, gen_llm, search_excerpt=None):
    topic_extractor = apply_fallback(gen_llm, lambda m: m.with_structured_output(TopicList))
    write_followup = make_followup_writer(gen_llm)
    find_excerpt = search_excerpt if search_excerpt is not None else (lambda topic, dim=None: ("", ""))

    def _ask(topic, step, dim, *, quote, learner_words, asked, on_reject=None, weak=()):
        """사다리 한 칸의 질문. (문장, 누가 썼나, 발췌 출처, 발췌를 보여줬나).

        문장이 None이면 "3칸인데 자료에 해당 대목이 없다" — 지어내지 않고 넘어간다.
        힌트와 발췌는 학습자가 올린 자료에서만 나온다(모델 지식은 쓰지 않는다).
        발췌는 어디서 오든 마크다운을 걷어낸 문장만 쓴다 — 정리하고 나면 인용할 문장이
        없는 발췌(제목줄·링크뿐)는 없는 것과 같다.
        """
        excerpt, source = find_excerpt(topic, dim) if step >= followup.HINT_STEP else ("", "")
        excerpt = excerpt_text.usable(excerpt)
        if not excerpt:
            source = ""
        if step >= followup.ASSERT_STEP and not excerpt:
            return None, "template", "", False
        text, written_by = followup.build_question(
            step, dim, quote=quote, excerpt=excerpt, source=source, topic=topic,
            learner_words=learner_words, asked=asked, write=write_followup,
            on_reject=on_reject, weak=weak,
        )
        return text, written_by, source, bool(excerpt)

    def _move_on(state, topic, next_topic, wording, *, outcome, weak=None, lead=""):
        """이 주제를 닫고 다음으로. 넘어갈 때는 늘 한 줄 피드백이 먼저 붙는다."""
        new_state = apply_verdict(state, topic, outcome, wording, weak=weak)
        # 피드백 한 줄이 앞에 붙으면 질문 쪽 리드("좋아.")는 뗀다 — 아니면 두 번 나온다
        next_q, next_dims = rubric.next_topic_question(next_topic, lead="" if lead else
                                                       rubric.NEXT_TOPIC_LEAD)
        out = {
            "pending": new_state["pending"], "answered": new_state["answered"],
            "seedlings": new_state["seedlings"], "current_explanation": "",
            "required_dims": list(next_dims), "ladder_step": 0, "asked_dim": None,
            "asked_questions": [], "empty_nudges": 0, "shown_excerpt": False,
            "best_scores": {},
            "topic_start": len(state["messages"]),   # 다음 주제를 여는 질문이 들어갈 자리
        }
        if not is_complete(new_state):
            out["messages"] = [AIMessage(" ".join(filter(None, (lead, next_q))))]
            return out
        return _finish(state, out, lead)

    def _finish(state, out, lead=""):
        """세션이 끝났다 — 확인을 묻지 않고 🌱 리포트를 바로 만들어 저장한다."""
        merged = {**state, **out}
        excerpts = {}
        for item in merged["seedlings"]:
            try:
                # 빠진 차원에 맞는 문장만 보여준다 — 정의가 빠졌는데 다른 문장을 대신 내밀지 않는다
                for d in (item.get("weak") or [None]):
                    excerpts[item["topic"]] = find_excerpt(item["topic"], d)
                    if excerpts[item["topic"]][0]:
                        break
            except Exception:
                logger.exception("리포트 자료 발췌 실패: %s", item["topic"])
        title, body, learned = build_report(merged, excerpts)
        out.update({"pending": [], "current_explanation": "", "required_dims": [], "ladder_step": 0,
                    "best_scores": {}, "asked_dim": None, "asked_questions": [], "empty_nudges": 0, "shown_excerpt": False})
        out["messages"] = [AIMessage("\n\n".join(filter(None, (lead, body))),
                                     additional_kwargs={"kind": "report"})]
        if not (merged["answered"] or merged["seedlings"]):
            return out   # 기록할 설명이 없으면 파일을 만들지 않는다
        topics = list(dict.fromkeys([a["topic"] for a in merged["answered"]]
                                    + [i["topic"] for i in merged["seedlings"]]))
        try:
            path = write_session_report(title, body, learned, topics,
                                        [i["topic"] for i in merged["seedlings"]])
            out["saved_documents"] = [{"type": "dailynote", "file_name": path.name}]
        except Exception:
            logger.exception("리포트 저장 실패 — 화면에는 그대로 보여준다")
            out["messages"][0].content += "\n\n(저장에는 실패했어요. 위 내용을 복사해 두세요.)"
        return out

    def _descend(state, topic, next_topic, rung, *, learner_words, lead_msg=""):
        """사다리를 rung 칸으로 내려 그 칸의 질문을 한다. 자료가 없으면 🌱로 넘긴다."""
        asked_dims = state.get("required_dims") or []
        weak = _still_weak(asked_dims, state.get("best_scores")) or list(asked_dims)
        dim = followup.pick_dim(weak, state.get("asked_dim"))
        asked = list(state.get("asked_questions") or [])
        text, _, _, shown = _ask(topic, rung, dim, quote="", learner_words=learner_words, asked=asked,
                                 weak=weak)
        if text is None:
            return _move_on(state, topic, next_topic, learner_words, outcome="partial", weak=weak,
                            lead=f"{followup.feedback_line('', weak)} {followup.no_material_message(dim)}")
        return {"ladder_step": rung, "asked_dim": dim, "empty_nudges": 0, "asked_questions": asked + [text],
                "messages": [AIMessage(text)],
                "shown_excerpt": bool(state.get("shown_excerpt")) or shown}

    def _hint(state, topic, next_topic):
        """힌트 보기 — 사다리 한 칸 아래(자료를 보여준다). 채점도 기록도 없다."""
        step = state.get("ladder_step", 0)
        rung = followup.next_step(step, skipped=True)
        if rung is None:
            return {"messages": [AIMessage("보여줄 힌트는 다 보여줬어. 내 말로 해보거나 '모르겠어'를 눌러줘.")]}
        return _descend(state, topic, next_topic, rung, learner_words=state.get("current_explanation", ""))

    def _give_up(state, topic, next_topic, message):
        """모르겠어 — 이 주제를 지금 포기. 자료가 있으면 보여주고, skip으로 기록해 🌱로 남긴다."""
        asked_dims = state.get("required_dims") or []
        # 이 주제에서 이미 2점을 받은 차원은 빠진 것이 아니다 — 멘트·기록·리포트가 같은 기준을 쓴다.
        weak = _still_weak(asked_dims, state.get("best_scores"))
        wording = state.get("current_explanation") or message
        ids = telemetry.current()
        attempt_id = attempts.start(
            catalog.DEFAULT_USER_ID, thread_id=ids.get("thread_id") or "unthreaded",
            turn_id=ids.get("turn_id") or telemetry.new_turn_id(), topic=topic,
            question_text=_last_question(state["messages"]), required_dims=asked_dims,
            rule_version=rubric.DEFAULT_RULE_VERSION, wording=wording,
            hinted=state.get("ladder_step", 0) >= followup.HINT_STEP,
            ladder_step=state.get("ladder_step", 0), meta_reply="give_up")
        blank = DimScore(evidence="", score=0)
        observation = RubricObservation.of(RubricResult(
            skipped=True, hedged=False, definition=blank, mechanism=blank, application=blank,
            connection=blank), asked_dims)
        attempts.finish(attempt_id, observation=observation, result=TurnResult(
            verdict="skip", passed=False, weak=weak, rule_version=rubric.DEFAULT_RULE_VERSION),
            question_source="none")
        # 빠진 차원 순서대로, 그 차원에 맞는 문장이 나오는 첫 차원의 것을 보여준다.
        excerpt, source = "", ""
        for d in (weak or [followup.pick_dim(asked_dims)]):
            try:
                excerpt, source = find_excerpt(topic, d)
            except Exception:
                logger.exception("모르겠어 자료 발췌 실패: %s", topic)
                excerpt, source = "", ""
            excerpt = excerpt_text.usable(excerpt)
            if excerpt:
                break
        shown = (f'자료에는 이렇게 있어. "{excerpt}"' + (f" ({source})" if source else "")
                 if excerpt else followup.no_sentence((weak or [followup.pick_dim(asked_dims)])[0]))
        return _move_on(state, topic, next_topic, wording, outcome="skip", weak=weak,
                        lead=f"{followup.feedback_line('', weak)} {shown}")

    def _next_topic(state, topic, next_topic):
        """다음 주제 — 기록도 🌱도 없이 건너뛴다. 리포트에는 '다루지 못한 주제'로만 남는다."""
        pending = [t for t in state["pending"] if t != topic]
        out = {"pending": pending, "skipped_topics": list(state.get("skipped_topics") or []) + [topic],
               "current_explanation": "", "ladder_step": 0, "asked_dim": None, "asked_questions": [],
               "best_scores": {},
               "empty_nudges": 0, "shown_excerpt": False, "topic_start": len(state["messages"])}
        if not pending:
            return _finish(state, out)
        question, dims = rubric.next_topic_question(next_topic)
        out["required_dims"] = list(dims)
        out["messages"] = [AIMessage(question)]
        return out

    def _end(state):
        """세션 끝내기 — 말하던 주제는 🌱로, 아직 안 다룬 주제는 '다루지 못한 주제'로."""
        pending = list(state["pending"])
        out = {"skipped_topics": list(state.get("skipped_topics") or []), "answered": list(state["answered"]),
               "seedlings": list(state["seedlings"])}
        if pending and state.get("current_explanation"):
            out["seedlings"].append({"topic": topic_rules.canonical(pending[0]),
                                     "user_wording": state["current_explanation"],
                                     "weak": list(state.get("required_dims") or [])})
            pending = pending[1:]
        out["skipped_topics"] += pending
        return _finish(state, out)

    def _park_question(state, current_topic, next_topic, name, last_user_msg):
        """세션 중 다른 개념을 물었다 — 채점하지 않고 메모해 둔다. 지금 주제를 물었으면 힌트와 같다."""
        if not name or topic_rules.in_text(current_topic, name) or topic_rules.in_text(name, current_topic):
            out = _hint(state, current_topic, next_topic)
            for m in out.get("messages", []):
                m.additional_kwargs["held"] = True
            return out
        noted = list(state.get("noted") or [])
        if name not in noted:
            noted.append(name)
        question = _last_question(state["messages"])
        return {"noted": noted, "messages": [AIMessage(
            f"'{name}'은(는) 세션 끝나고 이어서 하자 — 메모해 뒀어.\n\n{question}",
            additional_kwargs={"held": True})]}

    def study_node(state: StudySessionState, config=None):
        action = ((config or {}).get("configurable") or {}).get("action")
        last_user_msg = state["messages"][-1].content
        pending = state["pending"]
        current_topic = pending[0]
        next_topic = pending[1] if len(pending) > 1 else None
        if action == "end":
            return _end(state)
        if action == "next":
            return _next_topic(state, current_topic, next_topic)
        if action == "skip":
            return _give_up(state, current_topic, next_topic, last_user_msg)
        if action == "hint":
            return _hint(state, current_topic, next_topic)
        prior_explanation = state.get("current_explanation", "")
        step = state.get("ladder_step", 0)
        asked = list(state.get("asked_questions") or [])
        last_dim = state.get("asked_dim")
        asked_dims = state.get("required_dims") or []  # 이번 질문이 실제로 요구한 차원
        shown_excerpt = bool(state.get("shown_excerpt"))  # 이 주제에서 자료를 보여준 적이 있나
        # 자료 발췌를 보여준 직후(2칸 이후)의 짧은 지적("그건 논문 제목이야")은 답이 아니다.
        reaction = followup.classify_reply(
            last_user_msg, shown_material=shown_excerpt and step >= followup.HINT_STEP)
        if reaction == "end":   # 손으로 친 "그만" — 끝내기 버튼과 같다
            return _end(state)
        if action != "answer" and not reaction:
            # 입력창의 말은 늘 답이다. 요청 꼬리로 끝나는 짧은 말만 질문으로 따로 본다.
            name = topic_rules.asked_about(last_user_msg)
            if name is not None:
                return _park_question(state, current_topic, next_topic, name, last_user_msg)

        # 판정에는 **이 주제를 연 질문부터**의 대화만 준다. 20개 창을 그대로 주면 앞 주제의
        # 답("모르겠ㅇ")이 이번 주제의 hedge 근거로 인용된다(2026-12-10 attempts 10).
        # 메타 발화("그건 논문 제목이야")는 채점에서 빼는 말이라 대화에서도 뺀다 — 안 그러면 판정이
        # 그 말을 hedge 근거로 인용한다(attempts 11).
        scoped = state["messages"][state.get("topic_start") or 0:]
        conversation = flatten_conversation(scoped[:-1] if reaction == "meta" else scoped)

        # 내용이 0인 답("ㅇㅇ"). 판정도 기록도 하지 않는다 — 답이 아니라서 지표를 오염시키고,
        # 채점은 누적 설명을 보기 때문에 앞 턴 점수를 물려받아 설명으로 통과해버린다.
        if reaction == "empty":
            nudges = state.get("empty_nudges", 0)
            dim = last_dim or followup.pick_dim(asked_dims)
            if nudges < followup.MAX_EMPTY_NUDGES:
                return {"empty_nudges": nudges + 1,
                        "messages": [AIMessage(followup.empty_nudge(dim))]}
            # 더 보채지 않고 한 칸 내려간다(제자리에서 같은 질문을 반복하지 않는다).
            next_q_step = followup.next_step(step)
            if next_q_step is None:   # 마지막 칸에서도 내용이 없다 — 🌱로 넘긴다
                return _move_on(state, current_topic, next_topic,
                                prior_explanation or last_user_msg, outcome="partial",
                                weak=asked_dims,
                                lead=followup.feedback_line("", asked_dims))
            return _descend(state, current_topic, next_topic, next_q_step, learner_words=prior_explanation)

        # "방금 설명했잖아" — 새 설명이 아니다. 누적된 답을 다시 판정하고, 그 말을 기록에
        # 섞지 않는다. 사용자에게는 먼저 인정하고 나서 **다른** 질문으로 넘어간다.
        # 같은 말에 새 설명이 붙어 있으면("아까 말했잖아, q랑 k를 내적해서…") 그건 답이다 —
        # 메타로 처리하면 그 설명이 채점도 저장도 되지 않고 사라진다. 짚은 것만 인정한다.
        meta = reaction == "meta"
        ack = followup.mentions_earlier(last_user_msg)   # "아까 말했잖아"만 인정한다. 자료 지적엔 안 붙인다
        if meta and prior_explanation:
            full_explanation, judge_message = prior_explanation, prior_explanation
        elif prior_explanation:
            full_explanation = f"{prior_explanation}\n{last_user_msg}"
            judge_message = last_user_msg
        else:
            full_explanation = judge_message = last_user_msg

        # 판정보다 먼저 저장한다. 체크포인트는 이 노드가 끝난 뒤에 쓰이므로, 두 DB 사이에서
        # 죽어도 같은 turn_id의 재요청이 이 행을 갱신한다(새 행이 생기지 않는다).
        ids = telemetry.current()
        attempt_id = attempts.start(
            catalog.DEFAULT_USER_ID,
            thread_id=ids.get("thread_id") or "unthreaded",
            turn_id=ids.get("turn_id") or telemetry.new_turn_id(),
            topic=current_topic,
            question_text=_last_question(state["messages"]),
            required_dims=asked_dims,
            rule_version=rubric.DEFAULT_RULE_VERSION,
            wording=full_explanation,
            hinted=step >= followup.HINT_STEP,  # 힌트나 자료 발췌를 본 뒤의 답인가
            ladder_step=step,
            meta_reply=reaction or None,
        )

        try:
            observation = observe_turn(judge_llm, current_topic, judge_message, conversation,
                                       explanation=full_explanation, required_dims=asked_dims)
        except Exception:
            # 폴백까지 전부 실패 — 답은 verdict NULL로 남아 있고 재판정을 큐에 넣는다.
            logger.exception("judge 전부 실패 — attempt %s를 재판정 큐에 넣는다", attempt_id)
            jobs.enqueue(catalog.DEFAULT_USER_ID, "rejudge", {"attempt_id": attempt_id},
                         dedup_key=f"rejudge:{attempt_id}", priority=jobs.PRIORITY_INTERACTIVE)
            pending_left = [t for t in state["pending"] if t != current_topic]
            out = {"pending": pending_left, "current_explanation": "", "ladder_step": 0,
                   "best_scores": {}, "asked_dim": None, "asked_questions": [], "empty_nudges": 0,
                   "shown_excerpt": False, "topic_start": len(state["messages"])}
            if not pending_left:
                return _finish(state, out, JUDGE_UNAVAILABLE_MESSAGE)
            question, dims = rubric.next_topic_question(next_topic)
            out["required_dims"] = list(dims)
            out["messages"] = [AIMessage(f"{JUDGE_UNAVAILABLE_MESSAGE} {question}")]
            return out

        result = decide(observation, step, current_topic, next_topic, full_explanation,
                        rule_version=rubric.DEFAULT_RULE_VERSION,
                        skipped=reaction == "give_up",  # judge가 놓쳐도 코드가 잡는다
                        last_dim=last_dim,
                        # 자료를 보여준 적이 있어야 "도움 받아 통과"다. 칸 번호로 정하면
                        # 자료가 없어 보여주지 못한 통과까지 🌱이 되고 복습이 쌓인다.
                        assisted=shown_excerpt)
        # 이 주제에서 차원별 최고점 — 이미 2점을 받은 차원은 다시 묻거나 "빠진 것"으로 말하지 않는다.
        best = _merge_best(state.get("best_scores"), observation)
        weak_now = [d for d in result.weak if best.get(d, 0) < rubric.PASS_SCORE]
        if not result.passed:
            result = result.model_copy(update={"weak": weak_now})
        quote = rubric.verified_quote(observation.evidence(), observation.scores(), full_explanation)
        logger.debug(
            "study turn topic=%r step=%d reaction=%r -> verdict=%s passed=%s next_step=%s weak=%s",
            current_topic, step, reaction, result.verdict, result.passed, result.next_step,
            result.weak,
        )

        if result.stay_on_topic:
            weak_dims_now = result.weak or _still_weak(asked_dims, best) or list(asked_dims)
            dim = followup.pick_dim(weak_dims_now, last_dim)
            reject_reasons: list[str] = []
            reask = result.next_question   # 딴 얘기를 했을 때의 되물음(템플릿)
            if reask and reask in asked:
                # 두 번째 딴 얘기 — 같은 되물음을 또 하지 않고 사다리를 내려간다.
                reask, rung = None, followup.next_step(step)
            else:
                rung = result.next_step
            shown = False
            if reask:
                text, written_by, excerpt_path = reask, "template", ""
            elif rung is None:
                text, written_by, excerpt_path = None, "template", ""
            else:
                text, written_by, excerpt_path, shown = _ask(
                    current_topic, rung, dim, quote=quote or "",
                    learner_words=full_explanation, asked=asked,
                    on_reject=reject_reasons.append, weak=weak_dims_now)
            if text is None:
                # 3칸인데 자료에 해당 대목이 없다 — 지어내지 않고 없다고 말하고 🌱로 넘긴다.
                attempts.finish(attempt_id, observation=observation, result=result,
                                next_question=None, question_source="none",
                                reject_reason="; ".join(reject_reasons) or None)
                return _move_on(state, current_topic, next_topic, full_explanation,
                                outcome="partial", weak=result.weak,
                                lead=f"{followup.feedback_line(quote or '', result.weak)} "
                                     f"{followup.no_material_message(dim)}")
            if ack:
                text = followup.acknowledge(quote or "") + text
            attempts.finish(attempt_id, observation=observation, result=result,
                            next_question=text, question_source=written_by,
                            excerpt_path=excerpt_path,
                            reject_reason="; ".join(reject_reasons) or None)
            return {"current_explanation": full_explanation, "ladder_step": rung,
                    "asked_dim": dim, "asked_questions": asked + [text], "empty_nudges": 0,
                    "required_dims": result.next_required_dims, "best_scores": best,
                    "shown_excerpt": shown_excerpt or shown,
                    "messages": [AIMessage(text)]}

        # 넘어간다 — 맞은 것(인용)과 빠진 것을 한 줄로 말하고 다음 주제 질문을 같은 메시지에.
        lead = followup.feedback_line(quote or "", result.weak, assisted=result.assisted)
        out = _move_on(state, current_topic, next_topic, full_explanation,
                       outcome=result.outcome, weak=result.weak, lead=lead)
        attempts.finish(attempt_id, observation=observation, result=result,
                        next_question=out["messages"][0].content, question_source="template")
        return out

    def begin_node(state: StudySessionState, config=None):
        """인출 세션의 시작. 오늘 한 공부에서 주제를 뽑거나(회고 입력), 주제가 이미 정해졌다("내 말로 설명해보기")."""
        cfg = (config or {}).get("configurable") or {}
        last_user_msg = state["messages"][-1].content
        explain_topic = cfg.get("action") == "explain_this"
        if explain_topic:
            names, umbrella = topic_rules.clean_topics([cfg.get("topic") or ""]), ""
        else:
            messages = TOPIC_EXTRACT_PROMPT.invoke({"conversation": f"human: {last_user_msg}"}).to_messages()
            topics = topic_extractor.invoke(messages)
            # 학습자가 쓴 말에 없는 주제는 추출기가 지어낸 것이다 — 받지 않는다.
            names = topic_rules.grounded(topic_rules.clean_topics(topics.topics), last_user_msg)
            umbrella = topics.umbrella
        if not names:
            return {"messages": [AIMessage(NO_TOPIC_MESSAGE if not explain_topic
                                           else "주제를 못 뽑았어요. 설명해볼 주제를 직접 말해줄래요?")]}
        session = new_session(names, umbrella)
        out = {**session, "noted": [], "skipped_topics": [], "current_explanation": "",
               "ladder_step": 0, "asked_dim": None, "asked_questions": [], "empty_nudges": 0,
               "best_scores": {},
               "shown_excerpt": False, "topic_start": len(state["messages"]), "selected_topics": None}
        if not explain_topic:
            out["awaiting_topic_confirm"] = True
            out["messages"] = [AIMessage("오늘 학습한 내용에서 주제를 찾았어요. 세션에 포함할 주제를 확인해주세요.")]
            return out
        question, dims = recall_question(session["pending"][0])
        out.update({"required_dims": list(dims), "awaiting_topic_confirm": False,
                    "messages": [AIMessage(question)]})
        return out

    def confirm_topics_node(state: StudySessionState):
        selected = state.get("selected_topics")
        pending = state["pending"]

        if selected is None:
            kept = pending
        else:
            kept = [t for t in pending if t in selected]
            if not kept:
                return {
                    "awaiting_topic_confirm": True,  # 계속 확인 대기 유지
                    "messages": [AIMessage("체크된 주제가 없어요. 어떤 걸로 시작할지 직접 말해줄래요?")],
                }

        question, dims = recall_question(kept[0])
        return {
            "pending": kept,
            "required_dims": list(dims),
            "awaiting_topic_confirm": False,
            "selected_topics": None,
            "ladder_step": 0, "asked_dim": None, "asked_questions": [], "empty_nudges": 0,
            "best_scores": {},
            "shown_excerpt": False, "topic_start": len(state["messages"]),
            "messages": [AIMessage(question)],
        }

    return study_node, begin_node, confirm_topics_node
