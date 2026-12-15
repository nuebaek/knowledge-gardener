import logging

from langgraph.graph import MessagesState
from langchain_core.messages import AIMessage, SystemMessage
from app.core import attempts, catalog, jobs, telemetry
from app.domain import excerpt as excerpt_text
from app.domain import followup, rubric, topics as topic_rules
from app.domain.rubric import recall_question
from app.rag.chain import (
    _extract_sources, apply_fallback, TOP_K, RELEVANCE_THRESHOLD, decide, observe_turn,
    bm25_search, rerank_docs, RERANK_POOL_K, make_followup_writer,
)
from app.rag.prompts import TOPIC_EXTRACT_PROMPT
from app.rag.state import GraphState, StudySessionState
from app.rag.study_session import (
    MAX_CONTEXT_MESSAGES, apply_verdict, flatten_conversation, is_complete, serialize_for_daily_note,
)
from app.schemas.rag import TopicList
from app.writer.writer import save_raw_session, write_daily_note

logger = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = "제공된 자료에 이 내용이 없습니다."  # PROMPT가 근거 없을 때 쓰라고 지시하는 문구와 동일
FINALIZE_CONFIRM_MESSAGE = "수고했어요! 오늘 배운 내용 정리해서 저장할까요? 더 이야기하고 싶은 게 있으면 말해주세요."
# judge가 전부 실패한 턴 — 답은 저장됐고 판정만 뒤로 밀렸다는 걸 사용자에게 그대로 말한다.
JUDGE_UNAVAILABLE_MESSAGE = "답은 저장했어요. 판정이 지금 안 돼서 나중에 다시 할게요."


def _last_question(messages) -> str:
    """사용자가 답한 그 질문. 마지막 발화(사용자 답) 앞의 가장 최근 AI 발화다."""
    for m in reversed(messages[:-1]):
        if isinstance(m, AIMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def make_agent_node(llm, tools, system_prompt):
    llm_with_tools = apply_fallback(llm, lambda m: m.bind_tools(tools))

    def agent_node(state: MessagesState):
        messages = [SystemMessage(content=system_prompt)] + state["messages"][-MAX_CONTEXT_MESSAGES:]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    return agent_node


def make_nodes(vectorstore, prompt, rewrite_prompt, llm, bm25=None, bm25_docs=None, reranker=None,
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

        rewritten_question = state.get("rewritten_question", "")
        if rewritten_question:
            question = rewritten_question
        else:
            question = state["question"]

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
            return {"answer": NO_CONTEXT_ANSWER, "sources": []}
        context = "\n\n".join(d.page_content for d in state["document"])
        messages = prompt.invoke({"context": context, "question": state["question"]}).to_messages()
        response = llm.invoke(messages)
        sources = _extract_sources(state["document"]) if state.get("is_relevant", True) else []
        return {
            "answer": response.content,
            "sources": sources,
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

    def rewrite_query_node(state: GraphState):
        current_query = state.get("rewritten_question") or state["question"]
        messages = rewrite_prompt.invoke({
            "question": state["question"],
            "rewritten_question": state.get("rewritten_question", ""),
        }).to_messages()
        response = llm.invoke(messages)
        logger.debug("rewrite_query attempt %d: %r -> %r", state.get('retry_count', 0) + 1, current_query, response.content)
        return {
            "rewritten_question": response.content,
            "retry_count": state.get("retry_count", 0) + 1,
        }

    return retrieve_node, generate_node, grade_docs_node, rewrite_query_node


def _unjudged_turn(state: StudySessionState, topic: str, next_topic: str | None) -> dict:
    """judge가 실패한 턴. 답은 `attempts`에 있으니 세션은 멈추지 않고 다음 주제로 넘어간다.

    answered · seedlings에는 넣지 않는다 — 통과도 🌱도 아직 모르기 때문이다. 그 주제의
    판정은 `rejudge` 작업이 `attempts`에 채운다(복습 일정도 거기서 읽는다).
    """
    pending = [t for t in state["pending"] if t != topic]
    out = {"pending": pending, "current_explanation": "", "ladder_step": 0,
           "asked_dim": None, "asked_questions": [], "empty_nudges": 0,
           "shown_excerpt": False, "topic_start": len(state["messages"])}
    if pending:
        question, dims = rubric.next_topic_question(next_topic)
        out["required_dims"] = list(dims)
        out["messages"] = [AIMessage(f"{JUDGE_UNAVAILABLE_MESSAGE} {question}")]
        return out
    out["awaiting_finalize"] = True
    out["messages"] = [AIMessage(f"{JUDGE_UNAVAILABLE_MESSAGE} {FINALIZE_CONFIRM_MESSAGE}")]
    return out


def make_study_node(judge_llm, gen_llm, search_sources, search_excerpt=None):
    topic_extractor = apply_fallback(gen_llm, lambda m: m.with_structured_output(TopicList))
    write_followup = make_followup_writer(gen_llm)
    find_excerpt = search_excerpt if search_excerpt is not None else (lambda topic, dim=None: ("", ""))

    def _ask(topic, step, dim, *, quote, learner_words, asked, on_reject=None):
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
            on_reject=on_reject,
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
            "topic_start": len(state["messages"]),   # 다음 주제를 여는 질문이 들어갈 자리
        }
        if not is_complete(new_state):
            out["messages"] = [AIMessage(" ".join(filter(None, (lead, next_q))))]
            return out
        out["awaiting_finalize"] = True
        out["messages"] = [AIMessage(" ".join(filter(None, (lead, FINALIZE_CONFIRM_MESSAGE))))]
        return out

    def study_node(state: StudySessionState):
        last_user_msg = state["messages"][-1].content
        pending = state["pending"]
        current_topic = pending[0]
        next_topic = pending[1] if len(pending) > 1 else None
        prior_explanation = state.get("current_explanation", "")
        step = state.get("ladder_step", 0)
        asked = list(state.get("asked_questions") or [])
        last_dim = state.get("asked_dim")
        asked_dims = state.get("required_dims") or []  # 이번 질문이 실제로 요구한 차원
        shown_excerpt = bool(state.get("shown_excerpt"))  # 이 주제에서 자료를 보여준 적이 있나
        # 자료 발췌를 보여준 직후(2칸 이후)의 짧은 지적("그건 논문 제목이야")은 답이 아니다.
        reaction = followup.classify_reply(
            last_user_msg, shown_material=shown_excerpt and step >= followup.HINT_STEP)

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
            dim = followup.pick_dim(asked_dims, last_dim)
            text, written_by, excerpt_path, shown = _ask(
                current_topic, next_q_step, dim, quote="",
                learner_words=prior_explanation, asked=asked)
            if text is None:
                return _move_on(state, current_topic, next_topic,
                                prior_explanation or last_user_msg, outcome="partial",
                                weak=asked_dims,
                                lead=f"{followup.feedback_line('', asked_dims)} "
                                     f"{followup.NO_MATERIAL_MESSAGE}")
            return {"ladder_step": next_q_step, "asked_dim": dim, "empty_nudges": 0,
                    "asked_questions": asked + [text], "messages": [AIMessage(text)],
                    "shown_excerpt": shown_excerpt or shown}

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
            return _unjudged_turn(state, current_topic, next_topic)

        result = decide(observation, step, current_topic, next_topic, full_explanation,
                        rule_version=rubric.DEFAULT_RULE_VERSION,
                        skipped=reaction == "give_up",  # judge가 놓쳐도 코드가 잡는다
                        last_dim=last_dim,
                        # 자료를 보여준 적이 있어야 "도움 받아 통과"다. 칸 번호로 정하면
                        # 자료가 없어 보여주지 못한 통과까지 🌱이 되고 복습이 쌓인다.
                        assisted=shown_excerpt)
        quote = rubric.verified_quote(observation.evidence(), observation.scores(), full_explanation)
        logger.debug(
            "study turn topic=%r step=%d reaction=%r -> verdict=%s passed=%s next_step=%s weak=%s",
            current_topic, step, reaction, result.verdict, result.passed, result.next_step,
            result.weak,
        )

        if result.stay_on_topic:
            dim = result.next_dim or followup.pick_dim(result.weak or asked_dims, last_dim)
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
                    on_reject=reject_reasons.append)
            if text is None:
                # 3칸인데 자료에 해당 대목이 없다 — 지어내지 않고 없다고 말하고 🌱로 넘긴다.
                attempts.finish(attempt_id, observation=observation, result=result,
                                next_question=None, question_source="none",
                                reject_reason="; ".join(reject_reasons) or None)
                return _move_on(state, current_topic, next_topic, full_explanation,
                                outcome="partial", weak=result.weak,
                                lead=f"{followup.feedback_line(quote or '', result.weak)} "
                                     f"{followup.NO_MATERIAL_MESSAGE}")
            if ack:
                text = followup.acknowledge(quote or "") + text
            attempts.finish(attempt_id, observation=observation, result=result,
                            next_question=text, question_source=written_by,
                            excerpt_path=excerpt_path,
                            reject_reason="; ".join(reject_reasons) or None)
            return {"current_explanation": full_explanation, "ladder_step": rung,
                    "asked_dim": dim, "asked_questions": asked + [text], "empty_nudges": 0,
                    "required_dims": result.next_required_dims,
                    "shown_excerpt": shown_excerpt or shown,
                    "messages": [AIMessage(text)]}

        # 넘어간다 — 맞은 것(인용)과 빠진 것을 한 줄로 말하고 다음 주제 질문을 같은 메시지에.
        lead = followup.feedback_line(quote or "", result.weak, assisted=result.assisted)
        out = _move_on(state, current_topic, next_topic, full_explanation,
                       outcome=result.outcome, weak=result.weak, lead=lead)
        attempts.finish(attempt_id, observation=observation, result=result,
                        next_question=out["messages"][0].content, question_source="template")
        return out

    def finalize_node(state: StudySessionState):
        enriched_seedlings = []
        for s in state["seedlings"]:
            try:
                paths = search_sources(s["topic"])
            except Exception:
                logger.exception("seedling 근거 검색 실패: %s", s["topic"])
                paths = []
            enriched_seedlings.append({**s, "source_paths": paths})

        topics = [a["topic"] for a in state["answered"]] + [s["topic"] for s in state["seedlings"]]
        payload = {
            "topic": state.get("umbrella") or ", ".join(topics),
            "learned": serialize_for_daily_note(
                {"answered": state["answered"], "seedlings": enriched_seedlings}
            ),
            "related_concepts": topics,
            "seedlings": [s["topic"] for s in state["seedlings"]],
        }
        raw_path = save_raw_session(**payload)

        try:
            path = write_daily_note(**payload)
            return {
                "awaiting_finalize": False,
                "round_start": len(state["messages"]) + 1,
                "saved_documents": [{"type": "dailynote", "file_name": path.name}],
                "messages": [AIMessage(f"오늘 학습 정리 끝, {path.name}으로 저장했어요")],
            }
        except Exception:
            logger.exception("write_daily_note 실패 — 원본은 %s에 보존됨", raw_path.name)

        return {
            "awaiting_finalize": False,
            "saved_documents": [{"type": "dailynote_raw", "file_name": raw_path.name}],
            "messages": [AIMessage(
                f"오늘 답변은 저장했는데({raw_path.name}) 노트 정리에는 실패했어요. "
                "잠시 후 다시 시도해주세요"
            )],
        }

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
            "shown_excerpt": False, "topic_start": len(state["messages"]),
            "messages": [AIMessage(question)],
        }

    def confirm_finalize_node(state: StudySessionState):
        last_user_msg = state["messages"][-1].content
        if topic_rules.refuses_to_save(last_user_msg):
            # 저장하지 않는다. 세션을 비워 두면 다음에 새 주제를 말할 때 새 라운드가 열린다.
            return {"awaiting_finalize": False, "answered": [], "seedlings": [], "umbrella": "",
                    "round_start": len(state["messages"]) + 1,   # 이 답 뒤의 말만 새 주제 추출에 쓴다
                    "messages": [AIMessage("알겠어, 저장 안 할게. 다른 주제로 이어가려면 말해줘.")]}
        messages = TOPIC_EXTRACT_PROMPT.invoke({"conversation": f"human: {last_user_msg}"}).to_messages()
        topics = topic_extractor.invoke(messages)

        # 이번 세션에서 이미 판정 끝난 토픽은 새 주제가 아니다. 이름은 늘 정리된 모양으로 본다
        # (예전 체크포인트에 "Rope에 대해 배웠어" 같은 원문이 남아 있을 수 있다).
        done = {topic_rules.canonical(a["topic"]) for a in state["answered"]} \
            | {topic_rules.canonical(s["topic"]) for s in state["seedlings"]}
        # 학습자가 이번 세션에서 한 설명. 거기서 떠온 구절은 주제가 아니다.
        said = " ".join([a["explanation"] for a in state["answered"]]
                        + [s["user_wording"] for s in state["seedlings"]])
        # 추출기가 지어낸 주제는 받지 않는다 — 학습자가 이 답에서 실제로 쓴 이름만 새 주제가 된다.
        named = topic_rules.grounded(topic_rules.clean_topics(topics.topics, said), last_user_msg)
        # "Transformer"와 "Transformers"는 같은 주제다 — 철자만 달라 다시 묻지 않는다.
        fresh = [t for t in named if not any(topic_rules.same_topic(t, d) for d in done)]

        if not fresh:
            # 이미 끝낸 주제를 다시 말했다면("Transformers에 대해 설명해줘") 저장 확인으로 넘기지도,
            # 조용히 저장하지도 않고 알려준다. 추출기가 아무것도 못 찾은 경우에도 말에서 직접 본다.
            # 다만 저장해 달라는 말이 같이 있으면("Transformers 노트로 저장해줘") 바로 저장한다.
            again = topic_rules.mentioned(sorted(done), last_user_msg)
            if again and not topic_rules.asks_to_save(last_user_msg):
                names = ", ".join(again)
                return {"messages": [AIMessage(
                    f"{names}{followup.particle(again[-1], '은', '는')} 방금 했어. 저장할까?")]}
            return finalize_node(state)

        question, dims = recall_question(fresh[0])
        return {
            "pending": fresh,
            "required_dims": list(dims),
            "umbrella": state.get("umbrella") or topics.umbrella,
            "awaiting_finalize": False,
            "ladder_step": 0, "asked_dim": None, "asked_questions": [], "empty_nudges": 0,
            "shown_excerpt": False, "topic_start": len(state["messages"]),
            "messages": [AIMessage(question)],
        }

    return study_node, finalize_node, confirm_finalize_node, confirm_topics_node
