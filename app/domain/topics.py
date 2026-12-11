"""주제 후보 검사 — 추출기가 뱉은 것을 그대로 믿지 않는다.

학습자가 겪은 문제: 주제가 "문장 안에서 토큰 간 관계성"(자기 설명의 한 조각)이나
"Rope에 대해 배웠어"(문장 하나)로 잡혔다. 추출 지시문이 "사용자 표현 그대로, 일반화 금지"
라서 그 둘은 **지시를 어긴 게 아니라 잘 따른 결과**다. 그래서 지시문만 고치는 것으로는
막히지 않는다 — 나온 결과를 여기서 거른다.

거르는 것: 서술어로 끝나는 문장 · 너무 긴 것 · 다른 후보에 포함되는 것 ·
학습자가 이번 세션에서 쓴 설명 문장과 많이 겹치는 것.
전부 걸러지면 빈 목록을 돌려준다 — 가짜 주제로 세션을 여는 대신 다시 물어보게 한다.
"""
import re

MAX_LEN = 25          # 개념 이름의 길이 상한. 이보다 길면 문장이지 주제가 아니다.
MAX_WORDS = 4         # 개념 이름의 어절 상한
OVERLAP_LIMIT = 0.6   # 학습자 설명과 이만큼 겹치면 설명의 조각으로 본다
OVERLAP_MIN_WORDS = 3 # 겹침으로 버리는 건 긴 구절만 — 짧은 개념 이름은 설명에도 당연히 나온다

# 부사격 조사가 붙은 어절이 있으면 개념 이름이 아니라 문장의 한 토막이다
# ("문장 안에서 토큰 간 관계성"). 뜻이 갈리지 않는 두 글자 이상 조사만 본다.
CLAUSE_JOSA = ("에서", "에게", "으로", "부터", "까지", "로서", "보다", "처럼", "한테", "라서")

# "~에 대해 배웠어"처럼 주제 이름에 붙어 오는 꼬리. 떼어내면 개념 이름이 남는다.
# 겹쳐 붙는 경우가 있어("배웠다고 했잖아") 더 떼어낼 게 없을 때까지 돌린다.
TAIL_VERB = re.compile(
    r"\s*(?:에\s*대해(?:서)?(?:만|는|도)?|에\s*관해(?:서)?|을|를|은|는|이|가)?\s*"
    r"(?:배웠|배운|공부했|공부한|학습했|들었|봤|읽었|정리했|복습했|했)\S*$"
)
# "~에 대해 설명해줘/알려줘/뭐야/궁금해" — 배웠다는 선언이 아니라 요청 꼬리. 이름만 남긴다.
TAIL_REQUEST = re.compile(
    r"\s*(?:에\s*대해(?:서)?(?:만|는|도)?|에\s*관해(?:서)?|이란|란|은|는|이|가|을|를)?\s*"
    r"(?:설명|알려|가르쳐|말해|정리해|뭐|뭔|무엇|무슨|궁금|이야기해|얘기해)\S*(?:\s*(?:줘|주세요|봐|볼래|야|이야)\S*)*[?!.]*$"
)
TAIL_ABOUT = re.compile(r"\s*(?:에\s*대해(?:서)?(?:만|는|도)?|에\s*관해(?:서)?)$")
# 주제 이름 앞에 붙는 때 표현. "오늘 도커 공부했어" -> "도커".
LEAD_PATTERN = re.compile(r"^(?:오늘|어제|그제|아까|방금|요즘|최근|이번\s*주|저번\s*주)\s*")
# 떼어내도 서술어가 남으면 문장이다 — 개념 이름이 아니다.
# 두 글자 이상인 종결만 본다. 한 글자(야·임·네·군)까지 보면 "데이터프레임", "게임",
# "키 프레임"처럼 멀쩡한 개념 이름이 통째로 버려지고, 후보가 다 버려지면 사용자에게
# 주제를 다시 물어보게 된다 — 가짜 주제보다야 낫지만 진짜 주제를 잃는 건 그냥 손해다.
# "그건 회전이야"는 "이야"로, "~했어/~었다"류는 아래 목록으로 여전히 걸린다.
PREDICATE_END = re.compile(
    r"(?:했어|했다|한다|이야|예요|에요|입니다|이다|거야|거든|더라|네요|습니다|어요"
    r"|았어|었어|겠어|았다|었다|였다|웠다|했잖아|잖아|구나|다고|더군)$"
)


def _strip_tail(text: str) -> str:
    out = LEAD_PATTERN.sub("", text.strip().strip("\"'“”‘’.,!?")).strip()
    for _ in range(3):
        stripped = TAIL_ABOUT.sub("", TAIL_REQUEST.sub("", TAIL_VERB.sub("", out))).strip()
        if stripped == out:
            break
        out = stripped
    return out


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]+|[가-힣]{2,}", (text or "").lower()))


def _overlap(topic: str, learner_text: str) -> float:
    """주제 후보의 말이 학습자 설명에 얼마나 그대로 들어 있나.

    조사·어미가 붙어 모양이 달라지므로 **어절 앞 두 글자**로 본다("단어" ~ "단어를").
    이어 붙인 문자열에서 찾으면 어절 경계를 넘어 우연히 맞으므로 집합으로 비교한다.
    """
    t = _tokens(topic)
    if not t:
        return 1.0
    pool = {w[:2] for w in _tokens(learner_text)}
    return sum(1 for w in t if w[:2] in pool) / len(t)


def clean_topics(candidates, learner_text: str = "") -> list[str]:
    """쓸 수 있는 주제만 남긴다. 순서는 받은 그대로."""
    kept: list[str] = []
    for raw in candidates or ():
        topic = _strip_tail(str(raw))
        if len(topic) < 2 or len(topic) > MAX_LEN:
            continue
        if not _tokens(topic):   # 낱자·기호뿐("ㅇㅇ")이면 개념 이름이 아니다
            continue
        if PREDICATE_END.search(topic):          # 문장은 주제가 아니다
            continue
        words = topic.split()
        if len(words) > MAX_WORDS:
            continue
        if any(len(w) >= 3 and w.endswith(CLAUSE_JOSA) for w in words):
            continue
        # 설명에서 통째로 떠온 긴 구절. 짧은 이름은 설명 안에도 당연히 나오니 제외한다.
        if len(words) >= OVERLAP_MIN_WORDS and _overlap(topic, learner_text) >= OVERLAP_LIMIT:
            continue
        low = topic.lower()
        if any(low in k.lower() or k.lower() in low for k in kept):  # 포함 관계 중복
            continue
        kept.append(topic)
    return kept


def _key(text: str) -> str:
    """대소문자·띄어쓰기·하이픈·기호를 무시하고 비교하는 키."""
    return re.sub(r"[^0-9a-z가-힣]", "", (text or "").lower())


def in_text(topic: str, text: str) -> bool:
    """이 이름이 text 안에 있나. 영문 복수형("Transformers" ↔ "Transformer")은 같은 말로 본다."""
    key, haystack = _key(topic), _key(text)
    if not key:
        return False
    return key in haystack or (len(key) > 3 and key.endswith("s") and key[:-1] in haystack)


def grounded(candidates, learner_text: str) -> list[str]:
    """학습자가 **실제로 쓴 말** 안에 있는 주제만 남긴다.

    추출기는 LLM이라 말하지 않은 주제를 지어낸다 — "Transformers에 대해 설명해줘" 한 줄에서
    "파인튜닝"이나 "RoPE"가 나온다(2026-12-11 오너 로컬 테스트, 같은 입력을 세 번 돌려 한 번 재현).
    지어낸 주제는 그 사용자가 공부하지 않은 것을 "기억나는 대로 설명해줄래?"라고 묻는다.
    한영 표기 차이("트랜스포머" ↔ "Transformer")는 맞추지 않는다 — 놓치는 쪽이 지어내는 쪽보다 낫다.
    """
    return [t for t in candidates or () if in_text(t, learner_text)]


def mentioned(topics, text: str) -> list[str]:
    """text에서 언급된 이미 끝낸 주제들(순서는 topics 그대로)."""
    return [t for t in topics if in_text(t, text)]


def same_topic(a: str, b: str) -> bool:
    """같은 주제를 가리키나 — 철자(대소문자·띄어쓰기·하이픈·영문 복수형)만 다른 것까지."""
    return in_text(a, b) or in_text(b, a)


SAVE_NEGATIONS = ("말고", "하지 마", "하지마", "안 ", "안해", "싫", "나중", "취소")


def asks_to_save(text: str) -> bool:
    """마무리 질문("저장할까요?")에 저장해 달라고 답했나 — "응 저장해", "Transformers 노트로 저장해줘".

    "저장하지 마", "저장 말고"처럼 거절하는 말이 같이 있으면 아니다.
    """
    text = text or ""
    return "저장" in text and not any(n in text for n in SAVE_NEGATIONS)


# 마무리 질문에 대한 거절. 짧은 말만 본다 — "아니 근데 RoPE도 배웠어"는 새 주제다.
REFUSALS = ("아니", "아뇨", "안 해", "안해", "됐어", "됐다", "괜찮아", "싫어", "ㄴㄴ", "노", "no", "그만", "취소", "나중에")
REFUSAL_MAX_LEN = 10


def refuses_to_save(text: str) -> bool:
    """마무리 질문("저장할까요?")에 거절했나 — "아니", "아니요", "안 해", "됐어", "저장하지 마".

    asks_to_save와 짝이다. 저장 얘기가 들어 있으면 그쪽 판정(부정어)을 따르고,
    아니면 짧은 거절 표현만 거절로 본다.
    """
    text = (text or "").strip().strip(".!~ ")
    if "저장" in text:
        return not asks_to_save(text)
    # "아니 없어"는 마무리 질문의 뒷절("더 이야기하고 싶은 게 있으면")에 대한 답이다 — 저장해도 좋다는 뜻.
    return len(text) <= REFUSAL_MAX_LEN and "없" not in text and text.lower().startswith(REFUSALS)


def canonical(name: str) -> str:
    """상태에 들어가는 주제 이름은 늘 이 모양이다 — "Rope에 대해 배웠어"가 아니라 "Rope"."""
    cleaned = clean_topics([name])
    return cleaned[0] if cleaned else name
