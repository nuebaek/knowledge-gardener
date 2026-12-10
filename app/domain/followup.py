"""꼬리질문의 문장 — 사다리 한 칸, 질문 한 문장, 그리고 그 문장을 통과시킬지 말지.

규칙(통과/미달)은 `rubric.py`가 가진다. 여기는 **무엇을 어떤 말로 물을지**만 다룬다.
흐름은 코드가 쥐고, 1·2칸의 문장만 LLM이 쓰고, 쓴 문장은 아래 검사기를 통과해야 나간다.
하나라도 걸리면 같은 칸·같은 차원의 고정 문장으로 떨어진다 — 품질 하한이 템플릿이라
작은 로컬 모델로 내려도 사용자에게 가는 문장은 나빠지지 않는다.

사다리 네 칸은 AutoTutor/OpenTutor의 대화 수(dialogue moves)에 맞췄다.

    0칸  주제 여는 질문                        (template)
    1칸  pump/probe   — 빠진 것에 대한 열린 질문
    2칸  hint + prompt — 힌트(자료 발췌 또는 학습자 자신의 말) + **좁힌** 질문 하나
    3칸  assertion    — 자료 발췌를 출처와 함께 보여주고 self-explanation 요청
    종료 summary      — 넘어갈 때의 한 줄 피드백(맞은 것 인용 + 빠진 것)

2칸의 핵심은 "좁힘"이다. 1칸처럼 또 열린 질문을 하면 같은 질문을 말만 바꿔 되묻는 것과
같아져서, 사용자가 겪은 "같은 말 반복"이 그대로 돌아온다. 그래서 2칸은 빠진 조각 하나
(단어 하나 또는 관계 하나)만 묻는다.

힌트는 **절대 모델 지식에서 나오지 않는다.** 학습자가 올린 자료의 발췌, 아니면 학습자가
방금 한 말. 둘 다 없으면 힌트 없이 간다. 3칸에서 자료에 해당 대목이 없으면 지어내지 않고
없다고 말하고 🌱로 남긴다.

차원별 질문 틀은 Paul의 소크라테스 질문 분류를 따른다: 정의→해명, 원리→근거/이유,
적용→함의/결과, 연결→다른 관점과의 비교.

검사기 항목은 AI 튜터 평가 분류(실수 식별 / 답 노출 금지 / 실행 가능한 안내 / 일관성)에서
가져왔다: 3칸 전에는 답을 노출하지 않고(새 용어 금지, 2칸은 힌트 출처의 용어만 허용),
한 턴은 질문 하나로 끝나며, 넘어갈 때의 피드백은 빠진 것을 반드시 말한다.

한 차원에만 매달리지 않게, 요구 차원이 둘 이상 약하면 다음 칸은 직전과 다른 차원을
겨눌 수 있다. 이미 한 질문은 전부 모아 두고 비슷한 문장을 다시 내보내지 않는다.

출처:
  - Graesser et al. (AutoTutor) / Nye et al. 2014 (OpenTutor) — pump·hint·prompt·assertion·summary
  - Chi et al. 1994 — prompted self-explanation (3칸의 "왜 그런지 네 말로")
  - Paul 1990; Paul & Elder — 소크라테스 질문 분류(차원별 질문 틀)
  - Maurya et al. 2025 — AI 튜터 응답 평가 통합 분류(검사기 항목)
"""
import logging
import re
from collections.abc import Iterable

from app.schemas.rag import DIMS

logger = logging.getLogger(__name__)

PROBE_STEP = 1      # pump/probe
HINT_STEP = 2       # hint + 좁힌 질문
ASSERT_STEP = 3     # assertion + self-explanation
LAST_STEP = ASSERT_STEP
MOVE_ON = None      # next_step 자리의 "이 주제는 끝"

QUESTION_MIN = 8
QUESTION_MAX = 160
DUP_THRESHOLD = 0.6   # 정규화 3-gram 자카드 — 이 이상이면 "같은 질문"으로 본다
HINT_MAX = 24         # 2칸 힌트로 보여줄 발췌 길이 상한. 짧아야 3칸이 보여줄 게 남는다

# 차원별 질문 틀. probe=열린 질문(1칸), narrow=조각 하나만 묻는 좁힌 질문(2칸),
# nudge=내용 없는 답에 다시 청할 때의 짧은 한마디. LLM 문장이 검사를 통과하지 못하면
# 이 표가 그대로 나간다 — 그래서 칸마다, 차원마다 다른 문장이어야 한다.
FRAMES: dict[str, dict[str, str]] = {
    "definition": {   # 해명(clarification)
        "probe": "네 말로 하면 그게 정확히 무슨 뜻이야?",
        "narrow": "네가 쓴 말 중에서 그게 '무엇'인지 가리키는 단어 하나만 골라볼래?",
        "nudge": "그게 뭐야?",
    },
    "mechanism": {    # 근거·이유(reasons/evidence)
        "probe": "왜 그렇게 되는 거야?",
        "narrow": "그 과정에서 가장 먼저 일어나는 단계 하나만 말해볼래?",
        "nudge": "왜 그렇게 돼?",
    },
    "application": {  # 함의·결과(implications/consequences)
        "probe": "이걸 쓰면 무슨 일이 생기고 어디에 쓰는지 말해볼래?",
        "narrow": "네가 직접 본 상황 하나만 예로 들어볼래?",
        "nudge": "어디에 써?",
    },
    "connection": {   # 다른 관점과의 비교(alternative viewpoints)
        "probe": "비슷한 다른 방식과 비교하면 뭐가 달라?",
        "narrow": "그 둘 사이에 다른 점 하나만 말해볼래?",
        "nudge": "뭐랑 달라?",
    },
}
DIM_ORDER = ("mechanism", "application", "connection", "definition")  # 동점이면 앞쪽을 먼저

# 피드백에서 "빠진 것"을 사람 말로. 모델 지식이 아니라 "무엇을 아직 안 말했나"일 뿐이다.
DIM_MISSING = {
    "definition": "그게 정확히 뭔지",
    "mechanism": "왜 그렇게 되는지",
    "application": "어디에 쓰는지",
    "connection": "다른 개념과 뭐가 다른지",
}

ASSERT_TEMPLATE = (
    '그럼 같이 보자. 네가 올린 자료에는 이렇게 적혀 있어.\n'
    '  "{excerpt}"  (출처: {source})\n'
    '이 문장이 왜 그렇게 되는지 네 말로 설명해볼래?'
)
NO_MATERIAL_MESSAGE = (
    "이건 네가 올린 자료에도 없네. 내가 지어내서 알려주진 않을게 — 🌱로 남겨두고 "
    "자료를 보충한 다음에 다시 물어볼게."
)
ACK_WITH_QUOTE = '아, 맞다 — 네가 말한 건 "{quote}"{particle}. '
ACK_PLAIN = "아, 맞다. 내가 놓쳤네. "
EMPTY_NUDGE = "아직 설명이 안 나왔어 — 한 문장이라도 좋아. {nudge}"
MAX_EMPTY_NUDGES = 2  # 이보다 더 보채지 않고 한 칸 내려간다

# 내용이 0인 답. 길이로 가려내면 "회전 방식"처럼 짧고 진짜인 답을 잡아먹으니 목록으로 둔다.
EMPTY_REPLIES = frozenset("""
ㅇㅇ ㅇ ㅇㅋ ㅇㅈ ㄴㄴ ㄱㄱ ㅋㅋ ㅋ ㅎㅎ ㅎ 응 어 음 아 네 예 넵 옹 그래 그치 맞아 맞어 ok 오키 굳
""".split())
# "방금 설명했잖아" 류 — 새 내용이 아니라 "이미 말했다"는 신호다.
META_MARKERS = ("설명했", "설명 했", "설명한거", "설명한 거", "말했잖", "말했어", "말했는데",
                "방금 말", "아까 말", "했잖아", "했는데 방금", "말한건", "말한 건")
# 포기 신호. 내용을 담은 긴 문장은 제외한다(그건 그냥 답이고 judge의 hedged가 잡는다).
GIVE_UP_MARKERS = ("몰라", "모르겠", "모름", "기억 안", "기억안", "패스", "넘어가", "스킵")
# 표지를 떼고 남은 말이 이보다 길면 내용이 있는 것이다 — 메타·포기 신호가 아니라 답이다.
# "아까 말했잖아, q랑 k를 내적해서 점수를 내고…"는 앞머리만 메타고 뒤가 전부 새 설명이다.
NO_CONTENT_MAX_LEN = 15
GIVE_UP_MAX_LEN = NO_CONTENT_MAX_LEN

# 질문에 늘 써도 되는 말 — 질문을 만드는 데 필요한 말이고 답을 알려주지 않는다. 차원별
# 질문 틀의 문장들도 같이 넣는다(템플릿이 통과하지 못하는 검사기는 쓸 수 없다).
# 검사는 어절 앞 두 글자로 한다: 한국어는 같은 말에 조사·어미가 붙어 모양이 바뀌는데
# ("쓰다/쓰면/쓰는"), 앞 두 글자는 거의 그대로 남는다. 느슨한 쪽으로 틀리게 맞춘 것이다 —
# 멀쩡한 질문이 탈락해 템플릿으로 떨어지는 쪽이, 새 용어 하나를 놓치는 쪽보다 아깝다.
SCAFFOLD_TEXT = " ".join((
    "그게 그거 그건 그걸 그런 그렇게 그래 그럼 그와 그중 거기 여기 저기",
    "이게 이거 이건 이걸 이런 이렇게 이와 이중 저거 그것 이것",
    "무슨 무엇 뭐 뭔 뭘 뭐라고 어떻게 어떤 어디 언제 어느 얼마 몇 왜 방금 아까",
    "네가 너는 니가 내가 우리 사람",
    "말 말로 말해 말할 말은 말을 말이 말고 한마디 설명 얘기 이야기",
    "다시 아직 먼저 가장 제일 조금 좀 더 또 중에 직접 정확 결국 한번 하나 하나만 둘 셋 한",
    "있어 있는 없어 없는 되는 된다 된 될까 돼 되게 하는 한다 하면 해볼래 해봐 해줄래 할까 했어 함께",
    "쓰는 쓰면 쓴다 써 썼 쓸 안 못 꼭",
    "생기고 생긴다 생겨 일어나는 나오는 나와 들어 들지 골라볼래 짚어 가리키는 일이 것",
    "보자 보면 볼래 봐 봤 본 같은 같아 다른 다르게 달라 차이 구분 비슷한 비교",
    "뜻 뜻이야 뜻하는 뜻한다 의미 이유 과정 단계 방식 상황 경우 부분 지점 예로 예를 예시 단어 문장",
    "자료 적혀 적힌 노트 출처 거야 건지 인지 일까 라고 라는 에서 으로 에게 부터 까지",
    "했는데 했지 했어 했을 했던 하지 하고 하는데 하거나 되는데 되면 된다면 인데 이고 이지",
    "라서 따라 따르면 어서 면서 지만 거든 근데 그런데 하자 보니 뿐 만약 혹시 그냥 바로",
    "뭐가 뭐를 뭐야 뭔지 뭘로 어째 왜냐 그래서 그러면 아니면 혹은 또는 그리고 그러니",
    "쪽이 쪽을 쪽은 둘을 둘이 둘 사이 셋을 결과 결과로 값 값이 값을 이름 종류 차례 순서",
    # 어느 주제에서도 답이 될 수 없는 일반 명사·동사. 이게 없으면 "원리가 어떻게 돼?"
    # 같은 평범한 질문이 "새 용어 노출"로 떨어진다(실측: 오너 대화의 탈락 사유 중 하나).
    "원리 목적 역할 기능 특징 조건 기준 영향 효과 장점 단점 필요 중요 핵심",
    "이용 이용하는 사용 사용하는 적용 동작 작용 포함 구체 구체적 자세 대신 때문 덕분",
))

def has_final_consonant(word: str) -> bool:
    """마지막 글자에 받침이 있나. 한글 음절이 아니면 없는 것으로 본다("RoPE"라고)."""
    last = (word or "").strip().strip("\"'“”‘’…").strip()
    if not last or not ("가" <= last[-1] <= "힣"):
        return False
    return (ord(last[-1]) - 0xAC00) % 28 != 0


def particle(word: str, with_final: str, without: str) -> str:
    """받침에 따라 조사를 고른다 — "계산라고"처럼 깨진 한국어가 매 턴 돌아오지 않게."""
    return with_final if has_final_consonant(word) else without


def _normalize(text: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", (text or "").lower())


def _trigrams(text: str) -> set[str]:
    s = _normalize(text)
    if len(s) < 3:
        return {s} if s else set()
    return {s[i:i + 3] for i in range(len(s) - 2)}


def similarity(a: str, b: str) -> float:
    """정규화 3-gram 자카드. 어미·공백·인용부호만 바꾼 같은 질문을 잡기 위한 것."""
    ta, tb = _trigrams(a), _trigrams(b)
    if not ta or not tb:
        return 1.0 if ta == tb else 0.0
    return len(ta & tb) / len(ta | tb)


def is_repeat(text: str, asked: Iterable[str]) -> bool:
    return any(similarity(text, prev) >= DUP_THRESHOLD for prev in asked or ())


_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_+./-]*|[0-9]+|[가-힣]+")


def word_prefixes(text: str) -> set[str]:
    """허용된 말들의 **어절 앞 두 글자** 집합.

    이어 붙인 문자열에서 부분 문자열을 찾으면 어절 경계를 넘어 우연히 맞는다 — "각 도형"의
    "각"과 "도형"이 붙어 "각도"가 되는 식으로, 학습자가 쓰지도 않은 용어가 통과한다.
    집합으로 비교하면 그 길이 막힌다.
    """
    return {w[:2] for w in _TOKEN.findall((text or "").lower()) if len(w) >= 2}


# 용언 활용형의 꼬리. 이걸로 끝나는 말은 아무리 길어도 개념 이름이 아니다 — "유지하는",
# "작동하는지"처럼 질문을 만드는 말이다.
VERBAL_TAIL = ("하는", "하는지", "한다", "하고", "하면", "하게", "하지", "해서", "해도", "해야",
               "했어", "했는지", "되는", "되는지", "된다", "되고", "되면", "되게", "됐어",
               "시키는", "시킨다", "지는", "주는", "있는", "없는", "같은", "라는", "이라는",
               "라고", "이라고", "가는", "오는", "보는", "쓰는", "나는", "드는", "두는",
               "인가", "인지", "일까", "할까", "될까", "시키면", "시켜", "시키고")
TERM_MIN_LEN = 3   # 개념 이름으로 볼 최소 길이. 두 글자는 "대해·모두"처럼 평범한 말이 너무 많다


def _is_concept_term(token: str) -> bool:
    """이 토큰이 '답이 될 수 있는 개념 이름'처럼 생겼나.

    실측(오너의 RoPE 대화 + 같은 입력 재현 6회): 학습자가 쓰지 않은 말이라는 이유로
    "대해·모두·말에·유지하는·이용하는"까지 떨어져 LLM 문장이 전부 탈락했다. 평범한 한국어
    낱말은 끝이 없어서 목록으로는 못 막는다 — 모양으로 가른다. 대신 두 글자 전문용어
    (조어·약어)는 통과할 수 있다. 답을 통째로 흘리는 쪽은 라틴 문자와 긴 합성어다.
    """
    return len(token) >= TERM_MIN_LEN and not token.endswith(VERBAL_TAIL)


def _reveals_new_term(text: str, allowed: str) -> str | None:
    """학습자도 자료도 쓰지 않은 용어를 돌려준다(없으면 None) — 그게 '답 노출'이다."""
    allowed_all = f"{allowed} {SCAFFOLD_TEXT}"
    prefixes = word_prefixes(allowed_all)
    lower = allowed_all.lower()
    for token in _TOKEN.findall(text or ""):
        if len(token) < 2:
            continue
        if token[0].isascii():   # quaternion·softmax — 답을 통째로 흘리는 쪽
            if token.lower() in lower:
                continue
            return token
        if token[:2] in prefixes:   # 조사·어미는 떨어져 나가도 앞 두 글자는 남는다
            continue
        if _is_concept_term(token):
            return token
    return None


def validate_question(text, *, allowed_text: str, asked: Iterable[str] = ()) -> str | None:
    """통과면 None, 떨어지면 이유 문자열. 떨어진 문장은 쓰지 않고 템플릿으로 간다."""
    if not isinstance(text, str):
        return "문장이 아님"
    q = " ".join(text.split())
    if not (QUESTION_MIN <= len(q) <= QUESTION_MAX):
        return f"길이({len(q)})"
    if q.count("?") != 1 or not q.endswith("?"):
        return "질문 하나로 끝나지 않음"
    if is_repeat(q, asked):
        return "이미 한 질문과 거의 같음"
    leaked = _reveals_new_term(q, allowed_text)
    if leaked:
        return f"새 용어 노출: {leaked}"
    return None


def next_step(step: int, *, skipped: bool = False) -> int | None:
    """미달이면 반드시 한 칸 내려간다 — 제자리에 머무는 경로는 없다(같은 질문 반복의 원인).

    포기 신호("몰라")는 바로 넘기지 않고 힌트 칸부터 — 못 꺼낸 지점을 표시한 직후가
    자료를 보기에 가장 좋은 때다. 마지막 칸이면 통과든 미달이든 넘어간다.
    """
    if step >= LAST_STEP:
        return MOVE_ON
    nxt = step + 1
    return max(nxt, HINT_STEP) if skipped else nxt


def pick_dim(weak: Iterable[str], last_dim: str | None = None) -> str:
    """다음에 겨눌 차원. 약한 차원이 둘 이상이면 직전과 다른 쪽으로 돌린다(한 곳 고착 방지)."""
    candidates = [d for d in DIM_ORDER if d in set(weak or ())] or list(DIM_ORDER)
    if last_dim in candidates and len(candidates) > 1:
        return candidates[(candidates.index(last_dim) + 1) % len(candidates)]
    return candidates[0]


# 이 말로 시작하는 조각은 인용해도 뜻이 없다 — 말버릇이지 설명이 아니다.
FILLER_LEAD = frozenset("그니까 그러니까 그러니 그래서 그런데 근데 음 어 아 저 그 뭐 뭐랄까 "
                        "암튼 아무튼 일단 약간 좀".split())


def hint_quote(quote: str = "") -> str:
    """학습자 말 중 힌트로 쓸 만한 조각. 쓸 게 없으면 빈 문자열 — 인용 없이 좁힌 질문만 한다.

    judge가 짚은 근거는 설명 한 뭉치일 때가 많다. 그걸 잘라 붙이면 "그니까 그 의미를
    차원으로 해서 인코딩 임베딩을 하잖아 queen, ki…"처럼 읽을 수 없는 인용이 된다.
    """
    head = clean_quote(quote or "", HINT_MAX)
    if not head or head.endswith("…"):     # 잘라야 할 만큼 길면 인용하지 않는다
        return ""
    return "" if head.split()[0] in FILLER_LEAD else head


def hint_lead(excerpt: str = "", quote: str = "") -> str:
    """2칸의 힌트. 자료 발췌가 있으면 그것, 없으면 학습자 자신의 말. 모델 지식은 쓰지 않는다."""
    if excerpt:
        head = _head(excerpt)
        return f'자료에는 "{head}"{particle(head, "이라고", "라고")} 적혀 있어. '
    head = hint_quote(quote)
    if head:
        return f'네가 "{head}"{particle(head, "이라고", "라고")} 한 데서 이어가 보자. '
    return ""


def _head(excerpt: str) -> str:
    """발췌의 앞부분만. 낱말 중간에서 자르지 않는다."""
    if len(excerpt) <= HINT_MAX:
        return excerpt
    cut = excerpt[:HINT_MAX]
    return (cut[:cut.rfind(" ")] if " " in cut else cut).rstrip() + "…"


# 인용 꼬리에서 떼는 조사·어미. 긴 것부터 본다("으로"를 "로"보다 먼저).
# 뗀 뒤 두 글자가 남지 않으면 떼지 않는다 — "경로"의 "로"까지 떼면 말이 아니게 된다.
# 뜻을 더하는 보조사(도·만·와·과·까지)는 남긴다 — "최댓값만"에서 "만"을 떼면 뜻이 바뀐다.
QUOTE_TAIL = ("이라고", "라고", "으로서", "이라는", "라는", "으로", "에서", "에게", "처럼",
              "로", "을", "를", "은", "는", "이", "가", "의", "에")


def clean_quote(text: str, limit: int) -> str:
    """학습자 말 인용을 사람이 읽을 수 있게 다듬는다 — 낱말 중간 절단과 꼬리 조사를 없앤다.

    judge가 짚은 근거는 문장 한 조각이라 길고, 글자 수로 자르면 "queen, ki…"처럼
    낱말 중간에서 끊긴다. 끝이 조사로 끝나면("방법론으로"라고) 어색하게 읽힌다.
    """
    quote = " ".join((text or "").split())
    truncated = len(quote) > limit
    if truncated:
        cut = quote[:limit]
        quote = (cut[:cut.rfind(" ")] if " " in cut else cut)
    quote = quote.rstrip(" ,.·…")
    for tail in QUOTE_TAIL:
        if quote.endswith(tail) and len(quote) - len(tail) >= 2:
            quote = quote[:-len(tail)]
            break
    return f"{quote}…" if truncated else quote


def hint_source_text(excerpt: str = "", quote: str = "") -> str:
    """2칸에서 새 용어로 쓰는 게 허용되는 출처 — 힌트에 실제로 들어간 말뿐."""
    return _head(excerpt) if excerpt else hint_quote(quote)


def assertion_question(excerpt: str, source: str) -> str:
    return ASSERT_TEMPLATE.format(excerpt=excerpt, source=source)


def empty_nudge(dim: str) -> str:
    return EMPTY_NUDGE.format(nudge=FRAMES[dim]["nudge"])


def acknowledge(quote: str = "") -> str:
    if not quote:
        return ACK_PLAIN
    return ACK_WITH_QUOTE.format(quote=quote, particle=particle(quote, "이었어", "였어"))


def _template(step: int, dim: str, *, quote: str = "", excerpt: str = "", source: str = "",
              topic: str = "") -> str:
    """그 칸·그 차원의 고정 문장. 보여줄 게 없으면 빈 문자열."""
    if step >= ASSERT_STEP:
        return assertion_question(excerpt, source) if excerpt else ""
    if step == HINT_STEP:
        return f'{hint_lead(excerpt, quote)}{FRAMES[dim]["narrow"]}'
    lead = f'방금 "{quote}"{particle(quote, "이라고", "라고")} 했는데, ' if quote else ""
    return (f'{lead}{FRAMES[dim]["probe"]}' if lead
            else f"{topic} 얘기를 조금 더 해보자. {FRAMES[dim]['probe']}")


def fallback_question(step: int, dim: str, *, asked: Iterable[str] = (), **kw) -> str:
    """템플릿도 LLM 문장과 같은 되묻기 검사를 받는다.

    검사를 받지 않으면 "LLM이 되묻는 문장을 써서 탈락 → 템플릿이 또 되묻는 문장" 이
    되어 사용자에게는 결국 같은 질문이 간다. 걸리면 같은 칸 다른 차원 → 다음 칸
    순서로 피하고, 그래도 다 걸리면 첫 문장을 쓴다(더 나은 수가 없다).
    """
    asked = list(asked or ())
    other = pick_dim(DIM_ORDER, dim)
    tries = [(step, dim), (step, other)]
    nxt = next_step(step)
    if nxt is not None:
        tries += [(nxt, dim), (nxt, other)]
    first = ""
    for s, d in tries:
        text = _template(s, d, **kw)
        if not text:
            continue
        first = first or text
        if not is_repeat(text, asked):
            return text
    return first


def build_question(step: int, dim: str, *, quote: str = "", excerpt: str = "", source: str = "",
                   learner_words: str = "", topic: str = "", asked: Iterable[str] = (),
                   write=None, on_reject=None) -> tuple[str, str]:
    """(질문 문장, 누가 썼나). 누가 썼나 = template · llm · llm_rejected(검사 탈락 → 템플릿).

    3칸은 템플릿만 쓴다 — 자료 문장을 그대로 보여주는 자리라 LLM이 손댈 게 없다.
    """
    if step >= ASSERT_STEP:
        return assertion_question(excerpt, source), "template"

    allowed_extra = hint_source_text(excerpt, quote) if step == HINT_STEP else ""
    fallback = fallback_question(step, dim, asked=asked, quote=quote, excerpt=excerpt,
                                 source=source, topic=topic)

    if write is None:
        return fallback, "template"
    allowed = " ".join(filter(None, (learner_words, topic, allowed_extra)))
    try:
        candidate = write(step=step, dim=dim, quote=quote, hint=allowed_extra,
                          topic=topic, learner_words=learner_words, asked=list(asked or ()))
    except Exception as exc:
        return fallback, _rejected(f"{type(exc).__name__}: {exc}", step, dim, on_reject)
    reason = validate_question(candidate, allowed_text=allowed, asked=asked)
    if reason is None:
        return " ".join(candidate.split()), "llm"
    return fallback, _rejected(reason, step, dim, on_reject)


def _rejected(reason: str, step: int, dim: str, on_reject=None) -> str:
    """왜 템플릿으로 떨어졌는지 남긴다 — 이유를 버리면 "전부 탈락"의 원인을 다시 재현해야 한다."""
    logger.info("꼬리질문 LLM 문장 탈락 step=%d dim=%s 이유=%s", step, dim, reason)
    if on_reject is not None:
        on_reject(reason)
    return "llm_rejected"


def feedback_line(quote: str = "", weak: Iterable[str] = (), *, assisted: bool = False) -> str:
    """넘어갈 때의 한 줄 — 맞은 것은 학습자 말 그대로 인용하고, 빠진 것은 반드시 말한다."""
    missing = [DIM_MISSING[d] for d in DIMS if d in set(weak or ())]
    if assisted:
        head = "좋아, 자료를 보고 정리했네"
    elif quote or not missing:
        head = "좋아"
    else:
        head = "일단 여기까지 하자"   # 인용할 것도 없는데 "좋아"라고 하면 빈말이 된다
    # 판정은 깊이를 보지 평가하지 않는다 — "정확해"라고 하면 틀린 설명을 칭찬하게 된다
    parts = [f'{head} — "{quote}"까지는 나왔어.' if quote else f"{head}."]
    if missing:
        parts.append(f"{', '.join(missing)}는 아직 안 나왔어.")
    elif not assisted:
        parts.append("물어본 건 다 나왔어.")
    if assisted:
        parts.append("자료 없이도 나오는지 복습 때 다시 물어볼게.")
    return " ".join(parts)


def _without(text: str, markers) -> int:
    """표지를 다 떼고 남은 글자 수. 남은 게 많으면 그건 표지가 아니라 답의 앞머리다."""
    rest = text
    for marker in markers:
        rest = rest.replace(marker, "")
    return len(re.sub(r"[\s.!~?,·…]+", "", rest))


def mentions_earlier(text: str) -> bool:
    """"아까 말했잖아"처럼 이미 말했다고 짚는 발화인가 — 내용이 있든 없든.

    내용이 있으면 답으로 처리하지만, 짚은 것 자체는 인정해줘야 한다(인사말만 앞에 붙는다).
    """
    return any(m in (text or "") for m in META_MARKERS)


def classify_reply(text: str) -> str:
    """"" (보통 답) · empty(내용 0) · meta("설명했잖아") · give_up("몰라"). 판정 LLM 앞에서 돈다.

    메타·포기로 보는 것은 **표지를 떼면 남는 말이 거의 없을 때**뿐이다. "아까 말했잖아,
    q랑 k를 내적해서…"를 메타로 처리하면 뒤에 붙은 새 설명이 채점도 저장도 되지 않고
    사라진다 — 사용자가 두 번째로 공들여 쓴 말이 통째로 버려지는 것이라 가장 나쁘다.
    """
    raw = (text or "").strip()
    stripped = re.sub(r"[\s.!~?,·…]+", "", raw)
    if not stripped or stripped.lower() in EMPTY_REPLIES:
        return "empty"
    if mentions_earlier(raw) and _without(raw, META_MARKERS) <= NO_CONTENT_MAX_LEN:
        return "meta"
    if len(stripped) <= GIVE_UP_MAX_LEN and any(m in raw for m in GIVE_UP_MARKERS):
        return "give_up"
    return ""
