"""자료 발췌 고르기 — 마크다운 날것에서 사람이 읽을 한 문장만 뽑는다.

2칸의 힌트와 3칸의 발췌는 학습자가 올린 자료를 **그대로 보여주는** 자리다. 청크의 첫 줄을
기계적으로 자르면 `### Transformer Overview In ["Attention Is All You Need"](https://…`
처럼 제목·링크 문법·URL이 사용자 앞에 그대로 나간다(2026-12-10 오너 로컬 테스트).

그래서 순서는 이렇다:
  1. 제목줄(`#`), 코드블록, 표 구분선, 링크만 있는 줄을 버린다.
  2. `[글자](주소)`는 글자만, 맨 URL·강조·백틱은 지운다.
  3. 남은 글을 문장으로 나누고, 문장 꼴이 아닌 것(제목 같은 짧은 조각)을 버린다.
  4. 남은 문장 중 **주제어와 가장 많이 겹치는** 문장을 고른다(물어본 차원의 단서가 있으면 가산).
  5. 쓸 만한 문장이 없으면 빈 문자열 — 호출부는 "발췌가 없다"로 처리한다(지어내지 않는다).
"""
import re
from collections.abc import Iterable

EXCERPT_MAX = 160
SENTENCE_MIN = 12       # 이보다 짧은 조각은 문장이 아니라 제목·라벨이다
UNTERMINATED_MIN = 30   # 마침표 없이 끝나는 조각은 이만큼 길어야 문장으로 본다
LINK_ONLY_SHARE = 0.5   # 줄의 절반 넘게 링크·URL이면 인용할 말이 없는 줄이다

_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}(\s|$)")
_RULE = re.compile(r"^\s*([-*_=]\s*){3,}$|^\s*\|?[\s:|-]{3,}\|?\s*$")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_QUOTE = re.compile(r"^\s*>+\s?")
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MARKS = re.compile(r"\*\*|__|~~|`+")
# 마크다운 안의 HTML: 주석, 여는·닫는·자기닫는 태그(`<a name='why'></a>`, `<br>`, `<img src=… />`,
# 여러 줄에 걸친 `<div class=…>`). `<` 뒤에 글자가 와야 태그다 — "a < b"는 건드리지 않는다.
_HTML = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>]*>", re.DOTALL)
# 수식은 인용하지 않는다 — 문장 안에 있으면 그 문장을 버린다("y_j = \\sum …").
_MATH = re.compile(r"\$\$|\$[^$\n]+\$|\\\(|\\\)|\\\[|\\\]|\\[A-Za-z]{2,}")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*|[0-9]+|[가-힣]+")
_ABBREV = ("et al.", "e.g.", "i.e.", "vs.", "etc.", "Fig.", "fig.", "No.", "cf.")
_HOLD = "\u0001"   # 약어 점을 문장 끝으로 오해하지 않게 잠깐 바꿔 두는 글자
_TERMINAL = re.compile(r"[.!?。…]$|(?:다|요|죠|음|함|임|니다|까)$")

# 물어본 차원의 단서 — 같은 주제어 겹침이면 이쪽 문장을 먼저 고른다(약한 가산점).
DIM_CUES: dict[str, tuple[str, ...]] = {
    "definition": ("이다", "란 ", "이란", "정의", "말한다", "의미", " is ", " are ", "refers", "introduced"),
    "mechanism": ("때문", "위해", "통해", "해서", "하여", "으로써", "따라", "because", " by ", "which",
                  " via ", "through", " using ", "so that", " use ", " uses ", " pass ", "compute",
                  "calculat", " apply", " applies", " derive", " enable", " allow", "multiplie"),
    "application": ("사용", "활용", "적용", "쓰인", "쓴다", "예를", "예시", " use", "application", "example"),
    "connection": ("비교", "반면", "달리", "차이", "보다", "대신", "unlike", "compared", "versus", "while "),
}


def _link_share(line: str) -> float:
    """줄에서 링크 문법·URL이 차지하는 글자 비율."""
    squashed = re.sub(r"\s+", "", line)
    if not squashed:
        return 1.0
    spans = sum(len(re.sub(r"\s+", "", m.group(0))) for m in _LINK.finditer(line))
    rest = _LINK.sub("", line)
    spans += sum(len(re.sub(r"\s+", "", m.group(0))) for m in _URL.finditer(rest))
    return spans / len(squashed)


def _plain(line: str) -> str:
    """한 줄에서 마크다운 문법을 걷어낸다 — 글자만 남긴다."""
    line = _LINK.sub(lambda m: m.group(1), line)
    line = _URL.sub("", line)
    line = _MARKS.sub("", line)
    line = line.replace('"', "'").replace("“", "'").replace("”", "'")   # 겹따옴표 안에 다시 쓰이므로
    line = _QUOTE.sub("", line)
    line = _BULLET.sub("", line)
    return " ".join(line.split())


def paragraphs(text: str, drop_prefix: str = "") -> list[str]:
    """제목·코드·표 구분선·링크뿐인 줄을 버리고, 이어지는 줄을 문단으로 묶는다.

    제목줄은 문단을 끊는다 — 안 그러면 제목 글자가 다음 문단 첫머리에 붙는다.
    """
    text = _HTML.sub("\n", text or "")   # 태그는 줄바꿈으로 — 태그만 있는 줄이 문단을 끊게 한다
    if drop_prefix and text.lstrip().startswith(drop_prefix):
        text = text.lstrip()[len(drop_prefix):]   # 색인이 청크 앞에 붙인 "h1 > h2" 머리글
    out, current, in_fence = [], [], False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not line.strip() or _HEADING.match(line) or _RULE.match(line):
            if current:
                out.append(" ".join(current))
                current = []
            continue
        if _link_share(line) >= LINK_ONLY_SHARE:
            continue
        plain = _plain(line)
        if plain:
            current.append(plain)
    if current:
        out.append(" ".join(current))
    return out


def _split(paragraph: str) -> list[str]:
    for abbr in _ABBREV:
        paragraph = paragraph.replace(abbr, abbr.replace(".", _HOLD))
    parts = re.split(r"(?<=[.!?。])\s+(?=[\"'“(A-Z가-힣0-9])", paragraph)
    return [p.replace(_HOLD, ".").strip() for p in parts if p.strip()]


# 제목에서 대문자로 안 쓰는 작은 말
_SMALL = frozenset("a an and as at by for in of on or the to with vs via".split())
TITLE_MAX_WORDS = 8


def _is_title(text: str) -> bool:
    """"Permutation Invariance of Self-Attention Layers." — 마침표만 붙은 영문 제목형 줄.

    작은 말을 뺀 낱말이 거의 다 대문자로 시작하고 길지 않으면 문장이 아니라 제목이다.
    "The Transformer is a model."처럼 소문자 동사가 섞이면 문장이다.
    """
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", text) if w.lower() not in _SMALL]
    if re.search(r"[가-힣]", text) or len(words) < 2 or len(words) > TITLE_MAX_WORDS:
        return False
    return sum(w[0].isupper() for w in words) / len(words) >= 0.75


def _is_sentence(text: str) -> bool:
    if _is_title(text):
        return False
    if len(text) < SENTENCE_MIN or len(_TOKEN.findall(text)) < 3 or _MATH.search(text):
        return False
    return bool(_TERMINAL.search(text)) or len(text) >= UNTERMINATED_MIN


def sentences(text: str, drop_prefix: str = "") -> list[str]:
    """인용해도 되는 문장들 — 제목·링크·짧은 조각은 빠져 있다."""
    found = []
    for para in paragraphs(text, drop_prefix):
        found.extend(s for s in _split(para) if _is_sentence(s))
    return found


def _fit(sentence: str) -> str:
    """너무 긴 문장은 낱말 경계에서 자른다."""
    if len(sentence) <= EXCERPT_MAX:
        return sentence
    cut = sentence[:EXCERPT_MAX]
    cut = cut[:cut.rfind(" ")] if " " in cut else cut
    return cut.rstrip(" ,;:·") + "…"


def usable(text: str) -> str:
    """이미 골라진 발췌(또는 날것 청크)에서 인용할 첫 문장. 쓸 게 없으면 빈 문자열."""
    found = sentences(text)
    return _fit(found[0]) if found else ""


def _norm(token: str) -> str:
    token = token.lower()
    return token[:-1] if token.isascii() and len(token) > 3 and token.endswith("s") else token


def topic_terms(topic: str) -> list[str]:
    return [_norm(t) for t in _TOKEN.findall(topic or "") if len(t) >= 2]


def overlap(sentence: str, terms: Iterable[str]) -> int:
    """주제어가 문장에 몇 개 나오나. 한국어는 앞 두 글자로 비교해 조사·어미를 흘린다."""
    words = [_norm(w) for w in _TOKEN.findall(sentence)]
    count = 0
    for term in terms:
        if term.isascii():
            hit = any(w.startswith(term) or term.startswith(w) and len(w) >= 4 for w in words)
        else:
            hit = any(w[:2] == term[:2] for w in words if not w.isascii())
        count += hit
    return count


# 정의형 문장 — "X is a …", "X refers to …", "X란 …", "X는 …이다". 이게 "X is beginning to replace …"
# 같은 평서문보다 먼저 골라져야 정의를 묻는 질문에 자료를 보여주는 뜻이 있다.
_DEF_STRONG = re.compile(
    r"\b(?:is|are|was|were)\s+(?:a|an|the)\b|\brefers?\s+to\b|\bis\s+defined\s+as\b"
    r"|\b(?:known|called|termed)\s+as\b|\bconsists?\s+of\b|이란|란\s|(?:은|는)\s[^.]{0,40}(?:이다|입니다|말한다)",
    re.IGNORECASE)


def cue_score(sentence: str, dim: str | None, terms: list[str]) -> int:
    """물어본 차원에 이 문장이 얼마나 맞나(0~3). 겹침이 같을 때 고르는 기준이다."""
    cues = DIM_CUES.get(dim or "", ())
    padded = f" {sentence.lower()} "
    score = 1 if any(c in padded for c in cues) else 0
    if dim == "definition":
        if _DEF_STRONG.search(sentence):
            score += 1
        if _topic_is_subject(sentence, terms):
            score += 1   # 주제가 문장의 주어 자리에 있다 — "Transformers are …"
    return score


def _topic_is_subject(sentence: str, terms: list[str]) -> bool:
    """문장 앞머리에 주제어가 낱말 그대로 있나. "StyleGAN is …"의 GAN은 주제가 아니다."""
    words = [_norm(w) for w in _TOKEN.findall(sentence)][:4]
    return any(w == t if t.isascii() else (w[:2] == t[:2] and not w.isascii())
               for t in terms for w in words if len(w) >= 2)


def fits_dim(sentence: str, dim: str | None, terms: list[str]) -> bool:
    """물어본 차원의 근거로 보여줄 만한 문장인가. 차원을 안 정했으면 늘 참.

    주제어가 들어 있다는 것만으로는 부족하다 — 정의를 물었는데 "X는 Y의 확장이다" 같은
    관계 문장을 보여주면 학습자는 엉뚱한 자료를 본다(2026-12-15 오너 GAN 테스트).
    정의는 주제가 주어이고 정의형이어야 하고, 나머지는 그 차원의 단서가 있어야 한다.
    """
    if not dim:
        return True
    if dim == "definition":
        return _topic_is_subject(sentence, terms) and cue_score(sentence, dim, terms) >= 2
    return cue_score(sentence, dim, terms) >= 1


def pick_excerpt(chunks: list[tuple[str, str]], topic: str, dim: str | None = None) -> tuple[str, int]:
    """(발췌 문장, 그 문장이 나온 청크의 순번). 쓸 만한 문장이 없으면 ("", -1).

    chunks: (청크 본문, 색인이 앞에 붙인 머리글) 목록 — 검색 순위 순서다.
    주제어와 하나도 안 겹치는 문장은 고르지 않는다: 청크 전체가 비슷하다고 해서 그 안의
    아무 문장이나 주제의 설명인 것은 아니다.
    """
    terms = topic_terms(topic)
    best, best_key = ("", -1), None
    for rank, (text, prefix) in enumerate(chunks):
        for sentence in sentences(text, prefix):
            hits = overlap(sentence, terms)
            if terms and hits == 0:
                continue
            if not fits_dim(sentence, dim, terms):
                continue
            cue = cue_score(sentence, dim, terms)
            # 겹침이 먼저, 차원 단서가 그다음, 길이가 알맞은 것, 순위가 앞선 것 순서.
            key = (hits, cue, len(sentence) <= EXCERPT_MAX, -rank, -len(sentence))
            if best_key is None or key > best_key:
                best, best_key = (sentence, rank), key
    if best_key is None:
        return "", -1
    return _fit(best[0]), best[1]
