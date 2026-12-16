from app.rag.graph import route_start


def _go(state, **cfg):
    return route_start(state, {"configurable": cfg})


def test_세션_중에는_mode와_상관없이_입력이_답이다():
    assert _go({"pending": ["RAG"]}, mode="qa") == "study"
    assert _go({"pending": ["RAG"]}, mode="recall") == "study"


def test_세션_밖에서는_사용자가_고른_mode를_따른다():
    assert _go({}, mode="qa") == "qa"
    assert _go({"pending": []}, mode="recall") == "begin"


def test_주제_확인_카드가_열려_있으면_확인으로_간다():
    assert _go({"pending": ["RAG"], "awaiting_topic_confirm": True}, mode="recall") == "confirm_topics"


def test_내_말로_설명해보기는_늘_시작_노드로_간다():
    assert _go({"pending": ["RAG"]}, mode="recall", action="explain_this") == "begin"
