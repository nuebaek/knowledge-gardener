"""자료 발췌 — 마크다운 날것이 아니라 읽을 수 있는 한 문장, 그리고 그 문서의 진짜 경로.

2026-12-10 오너 로컬 테스트: 3칸에 `### Transformer Overview In ["Attention Is All You Need"](https://…`
가 그대로 나갔고, 출처는 "자료"였다.
"""
from langchain_core.documents import Document

from app.domain import excerpt as ex
from app.domain import followup as f
from app.rag import chain

CHUNK = (
    "### Transformer Overview\n"
    'In ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762), Vaswani et al. introduced '
    "the Transformer, which introduces parallelization using self-attention instead of recurrence. "
    "This makes training faster.\n"
    "- [Paper](https://arxiv.org/abs/1706.03762)\n"
    "- [Code](https://github.com/x/y)\n"
)


def test_markdown_syntax_is_stripped_and_a_title_is_never_a_sentence():
    found = ex.sentences(CHUNK)
    assert found[0].startswith("In 'Attention Is All You Need', Vaswani et al. introduced the Transformer")
    for s in found:
        assert "#" not in s and "](" not in s and "http" not in s
    assert "Transformer Overview" not in found       # 제목줄
    assert not any("Paper" in s or "Code" in s for s in found)   # 링크뿐인 목록


def test_an_abbreviation_dot_does_not_end_the_sentence():
    assert ex.sentences("Vaswani et al. introduced the Transformer for translation tasks.") == [
        "Vaswani et al. introduced the Transformer for translation tasks."]


def test_a_chunk_with_nothing_quotable_has_no_excerpt():
    assert ex.usable("### Transformer Overview") == ""
    assert ex.usable("[Paper](https://arxiv.org/abs/1706.03762)") == ""
    assert ex.usable("**Transformer Overview**") == ""
    assert ex.pick_excerpt([("### Transformer Overview\n[Paper](https://x.org/a)", "")], "Transformer")[0] == ""


def test_the_sentence_that_overlaps_the_topic_wins_over_the_first_one():
    chunk = ("이 문서는 2026년 8월에 정리했다. 점심 메뉴는 국밥이었다. "
             "셀프 어텐션은 문장 안의 단어 쌍 관계를 계산해서 가중합을 만든다.")
    sentence, rank = ex.pick_excerpt([(chunk, "")], "셀프 어텐션")
    assert sentence.startswith("셀프 어텐션은")
    assert rank == 0


def test_a_sentence_that_never_mentions_the_topic_is_not_chosen():
    chunk = "점심 메뉴는 국밥이었다. 날씨가 좋아서 산책을 했다."
    assert ex.pick_excerpt([(chunk, "")], "셀프 어텐션") == ("", -1)


def test_the_asked_dimension_breaks_a_tie_between_equal_overlaps():
    chunk = ("Transformer is a model architecture. "
             "Transformer works because self-attention relates every token to every other token.")
    why, _ = ex.pick_excerpt([(chunk, "")], "Transformer", "mechanism")
    what, _ = ex.pick_excerpt([(chunk, "")], "Transformer", "definition")
    assert "because" in why
    assert what.startswith("Transformer is a model")


def test_the_section_header_the_index_prepends_is_not_quoted():
    chunk = "Transformers > Overview\n\nTransformer는 병렬로 학습하는 모델 구조다."
    assert ex.sentences(chunk, "Transformers > Overview") == ["Transformer는 병렬로 학습하는 모델 구조다."]


def test_a_long_sentence_is_cut_at_a_word_boundary():
    long = "Transformer " + "attention " * 40 + "ends here."
    cut = ex.usable(long)
    assert cut.endswith("…") and len(cut) <= ex.EXCERPT_MAX + 1
    assert not cut[:-1].endswith("atten")


def test_the_hint_never_quotes_a_heading_fragment():
    """2칸 힌트가 "### Transformer…"를 인용하던 문제."""
    assert f.hint_lead("### Transformer Overview") == ""
    assert "###" not in f.hint_lead(CHUNK)
    assert f.hint_lead("### Transformer Overview", quote="차원을 회전시켜서") == \
        '네가 "차원을 회전시켜서"라고 한 데서 이어가 보자. '


class _Store:
    def __init__(self, hits):
        self.hits = hits

    def similarity_search_with_relevance_scores(self, query, k):
        return self.hits[:k]


class _Revision:
    def __init__(self, hits):
        self.vectorstore = _Store(hits)


def test_the_source_is_the_documents_real_path(monkeypatch):
    """청크 메타데이터의 키는 `source`다. 예전에는 없는 `source_path`를 읽어 늘 "자료"였다."""
    from app.core import index
    path = "data/writer/til/2026-08-06-transformer-notes.md"
    hits = [(Document(page_content=CHUNK, metadata={"source": path}), 0.9)]
    monkeypatch.setattr(index, "open_active", lambda user_id, embeddings: _Revision(hits))
    monkeypatch.setattr(chain, "build_embeddings", lambda *a, **k: None)

    sentence, source = chain.search_excerpt(1, "Transformers", "definition")

    assert source == path
    assert sentence.startswith("In 'Attention Is All You Need'") and "](" not in sentence


def test_nothing_quotable_in_a_close_chunk_means_no_excerpt(monkeypatch):
    from app.core import index
    hits = [(Document(page_content="### Transformer Overview\n[Paper](https://x.org/a)",
                      metadata={"source": "a.md"}), 0.9)]
    monkeypatch.setattr(index, "open_active", lambda user_id, embeddings: _Revision(hits))
    monkeypatch.setattr(chain, "build_embeddings", lambda *a, **k: None)
    assert chain.search_excerpt(1, "Transformers") == ("", "")
