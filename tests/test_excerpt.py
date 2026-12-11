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


# ---------------- 오너의 실제 색인으로 돌려본 결과(data/processed/*.md) ----------------

# transformers.md의 실제 문단. 문장 끝에 HTML 앵커(<a name='why'></a>)가 붙은 채로 나갔다.
REAL_TRANSFORMERS = (
    "Transformers are highly\n"
    "scalable and highly parallelizable, allowing for faster training, larger models, and better performance across vision\n"
    "and language tasks. Transformers are beginning to replace RNNs and LSTMs and may soon replace convolutions as well.\n"
    "\n"
    "<a name='why'></a>\n"
    "\n"
    "### Why Transformers?\n"
)
REAL_SELF_ATTENTION = (
    "While we explain the general attention layer above, the self-attention layer refers to the special case where similar to\n"
    "the key and value vectors, the query vectors \\\\(Q\\\\) are also expressed as a linear transformation of the input vectors:\n"
    "\\\\(Q = X W_q\\\\) where \\\\(W_q\\\\) is of shape \\\\(D_x \\times D_k\\\\). With this expression of query vectors as a linear\n"
    "function of the inputs, the attention layer is self-contained. This is illustrated on the right of the figure above.\n"
)


def test_an_html_anchor_after_a_sentence_is_not_part_of_the_excerpt():
    """실제 문장: "…replace convolutions as well. <a name='why'></a>" (transformers.md)."""
    sentence, _ = ex.pick_excerpt([(REAL_TRANSFORMERS, "")], "Transformers", "definition")
    assert "<" not in sentence and "name=" not in sentence
    assert sentence.endswith("as well.")
    assert sentence.startswith("Transformers are")


def test_html_tags_are_stripped_like_markdown():
    for html in ("<a name='why'></a>", "<br>", "<br/>", "<img src='a.png' alt='fig' />",
                 "<div class='fig\n figcenter'>", "</div>", "<!-- note -->"):
        assert ex.usable(html) == "", html
    found = ex.sentences("The model reads <b>every</b> token<br>and compares all of them at once.")
    assert found == ["The model reads every token and compares all of them at once."]
    # 꺾쇠가 태그가 아닌 경우는 건드리지 않는다
    assert ex.sentences("If a < b then c > d holds true for all of these cases.") == [
        "If a < b then c > d holds true for all of these cases."]


def test_a_sentence_with_a_formula_is_never_quoted():
    """수식이 섞인 문장("…\\(Q = X W_q\\)…")은 읽을 수 없어서 인용하지 않고, 수식 없는 다음 문장을 쓴다."""
    sentence, _ = ex.pick_excerpt([(REAL_SELF_ATTENTION, "")], "self-attention", "mechanism")
    assert sentence == "With this expression of query vectors as a linear function of the inputs, the attention layer is self-contained."
    assert "\\" not in sentence


def test_a_definition_is_asked_with_the_sentence_that_defines():
    """같은 청크에서도 정의에는 정의형 문장, 원리에는 동작을 말하는 문장이 고른다."""
    chunk = (
        "Transformers are beginning to replace RNNs and LSTMs and may soon replace convolutions as well. "
        "A Transformer is a model that relates every token to every other token with attention. "
        "Transformers are great for long input sequences since the attention calculation looks at all inputs."
    )
    definition, _ = ex.pick_excerpt([(chunk, "")], "Transformer", "definition")
    mechanism, _ = ex.pick_excerpt([(chunk, "")], "Transformer", "mechanism")
    assert definition.startswith("A Transformer is a model")
    assert "since the attention calculation" in mechanism
    assert definition != mechanism


def test_korean_definition_forms_rank_first_for_definition():
    chunk = ("셀프 어텐션을 쓰면 문장이 길어져도 학습이 빠르다. "
             "셀프 어텐션이란 한 문장 안의 단어끼리 서로의 관계를 계산하는 방식이다.")
    sentence, _ = ex.pick_excerpt([(chunk, "")], "셀프 어텐션", "definition")
    assert "란" in sentence and "방식이다" in sentence


REAL_FIGCAPTION = (
    "**Permutation Invariance.** It is worth noting that the self-attention layer is invariant to the order of the "
    "input vectors: if we apply a permutation to the input vectors, the outputs will be permuted in exactly the "
    "same way. This is illustrated in the following diagram.\n\n"
    '<div class="fig figcenter fighighlight">\n'
    '  <img src="/assets/att/permutation.png" width="55%">\n'
    '  <div class="figcaption">Permutation Invariance of Self-Attention Layers.</div>\n'
    "</div>\n"
)


def test_a_caption_that_is_only_a_title_with_a_period_is_not_a_sentence():
    """data/processed/attention.md의 실제 그림 캡션이 3단계 발췌로 나왔다(2026-12-11)."""
    assert "Permutation Invariance of Self-Attention Layers." not in ex.sentences(REAL_FIGCAPTION)
    sentence, _ = ex.pick_excerpt([(REAL_FIGCAPTION, "")], "Permutation Invariance", "definition")
    assert "figcaption" not in sentence and not sentence.startswith("Permutation Invariance of")
    assert sentence.startswith("It is worth noting")


def test_titles_are_dropped_but_real_sentences_stay():
    for title in ("Attention Is All You Need.", "Positional Encoding of Input Vectors.", "Self-Attention Layers."):
        assert not ex.sentences(title + " "), title
    for real in ("The Transformer is a model that relies on attention.",
                 "RoPE는 회전으로 위치 정보를 넣는 방법이다.",
                 "Transformers are beginning to replace RNNs and LSTMs as well."):
        assert ex.sentences(real), real
