"""근거 오염 — 학습자의 (틀린) 설명이 검색 재료가 되면 안 된다.

왜 이게 치명적인가: 이 앱은 "내 자료를 근거로" 답한다. 학습자가 틀리게 설명한 문장이
검색 색인에 들어가면, 다음에 같은 개념을 물었을 때 **자기가 틀리게 말한 문장을 근거로**
인용하는 답이 나온다. 틀린 이해가 자료의 권위를 입고 되돌아오는 되먹임이다.

막는 방법은 필터가 아니라 **저장 위치**다. 학습 기록은 `attempts`에만 있고
`documents`(= 검색 대상)에는 절대 들어가지 않는다. 그래서 "검색 결과에서 걸러내기"
같은 런타임 분기가 없다 — 애초에 색인될 재료에 없다.

이 테스트는 그 경계를 지키는 감시자다. 재현 방법: 학습자의 틀린 문장을 세션 기록으로
저장한 뒤, 검색이 실제로 쓰는 재료(색인되는 청크)에 그 문장이 몇 건 있는지 센다. 0이어야 한다.
"""
import pytest
from langchain_core.messages import AIMessage

from app.core import catalog, index
from app.rag import chain
from app.writer import writer
# 업그레이드 경로 테스트가 쓰는 색인 테스트의 장비 — 가짜 임베딩과 tmp 트리 픽스처
from tests.test_index_revisions import KeywordEmbeddings, library, seed  # noqa: F401

# 세상에 이 문장이 존재하는 곳은 학습자의 틀린 설명 안뿐이다 — 자료에는 없다.
WRONG_SENTENCE = "드롭아웃은 학습률을 0으로 만들어서 가중치를 얼려두는 장치야"


class _EchoLLM:
    """노트 편집 LLM 대신 입력을 그대로 돌려준다 — 사용자 원문이 파일까지 가는지 보려고."""

    def invoke(self, messages):
        return AIMessage("\n".join(str(m.content) for m in messages))


@pytest.fixture
def session_record(isolated_writer, catalog_db, monkeypatch):
    """인출 세션이 끝나 학습자의 설명이 기록으로 저장된 상태를 만든다."""
    monkeypatch.setattr(writer, "default_llm", lambda: _EchoLLM())
    # 색인 재료를 읽는 쪽(chain)도 테스트 트리를 보게 맞춘다 — 안 맞추면 파일이 없어서
    # 청크가 0건이 되고, 오염을 못 잡는데 테스트는 통과한다.
    monkeypatch.setattr(chain, "PROJECT_ROOT", catalog_db)

    writer.write_daily_note(
        topic="드롭아웃",
        learned=f"[드롭아웃] {WRONG_SENTENCE}",
        related_concepts=["드롭아웃"],
    )
    return catalog_db


def _leaked_chunks():
    """색인되는 청크 중 학습자의 문장을 담은 것.

    index.build_revision()이 리비전을 만들 때 하는 것과 같은 두 줄이다
    (documents 행 → load_split_docs). dense와 BM25가 같은 이 청크 목록에서 나오므로,
    여기서 0건이면 두 색인 모두에서 0건이다.
    """
    rows = catalog.list_documents(catalog.DEFAULT_USER_ID)
    return [c for c in chain.load_split_docs(rows) if WRONG_SENTENCE in c.page_content]


def test_학습자의_설명은_색인되는_청크에_0건이다(session_record):
    assert _leaked_chunks() == []


def test_학습_기록은_검색_대상_문서로_등록되지_않는다(session_record):
    """load_split_docs는 documents 테이블에서 색인 대상을 받는다 — 여기 들어가면 끝이다."""
    registered = [r["doc_type"] for r in catalog.list_documents(catalog.DEFAULT_USER_ID)]
    assert "dailynote" not in registered


def test_학습_기록은_전문검색에도_안_걸린다(session_record):
    """FTS(documents_fts)도 같은 원장을 쓴다 — 벡터 검색만 막고 여긴 새면 의미가 없다."""
    assert catalog.fts_search(catalog.DEFAULT_USER_ID, "드롭아웃") == []


# --- 이미 색인을 갖고 돌던 설치를 업그레이드하는 경우 -------------------------------
# 위의 세 테스트는 "새로 색인을 만들면 학습 기록이 안 들어간다"를 본다. 그런데 이미
# 활성 리비전을 갖고 돌던 설치는 그 리비전 **안에** 학습자의 문장이 청크로 들어 있고,
# documents에서 행을 빼는 것만으로는 거기서 사라지지 않는다. ensure_revision()은
# "활성 리비전이 없거나 재색인 대기 자료가 있을 때"만 새로 만드는데, 삭제된 행은
# 둘 중 어느 쪽에도 나타나지 않기 때문이다. 그래서 005가 리비전을 직접 내린다.

UPGRADE_NOTE_REL = "data/writer/dailynote/2026-12-09-트랜잭션.md"
# 자료에는 없고 학습자의 노트에만 있는 틀린 문장. 어휘를 자료와 겹치게 둬서
# dense 검색이 실제로 이 청크를 1순위로 끌어올리게 만든다 — 안 그러면 "못 찾았다"가
# 색인에서 빠졌다는 뜻인지 벡터가 무반응이라는 뜻인지 구분이 안 된다.
UPGRADE_WRONG = "격리수준은 임베딩 비용을 보고 정하는 값이야"


def _seed_pre_005_note(base) -> None:
    """005 이전 상태를 만든다: 데일리노트가 documents에 등록돼 있다.

    지금은 catalog.upsert_document()가 학습 기록을 거부하므로(그게 이 PR의 경계),
    당시 상태는 SQL로 직접 넣는 수밖에 없다."""
    path = base / UPGRADE_NOTE_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# 트랜잭션 복습\n\n{UPGRADE_WRONG}\n", encoding="utf-8")
    with catalog._connect() as conn:
        conn.execute(
            """INSERT INTO documents
                   (user_id, source_path, title, source_type, doc_type,
                    content_hash, char_count, created_at, updated_at)
               VALUES (?, ?, '트랜잭션', 'writer', 'dailynote', 'seed', 0,
                       '2026-12-09T00:00:00+00:00', '2026-12-09T00:00:00+00:00')""",
            (catalog.DEFAULT_USER_ID, UPGRADE_NOTE_REL),
        )


# 005 뒤에 생긴 마이그레이션이 attempts에 더한 열. 버전을 되돌릴 때 같이 되돌려야 한다.
POST_005_COLUMNS = ("ladder_step", "question_source", "excerpt_path", "meta_reply",
                    "question_reject_reason")
POST_005_DOCUMENT_COLUMNS = ("origin_url", "original_name", "raw_path", "raw_sha256")


def _upgrade_to_005() -> None:
    """user_version을 4로 되돌려 다음 접속 때 러너가 005를 적용하게 한다 = 업그레이드 그 순간.

    버전만 되돌리면 러너가 006까지 다시 적용하려다 "이미 있는 열"로 터진다 — 그건 이
    테스트가 보려는 것이 아니라 되돌리기를 덜 한 것이다. 열도 같이 되돌린다.
    """
    with catalog._connect() as conn:
        for column in POST_005_COLUMNS:
            conn.execute(f"ALTER TABLE attempts DROP COLUMN {column}")
        for column in POST_005_DOCUMENT_COLUMNS:
            conn.execute(f"ALTER TABLE documents DROP COLUMN {column}")
        conn.execute("PRAGMA user_version = 4")


def _hits(docs) -> list[str]:
    return [d.page_content for d in docs if UPGRADE_WRONG in d.page_content]


def test_업그레이드한_설치에서도_학습자의_문장이_검색에서_사라진다(library):
    seed(library, catalog.DEFAULT_USER_ID, "a.md", "# 트랜잭션\n\n격리수준은 네 단계다.")
    _seed_pre_005_note(library)

    # 업그레이드 직전: 학습자의 문장이 들어간 리비전이 활성이다
    assert index.build_revision(catalog.DEFAULT_USER_ID, KeywordEmbeddings()) == 1
    assert _hits(index.open_active(catalog.DEFAULT_USER_ID, KeywordEmbeddings()).docs)

    _upgrade_to_005()
    index.clear_cache()  # 기동은 새 프로세스다 — 열어둔 리비전 캐시가 없다
    index.ensure_revision(catalog.DEFAULT_USER_ID, KeywordEmbeddings())

    opened = index.open_active(catalog.DEFAULT_USER_ID, KeywordEmbeddings())
    assert opened.rev == 2
    assert _hits(opened.docs) == []
    # 두 검색기를 따로 찔러본다 — 같은 청크 목록에서 나오지만, "검색된다"가 실제로
    # 사라졌는지는 질의를 던져봐야 안다
    assert _hits(opened.vectorstore.similarity_search(UPGRADE_WRONG, k=5)) == []
    assert _hits(chain.bm25_search(opened.bm25, opened.docs, UPGRADE_WRONG, 5)) == []
