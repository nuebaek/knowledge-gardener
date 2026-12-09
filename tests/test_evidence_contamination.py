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

from app.core import catalog
from app.rag import chain
from app.writer import writer

# 재현 커밋 — 지금 코드는 세 경로 모두로 흘린다. 실패를 커밋에 남기려고 xfail(strict)로
# 묶는다. strict이라 "고쳐졌는데 xfail이 남아 있는" 상태도 실패로 잡힌다. 다음 커밋에서
# 이 두 줄을 떼고 고친다.
pytestmark = pytest.mark.xfail(
    strict=True, reason="재현: 데일리노트가 documents로 등록돼 검색 재료가 된다",
)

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
