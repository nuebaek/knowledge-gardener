import pytest

from app.core import catalog
from app.rag import graph as graph_module


@pytest.fixture(autouse=True)
def _telemetry_db(tmp_path_factory, monkeypatch):
    """계측이 모든 그래프 턴에서 켜지므로, 어떤 테스트도 실제 data/library.db에 쓰지 않게
    전역으로 DB를 돌린다. catalog_db를 따로 요청한 테스트는 그 뒤에 잡히므로 덮어쓴다.

    체크포인트 파일도 같이 돌린다 — build_agent_graph()가 기본값으로 실제
    data/checkpoints.sqlite를 열기 때문에, 안 돌리면 테스트가 운영 스레드에 섞인다."""
    tmp = tmp_path_factory.mktemp("telemetry")
    monkeypatch.setattr(catalog, "DB_PATH", tmp / "library.db")
    monkeypatch.setattr(graph_module, "CHECKPOINTS_DB", tmp / "checkpoints.sqlite")


@pytest.fixture
def catalog_db(tmp_path, monkeypatch):
    """카탈로그 테스트가 진짜 data/library.db를 안 건드리게 격리.

    BASE_DIR도 같이 옮기는 이유: catalog._rel()이 저장 경로를 BASE_DIR 기준 상대경로로
    바꾸는데, 테스트 파일이 tmp_path 밑에 있으니 BASE_DIR도 거기를 가리켜야 맞는다.
    """
    monkeypatch.setattr(catalog, "DB_PATH", tmp_path / "test_library.db")
    monkeypatch.setattr(catalog, "BASE_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def isolated_writer(catalog_db, monkeypatch):
    """writer.save_docs()가 실제 data/writer/를 안 건드리고 catalog_db와 같은 tmp_path 밑에
    쓰게 만든다 — 두 BASE_DIR이 같은 트리 안에 있어야 catalog._rel()이 성립함."""
    from app.writer import writer

    writer_dir = catalog_db / "data" / "writer"
    monkeypatch.setattr(writer, "BASE_DIR", writer_dir)
    return writer_dir


@pytest.fixture
def isolated_corpus(catalog_db, monkeypatch):
    """app/services/corpus_service.py는 PROJECT_ROOT/ALLOWED_ROOTS를 자기 모듈 안에 따로
    갖고 있어서(catalog.py와는 별개 import) 이것도 같이 tmp_path로 옮겨야 API 테스트가
    실제 data/를 안 건드린다."""
    from app.services import corpus_service

    monkeypatch.setattr(corpus_service, "PROJECT_ROOT", catalog_db)
    # 학습 기록은 documents에 없고 디스크에서 읽으므로 WRITER_DIR도 테스트 트리를 봐야 한다
    monkeypatch.setattr(corpus_service, "WRITER_DIR", catalog_db / "data" / "writer")
    monkeypatch.setattr(
        corpus_service,
        "ALLOWED_ROOTS",
        [(catalog_db / "data" / "processed").resolve(), (catalog_db / "data" / "writer").resolve()],
    )
    return catalog_db
