from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
WRITER_DIR = DATA_DIR / "writer"

CHROMA_DIR = PROJECT_ROOT / "chroma_data"
STATIC_DIR = PROJECT_ROOT / "static"
LIBRARY_DB = DATA_DIR / "library.db"
# 대화 체크포인트는 도메인 DB와 다른 파일에 둔다. 턴마다 state 전체 스냅샷이 쌓이는
# 쓰기 패턴이라, 같은 파일에 넣으면 학습 기록 쿼리가 그 증가분을 그대로 뒤집어쓴다.
CHECKPOINTS_DB = DATA_DIR / "checkpoints.sqlite"
