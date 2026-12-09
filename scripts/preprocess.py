"""data/raw/** 의 모든 파일을 markitdown으로 변환해 data/processed/**/*.md 로 저장.

지원 형식: markitdown이 처리 가능한 모든 형식 (pdf, html, docx, pptx, xlsx, csv, …).
변환에 실패한 파일은 건너뛰고 이유를 출력한다.
디렉터리 구조는 raw → processed 로 그대로 유지한다.

실행:
    uv run python scripts/preprocess.py (kaia-project 루트에서)
"""
import sys
from pathlib import Path

from markitdown import MarkItDown

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # scripts/는 app 패키지 바깥이라 루트를 직접 넣어줘야 import된다
from app.core import catalog

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "processed"


def _title(stem: str) -> str:
    words = stem.replace("_", "-").split("-")
    return " ".join(w if w.isdigit() else w.capitalize() for w in words)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    candidates = [p for p in sorted(RAW_DIR.rglob("*"))
                  if p.is_file() and not p.name.startswith(".")]
    if not candidates:
        print(f"data/raw 에 파일이 없습니다: {RAW_DIR}")
        return

    md = MarkItDown()
    print(f"변환 대상: {len(candidates)}개")
    ok, skip = 0, 0
    for src in candidates:
        rel = src.relative_to(RAW_DIR)          # raw 기준 상대 경로
        out = (OUT_DIR / rel).with_suffix(".md") # processed 에 동일 구조로
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            result = md.convert(str(src))
            out.write_text(result.text_content, encoding="utf-8")
            catalog.upsert_document(
                catalog.DEFAULT_USER_ID, out, source_type="ingest",
                doc_type="processed", title=_title(out.stem),
            )
            print(f"  ✓ {rel} → {out.relative_to(OUT_DIR)}")
            ok += 1
        except Exception as e:
            print(f"  ✗ {rel} 변환 실패: {e}")
            skip += 1

    print(f"\n완료: 성공 {ok}개 / 실패(건너뜀) {skip}개 → {OUT_DIR}")


if __name__ == "__main__":
    main()
