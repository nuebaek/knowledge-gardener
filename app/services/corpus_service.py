import re
from datetime import date, datetime, timezone
from pathlib import Path

import yaml
from fastapi import HTTPException

from app.core import catalog
from app.core.paths import PROCESSED_DIR, PROJECT_ROOT, WRITER_DIR
from app.rag.chain import answer_document_question
from app.schemas.corpus import CorpusResponse, DocumentDetail, DocumentSummary, SearchHit, SearchResponse

# path traversal 방지 — 이 두 트리 밖은 절대 못 읽음
ALLOWED_ROOTS = [PROCESSED_DIR.resolve(), WRITER_DIR.resolve()]

_MARKUP = re.compile(r"[*_`#]")
_HEADING = re.compile(r"^#{1,6}\s+(.*)")
_TOC_LABEL = re.compile(r"^(table of contents|목차)\s*:?\s*$", re.IGNORECASE)
_LIST_ITEM = re.compile(r"^(?:[*+-]|\d+(?:\.\d+)*\.?)\s")
_LINK_ONLY = re.compile(r"^\[[^\]]+\]\([^)]*\)\s*$")
_HR = re.compile(r"^(-{3,}|\*{3,}|_{3,})$")


def _parse_frontmatter(text: str) -> dict[str, object] | None:
    if not text.startswith("---"):
        return None
    parts = text.split("---", 2)
    if len(parts) != 3:
        return None
    try:
        data = yaml.safe_load(parts[1])
    except yaml.YAMLError:
        return None
    if not isinstance(data, dict):
        return None
    return {k: (v.isoformat() if isinstance(v, (date, datetime)) else v) for k, v in data.items()}


def _excerpt(text: str, limit: int = 140) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") or stripped.startswith("!["):
            continue
        if _TOC_LABEL.match(stripped) or _LIST_ITEM.match(stripped) or _LINK_ONLY.match(stripped) or _HR.match(stripped):
            continue
        clean = _MARKUP.sub("", stripped).strip()
        if not clean:
            continue
        return clean[:limit] + ("…" if len(clean) > limit else "")
    return ""


def _resolve(doc_id: str) -> Path:
    path = (PROJECT_ROOT / doc_id).resolve()
    if not any(root == path or root in path.parents for root in ALLOWED_ROOTS) or not path.exists():
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    return path


# 학습 기록(데일리노트·위클리노트)은 documents에 없다 — 근거 오염을 저장 위치로 막기
# 때문이다(catalog.LEARNING_RECORD_DOC_TYPES). 파일은 디스크에 그대로 있으므로 목록 ·
# 읽기는 여기서 디스크를 직접 본다. 색인 · 전문검색은 documents만 보므로 그쪽엔 안 샌다.
def _note_dir(doc_type: str) -> Path:
    return WRITER_DIR / doc_type


def _learning_record_type(path: Path) -> str | None:
    kind = path.parent.name
    return kind if kind in catalog.LEARNING_RECORD_DOC_TYPES else None


def _file_created_at(path: Path) -> str:
    """documents.created_at 자리에 쓸 값. 노트는 하루 한 파일이라 mtime으로 충분하다."""
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


def _note_summary(path: Path, doc_type: str) -> DocumentSummary:
    raw = path.read_text(encoding="utf-8")
    return DocumentSummary(
        id=path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        title=catalog._writer_title(path, doc_type),
        excerpt=_excerpt(catalog.strip_frontmatter(raw)),
        char_count=len(raw),
        created_at=_file_created_at(path),
        doc_type=doc_type,
        tags=[],  # 태그는 documents 기반이라 학습 기록엔 안 붙는다
        frontmatter=_parse_frontmatter(raw),
    )


def _note_summaries(doc_type: str | None) -> list[DocumentSummary]:
    kinds = [doc_type] if doc_type else sorted(catalog.LEARNING_RECORD_DOC_TYPES)
    return [
        _note_summary(path, kind)
        for kind in kinds
        if kind in catalog.LEARNING_RECORD_DOC_TYPES
        for path in sorted(_note_dir(kind).glob("*.md"))
    ]


def _origin(row) -> dict:
    return {
        "origin_url": row["origin_url"],
        "original_name": row["original_name"],
        "uploaded": bool(row["raw_path"]),
        "indexed": row["indexed_at"] is not None,
    }


def _to_summary(row) -> DocumentSummary | None:
    path = PROJECT_ROOT / row["source_path"]
    if not path.exists():
        return None
    raw = path.read_text(encoding="utf-8")
    return DocumentSummary(
        id=row["source_path"],
        title=row["title"],
        excerpt=_excerpt(catalog.strip_frontmatter(raw)),
        char_count=row["char_count"],
        created_at=row["created_at"],
        doc_type=row["doc_type"],
        tags=row["tags"].split(",") if row["tags"] else [],
        frontmatter=_parse_frontmatter(raw),
        **_origin(row),
    )


def get_corpus() -> CorpusResponse:
    rows = catalog.list_documents(catalog.DEFAULT_USER_ID, doc_type="processed")
    return CorpusResponse(count=len(rows), topics=[r["title"] for r in rows])


def list_documents(doc_type: str | None = None, tag: str | None = None) -> list[DocumentSummary]:
    summaries = [s for s in (_to_summary(row) for row in catalog.list_documents(
        catalog.DEFAULT_USER_ID, doc_type=doc_type, tag=tag)) if s is not None]
    if tag is None:  # 태그 필터가 걸리면 학습 기록은 애초에 후보가 아니다
        summaries += _note_summaries(doc_type)
    return sorted(summaries, key=lambda s: s.created_at, reverse=True)


def get_document(doc_id: str) -> DocumentDetail:
    path = _resolve(doc_id)  # 경로 탈출 검사는 그대로 — 허용된 두 트리 밖은 못 읽는다
    row = catalog.get_document(catalog.DEFAULT_USER_ID, doc_id)
    if row is None:
        doc_type = _learning_record_type(path)
        if doc_type is None:
            raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
        raw = path.read_text(encoding="utf-8")
        return DocumentDetail(
            id=doc_id,
            title=catalog._writer_title(path, doc_type),
            content=catalog.strip_frontmatter(raw),
            char_count=len(raw),
            created_at=_file_created_at(path),
            doc_type=doc_type,
            tags=[],
            frontmatter=_parse_frontmatter(raw),
        )
    raw = path.read_text(encoding="utf-8")
    return DocumentDetail(
        id=doc_id,
        title=row["title"],
        content=catalog.strip_frontmatter(raw),
        char_count=row["char_count"],
        created_at=row["created_at"],
        doc_type=row["doc_type"],
        tags=catalog.list_tags(doc_id),
        frontmatter=_parse_frontmatter(raw),
        **_origin(row),
    )


def _require_taggable(doc_id: str) -> None:
    """태그는 documents에 달린다 — 학습 기록은 거기 없으므로 붙일 수 없다.
    404("없는 문서")로 답하면 노트가 사라진 것처럼 보이니 이유를 그대로 말한다."""
    if catalog.get_document(catalog.DEFAULT_USER_ID, doc_id) is not None:
        return
    if _learning_record_type(Path(PROJECT_ROOT / doc_id)) is not None:
        raise HTTPException(status_code=400, detail="학습 기록에는 태그를 붙일 수 없습니다.")
    raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")


def add_tag(doc_id: str, name: str) -> list[str]:
    _require_taggable(doc_id)
    return catalog.add_tag(doc_id, name.strip())


def remove_tag(doc_id: str, name: str) -> list[str]:
    _require_taggable(doc_id)
    return catalog.remove_tag(doc_id, name)


def list_tags() -> list[str]:
    return catalog.all_tags()


def search_documents(query: str, limit: int = 20) -> SearchResponse:
    q = query.strip()
    if not q:
        return SearchResponse(query=query, hits=[])
    q_lower = q.lower()

    if len(q) >= 3:
        rows = catalog.fts_search(catalog.DEFAULT_USER_ID, q, limit=limit * 5)
    else:
        rows = catalog.list_documents(catalog.DEFAULT_USER_ID)

    hits: list[SearchHit] = []
    for row in rows:
        if len(hits) >= limit:
            break
        path = PROJECT_ROOT / row["source_path"]
        if not path.exists():
            continue
        text = catalog.strip_frontmatter(path.read_text(encoding="utf-8"))
        title = row["title"]
        current_section = title

        for block in text.split("\n\n"):
            if len(hits) >= limit:
                break
            block = block.strip()
            if not block:
                continue

            heading_match = _HEADING.match(block)
            if heading_match:
                current_section = heading_match.group(1).strip()
                continue

            clean = _MARKUP.sub("", block).strip()
            match_pos = clean.lower().find(q_lower)
            if match_pos == -1:
                continue

            window_start = max(0, match_pos - 60)
            window_end = min(len(clean), match_pos + len(q) + 100)
            snippet = clean[window_start:window_end]

            prefix = "…" if window_start > 0 else ""
            match_start = match_pos - window_start + len(prefix)
            match_end = match_start + len(q)

            hits.append(
                SearchHit(
                    doc_id=row["source_path"],
                    title=title,
                    section=current_section,
                    snippet=f"{prefix}{snippet}{'…' if window_end < len(clean) else ''}",
                    match_start=match_start,
                    match_end=match_end,
                )
            )
            break  # 문서당 첫 매치만 — 안 그러면 문단마다 같은 문서가 중복으로 뜸

    return SearchResponse(query=q, hits=hits)


def ask_about_document(doc_id: str, question: str, history: list[dict]) -> str:
    doc = get_document(doc_id)
    return answer_document_question(question, doc.content, history)
