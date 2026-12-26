"""앱에서 자료 넣기 — 파일 하나 또는 글 주소 하나를 원본·변환본·출처로 남기고 색인에 올린다.

원본은 data/raw/uploads, 변환본은 data/processed/uploads에 같은 이름으로 둔다(preprocess.py의
raw→processed 구조와 같다). 이름 끝의 해시 덕분에 같은 파일명의 pdf와 docx가 부딪히지 않는다.
변환이 안 되면 아무것도 남기지 않는다.
"""
import hashlib
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import HTTPException
import trafilatura
from markitdown import MarkItDown

from app.core import catalog, jobs, paths, safe_fetch
from app.schemas.corpus import IngestResponse

MAX_FILE_BYTES = 20 * 1024 * 1024
MIN_CHARS = 100          # 이보다 적게 읽히면 변환이 실패한 것(스캔본 PDF 등)으로 본다
ALLOWED_EXTS = (".pdf", ".md", ".markdown", ".txt", ".docx")
UPLOAD_SUBDIR = "uploads"

_SLUG_JUNK = re.compile(r"[^\w-]+")
_HEADING = re.compile(r"^#{1,3}\s+(.+?)\s*$", re.MULTILINE)


def _fail(msg: str, status: int = 422) -> HTTPException:
    return HTTPException(status_code=status, detail=msg)


def _slug(stem: str) -> str:
    return _SLUG_JUNK.sub("-", stem).strip("-_")[:60] or "doc"


def _normalize_url(url: str) -> str:
    """같은 글의 다른 주소(추적 파라미터 · fragment · 끝 슬래시)를 한 주소로 본다."""
    parts = urlsplit(url.strip())
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")])
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/") or "/", query, ""))


def _decode_text(data: bytes) -> str:
    if b"\x00" in data:
        raise _fail("글자로 된 파일이 아니에요.")
    for enc in ("utf-8-sig", "cp949"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise _fail("글자를 읽지 못했어요(UTF-8이나 CP949 파일만 돼요).")


def _check_magic(ext: str, data: bytes) -> None:
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise _fail("PDF 파일이 아니에요.")
    if ext == ".docx" and not data.startswith(b"PK"):
        raise _fail("docx 파일이 아니에요.")


def _convert(raw: Path, ext: str, data: bytes) -> tuple[str, str | None]:
    """(마크다운, 문서가 스스로 밝힌 제목). 글자 파일은 손대지 않고 그대로 쓴다."""
    if ext in (".md", ".markdown", ".txt"):
        return _decode_text(data), None
    if ext == ".html":
        return _extract_article(data)
    try:
        result = MarkItDown().convert(str(raw))
    except Exception:
        raise _fail("파일을 읽지 못했어요.") from None
    return result.text_content or "", getattr(result, "title", None)


def _extract_article(html: bytes) -> tuple[str, str | None]:
    """블로그 글의 본문만 뽑는다. markitdown은 메뉴 · 번역 목록 · 푸터 · 댓글까지 한 덩어리로
    마크다운을 만들어, 그게 청크가 되어 검색 재료와 발췌 후보로 섞인다(블로그 3편 실측: 본문 외
    글자가 25~43%). 본문 추출 전용인 trafilatura를 쓴다."""
    text = trafilatura.extract(
        html, output_format="markdown", include_formatting=True, include_tables=True,
        include_comments=False, include_links=False, include_images=False, favor_recall=True,
    ) or ""
    meta = trafilatura.extract_metadata(html)
    return text, (meta.title if meta else None)


def _title(text: str, doc_title: str | None, fallback: str) -> str:
    if doc_title and doc_title.strip():
        return doc_title.strip()[:120]
    m = _HEADING.search(text)
    return (m.group(1).strip() if m else fallback)[:120]


def _existing(row) -> IngestResponse:
    return IngestResponse(doc_id=row["source_path"], title=row["title"], duplicate=True)


def _register(*, data: bytes, ext: str, name: str, origin_url: str | None) -> IngestResponse:
    user_id = catalog.DEFAULT_USER_ID
    raw_sha = hashlib.sha256(data).hexdigest()
    if (row := catalog.find_by(user_id, "raw_sha256", raw_sha)) is not None:
        return _existing(row)

    stem = f"{_slug(Path(name).stem)}-{raw_sha[:8]}"
    raw = paths.RAW_DIR / UPLOAD_SUBDIR / f"{stem}{ext}"
    out = paths.PROCESSED_DIR / UPLOAD_SUBDIR / f"{stem}.md"
    raw.parent.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(data)
    try:
        text, doc_title = _convert(raw, ext, data)
        if len(re.sub(r"\s+", "", text)) < MIN_CHARS:
            hint = "스캔본이라 글자가 안 읽혀요(OCR은 아직 안 해요)." if ext == ".pdf" else "읽힌 글이 거의 없어요."
            raise _fail(hint)
        if (row := catalog.find_by(user_id, "content_hash", hashlib.sha256(text.encode("utf-8")).hexdigest())):
            raw.unlink(missing_ok=True)
            return _existing(row)
        out.write_text(text, encoding="utf-8")
        title = _title(text, doc_title, Path(name).stem)
        catalog.upsert_document(user_id, out, source_type="upload", doc_type="processed", title=title)
        source_path = catalog._rel(out)
        catalog.set_origin(user_id, source_path, origin_url=origin_url, original_name=name,
                           raw_path=catalog._rel(raw), raw_sha256=raw_sha)
    except BaseException:
        raw.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        raise
    jobs.request_reindex(user_id)
    return IngestResponse(doc_id=source_path, title=title, duplicate=False)


def add_file(filename: str, data: bytes) -> IngestResponse:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise _fail("pdf, md, docx, txt 파일만 넣을 수 있어요.")
    if len(data) > MAX_FILE_BYTES:
        raise _fail("파일이 너무 커요(20MB 초과).")
    _check_magic(ext, data)
    return _register(data=data, ext=ext, name=Path(filename).name, origin_url=None)


def add_url(url: str) -> IngestResponse:
    url = url.strip()
    try:
        safe_fetch._check_url(url)
    except safe_fetch.FetchError as e:
        raise _fail(str(e)) from None
    normalized = _normalize_url(url)
    if (row := catalog.find_by(catalog.DEFAULT_USER_ID, "origin_url", normalized)) is not None:
        return _existing(row)
    try:
        body, ctype, final_url = safe_fetch.fetch(url)
    except safe_fetch.FetchError as e:
        raise _fail(str(e)) from None
    ext = ".pdf" if ctype == "application/pdf" else ".html"
    host = urlsplit(final_url).hostname or "web"
    segments = [seg for seg in urlsplit(final_url).path.split("/") if seg]
    # 확장자를 하나 붙여 둔다 — 이름의 점(blog.example.com)을 확장자로 잘라 먹지 않게
    return _register(data=body, ext=ext, name=f"{host}-{segments[-1] if segments else 'index'}{ext}",
                     origin_url=normalized)


def delete(doc_id: str) -> None:
    """앱에서 넣은 자료만 지운다 — 원본 · 변환본 · 행. 손으로 둔 자료는 건드리지 않는다."""
    user_id = catalog.DEFAULT_USER_ID
    row = catalog.get_document(user_id, doc_id)
    if row is None:
        raise _fail("문서를 찾을 수 없습니다.", 404)
    if not row["raw_path"]:
        raise _fail("앱에서 넣은 자료만 지울 수 있어요.", 400)
    for rel in (row["raw_path"], doc_id):
        (catalog.BASE_DIR / rel).unlink(missing_ok=True)
    catalog.delete_document(user_id, doc_id)
    jobs.request_reindex(user_id)
