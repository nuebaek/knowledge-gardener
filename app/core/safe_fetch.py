"""사용자가 준 주소 하나를 안전하게 한 번 가져온다. 링크를 따라가지 않는다(크롤링 없음).

로컬 앱이어도 "내 PC 안쪽 주소를 긁어오는 URL"이 되면 안 된다. 그래서 주소가 가리키는
IP가 공인 주소인지 보고, 리다이렉트는 자동으로 따라가지 않고 직접 몇 번만 따라가며
매번 같은 검사를 한다. 본문이 상한을 넘으면 그 자리에서 끊는다.

ponytail: 검사한 IP와 실제 접속 IP가 다를 수 있다(DNS 재바인딩). 로컬 전용이라 받아들이고,
공개 배포 때는 검사한 IP로 직접 접속하도록 바꾼다.
"""
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpx

MAX_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 3
TIMEOUT = 10.0
ALLOWED_TYPES = ("text/html", "application/xhtml+xml", "application/pdf")
HEADERS = {"User-Agent": "knowledge-gardener/1.0 (single page fetch)"}

# 테스트가 네트워크 없이 응답을 끼워 넣는 자리
_transport: httpx.BaseTransport | None = None


class FetchError(Exception):
    """사용자에게 그대로 보여줘도 되는 한국어 사유를 담는다."""


def _check_host(host: str | None) -> None:
    if not host:
        raise FetchError("주소가 올바르지 않아요.")
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise FetchError("주소를 찾지 못했어요.") from None
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise FetchError("내부 주소는 가져올 수 없어요.")


def _check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise FetchError("http 또는 https 주소만 넣을 수 있어요.")
    _check_host(parts.hostname)


def fetch(url: str) -> tuple[bytes, str, str]:
    """(본문, content-type, 최종 주소)."""
    with httpx.Client(follow_redirects=False, timeout=TIMEOUT, headers=HEADERS, transport=_transport) as client:
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(url)
            try:
                with client.stream("GET", url) as res:
                    if res.is_redirect:
                        location = res.headers.get("location")
                        if not location:
                            raise FetchError("주소를 가져오지 못했어요.")
                        url = urljoin(url, location)
                        continue
                    if res.status_code != 200:
                        raise FetchError(f"주소를 가져오지 못했어요(응답 {res.status_code}).")
                    ctype = res.headers.get("content-type", "").split(";")[0].strip().lower()
                    if ctype not in ALLOWED_TYPES:
                        raise FetchError("웹 문서나 PDF 주소만 넣을 수 있어요.")
                    body = bytearray()
                    for chunk in res.iter_bytes():
                        body += chunk
                        if len(body) > MAX_BYTES:
                            raise FetchError("글이 너무 커요(5MB 초과).")
                    return bytes(body), ctype, url
            except httpx.HTTPError:
                raise FetchError("주소를 가져오지 못했어요.") from None
    raise FetchError("주소가 너무 여러 번 다른 곳으로 넘어가요.")
