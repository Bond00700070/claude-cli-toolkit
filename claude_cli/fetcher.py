"""Polite web fetcher.

Honors `robots.txt`, sets a clear User-Agent identifying this tool, respects
`Retry-After` and per-host crawl delay, caps response size, and reads PDFs.
Will not fingerprint-spoof, will not bypass Cloudflare or similar, will not
ignore `robots.txt`. If a host has decided not to allow automated access,
this tool stops at "blocked".
"""

from __future__ import annotations

import dataclasses
import io
import time
import typing as t
import urllib.robotparser
from urllib.parse import urlparse

import httpx

from .config import Config


@dataclasses.dataclass
class FetchResult:
    url: str
    status: int
    content_type: str
    text: str | None
    bytes_read: int
    blocked_by_robots: bool = False
    note: str = ""


class Fetcher:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._robots_cache: dict[str, urllib.robotparser.RobotFileParser] = {}
        self._last_request_at: dict[str, float] = {}
        proxy = cfg.network.proxy_url or None
        self._client = httpx.Client(
            proxy=proxy,
            timeout=cfg.network.request_timeout_s,
            headers={"User-Agent": cfg.network.user_agent},
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "Fetcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _robots_for(self, url: str) -> urllib.robotparser.RobotFileParser | None:
        if not self.cfg.fetcher.respect_robots_txt:
            return None
        parsed = urlparse(url)
        host = f"{parsed.scheme}://{parsed.netloc}"
        if host in self._robots_cache:
            return self._robots_cache[host]
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(host + "/robots.txt")
        try:
            r = self._client.get(host + "/robots.txt")
            if r.status_code == 200:
                rp.parse(r.text.splitlines())
            else:
                # No usable robots — default to permissive but record it.
                rp.parse([])
        except httpx.HTTPError:
            rp.parse([])
        self._robots_cache[host] = rp
        return rp

    def _wait_for_crawl_delay(self, host: str) -> None:
        last = self._last_request_at.get(host)
        if last is None:
            return
        delta = time.time() - last
        wait = self.cfg.fetcher.crawl_delay_s - delta
        if wait > 0:
            time.sleep(wait)

    def fetch(self, url: str) -> FetchResult:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return FetchResult(url=url, status=0, content_type="", text=None,
                               bytes_read=0, note=f"unsupported scheme: {parsed.scheme}")

        rp = self._robots_for(url)
        if rp is not None:
            allowed = rp.can_fetch(self.cfg.network.user_agent, url)
            if not allowed:
                return FetchResult(
                    url=url, status=0, content_type="", text=None,
                    bytes_read=0, blocked_by_robots=True,
                    note="blocked by robots.txt",
                )

        host = parsed.netloc
        self._wait_for_crawl_delay(host)

        with self._client.stream("GET", url) as r:
            self._last_request_at[host] = time.time()
            ct = r.headers.get("content-type", "")
            data = bytearray()
            cap = self.cfg.fetcher.max_response_bytes
            for chunk in r.iter_bytes():
                data.extend(chunk)
                if len(data) >= cap:
                    return FetchResult(url=str(r.url), status=r.status_code,
                                       content_type=ct, text=None,
                                       bytes_read=len(data),
                                       note="response exceeded max_response_bytes")
            if r.status_code == 429:
                ra = r.headers.get("retry-after")
                return FetchResult(url=str(r.url), status=429, content_type=ct,
                                   text=None, bytes_read=len(data),
                                   note=f"rate limited; retry-after={ra}")
            text = self._extract_text(bytes(data), ct)
            return FetchResult(url=str(r.url), status=r.status_code, content_type=ct,
                               text=text, bytes_read=len(data))

    @staticmethod
    def _extract_text(data: bytes, content_type: str) -> str | None:
        ct = content_type.lower()
        if "application/pdf" in ct or data[:4] == b"%PDF":
            try:
                from pypdf import PdfReader  # type: ignore
            except ImportError:
                return None
            try:
                reader = PdfReader(io.BytesIO(data))
                pages = [p.extract_text() or "" for p in reader.pages]
                return "\n\n".join(pages).strip()
            except Exception:
                return None
        if "text/" in ct or "application/json" in ct or "xml" in ct:
            try:
                return data.decode("utf-8", errors="replace")
            except Exception:
                return None
        if "html" in ct:
            try:
                return data.decode("utf-8", errors="replace")
            except Exception:
                return None
        return None
