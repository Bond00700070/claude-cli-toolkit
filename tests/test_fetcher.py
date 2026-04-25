"""Fetcher tests use httpx's MockTransport to avoid hitting the network."""

from __future__ import annotations

import httpx

from claude_cli.config import Config
from claude_cli.fetcher import Fetcher


def _build_fetcher_with_handler(handler) -> Fetcher:
    cfg = Config()
    cfg.fetcher.crawl_delay_s = 0.0
    fetcher = Fetcher(cfg)
    fetcher._client.close()
    fetcher._client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    return fetcher


def test_robots_txt_blocks_disallowed_path():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
        if request.url.path == "/private/data":
            return httpx.Response(200, text="should not be reached")
        return httpx.Response(404)

    f = _build_fetcher_with_handler(handler)
    res = f.fetch("https://example.invalid/private/data")
    assert res.blocked_by_robots is True
    assert res.status == 0
    f.close()


def test_robots_txt_allows_other_paths():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
        if request.url.path == "/public":
            return httpx.Response(200, text="hello world",
                                  headers={"content-type": "text/plain"})
        return httpx.Response(404)

    f = _build_fetcher_with_handler(handler)
    res = f.fetch("https://example.invalid/public")
    assert res.blocked_by_robots is False
    assert res.status == 200
    assert res.text == "hello world"
    f.close()


def test_max_response_bytes_enforced():
    huge = b"a" * 1024
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=huge,
                              headers={"content-type": "text/plain"})

    cfg = Config()
    cfg.fetcher.respect_robots_txt = False
    cfg.fetcher.max_response_bytes = 100
    cfg.fetcher.crawl_delay_s = 0.0
    f = Fetcher(cfg)
    f._client.close()
    f._client = httpx.Client(transport=httpx.MockTransport(handler))
    res = f.fetch("https://example.invalid/big")
    assert "max_response_bytes" in res.note
    f.close()


def test_429_surfaces_retry_after():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(429, content=b"slow down",
                              headers={"content-type": "text/plain", "retry-after": "30"})

    cfg = Config()
    cfg.fetcher.respect_robots_txt = False
    cfg.fetcher.crawl_delay_s = 0.0
    f = Fetcher(cfg)
    f._client.close()
    f._client = httpx.Client(transport=httpx.MockTransport(handler))
    res = f.fetch("https://example.invalid/api")
    assert res.status == 429
    assert "retry-after=30" in res.note
    f.close()


def test_unsupported_scheme_short_circuits():
    f = Fetcher(Config())
    res = f.fetch("ftp://example.invalid/file")
    assert res.status == 0
    assert "unsupported scheme" in res.note
    f.close()
