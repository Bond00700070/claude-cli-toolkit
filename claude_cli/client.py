"""Thin Anthropic client wrapper.

Adds:
  - Optional outbound HTTP/SOCKS proxy support (via httpx)
  - Convenience for extended-thinking pass-through
  - Reasonable retry / timeout defaults

This is an orchestration layer, not a billing-bypass. Authentication is the
caller's own ANTHROPIC_API_KEY. There is no key sharing, no quota evasion,
no 'free Opus' anywhere in this file. If you don't have a valid key,
`call()` will surface the upstream 401 from Anthropic unchanged.
"""

from __future__ import annotations

import dataclasses
import typing as t

import httpx

from .config import Config


@dataclasses.dataclass
class Message:
    role: str
    content: t.Any   # str or list of content blocks


@dataclasses.dataclass
class CallResult:
    text: str
    raw: dict


class AnthropicClient:
    """Wraps anthropic.Anthropic with proxy + thinking support."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        if not cfg.api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is required. Set the environment variable or "
                "put `api_key = \"...\"` in your config file."
            )
        # Build an httpx client honoring the user's proxy preference.
        proxy = cfg.network.proxy_url or None
        self._http = httpx.Client(
            proxy=proxy,
            timeout=cfg.network.request_timeout_s,
            headers={"User-Agent": cfg.network.user_agent},
        )
        # Lazy-import the SDK so unit tests don't need it to import this module.
        from anthropic import Anthropic  # type: ignore
        self._sdk = Anthropic(api_key=cfg.api_key, http_client=self._http)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "AnthropicClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def call(
        self,
        *,
        messages: list[Message],
        system: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        tools: list[dict] | None = None,
    ) -> CallResult:
        d = self.cfg.defaults
        kwargs: dict = {
            "model": model or d.model,
            "max_tokens": max_tokens or d.max_tokens,
            "temperature": temperature if temperature is not None else d.temperature,
            "messages": [self._serialize_message(m) for m in messages],
        }
        if system is not None:
            kwargs["system"] = system

        thinking_on = d.thinking_enabled if thinking is None else thinking
        if thinking_on:
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_budget_tokens or d.thinking_budget_tokens,
            }
        if tools is not None:
            kwargs["tools"] = tools

        response = self._sdk.messages.create(**kwargs)
        text_parts: list[str] = []
        for block in response.content:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text_parts.append(block.text)
        return CallResult(
            text="".join(text_parts),
            raw=response.model_dump() if hasattr(response, "model_dump") else dict(response),
        )

    @staticmethod
    def _serialize_message(m: Message) -> dict:
        return {"role": m.role, "content": m.content}
