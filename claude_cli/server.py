"""OpenAI-compatible HTTP server backed by Anthropic.

Endpoints:
  POST /v1/chat/completions
  GET  /v1/models

This is a transparent format-translation proxy. It uses YOUR Anthropic API
key (loaded from config / ANTHROPIC_API_KEY) to make upstream calls. There
is no shared key, no quota evasion, no rate-limit bypass. If your key is
out of credits, calls will fail with the upstream error.

Bind address defaults to 127.0.0.1 to keep the proxy local. By default a
local bearer token is required; set CLAUDE_CLI_LOCAL_TOKEN to whatever you
want clients to send in `Authorization: Bearer ...`.
"""

from __future__ import annotations

import os
import typing as t

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel

from .client import AnthropicClient
from .config import Config
from .translation import anthropic_to_openai, openai_to_anthropic


class _ChatRequest(BaseModel):
    model: str
    messages: list[dict]
    max_tokens: int | None = None
    temperature: float | None = None
    tools: list[dict] | None = None
    reasoning_effort: str | None = None  # "low" | "medium" | "high"
    stream: bool | None = False  # streaming is not implemented in this MVP


def _check_local_auth(cfg: Config, authorization: str | None) -> None:
    if not cfg.server.require_local_token:
        return
    expected = os.environ.get(cfg.server.local_token_env)
    if not expected:
        # Token required by config but not configured — fail closed.
        raise HTTPException(
            status_code=503,
            detail=f"local token required; set {cfg.server.local_token_env} to enable the server",
        )
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    if authorization.split(" ", 1)[1].strip() != expected:
        raise HTTPException(status_code=401, detail="invalid bearer token")


def build_app(cfg: Config) -> FastAPI:
    app = FastAPI(title="claude-cli OpenAI-compatible proxy", version="0.1")
    client_holder: dict[str, AnthropicClient] = {}

    def _client() -> AnthropicClient:
        if "c" not in client_holder:
            client_holder["c"] = AnthropicClient(cfg)
        return client_holder["c"]

    @app.get("/v1/models")
    def list_models(authorization: str | None = Header(default=None)):
        _check_local_auth(cfg, authorization)
        return {
            "object": "list",
            "data": [
                {"id": cfg.defaults.model, "object": "model", "owned_by": "anthropic"},
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: _ChatRequest, authorization: str | None = Header(default=None)):
        _check_local_auth(cfg, authorization)
        if req.stream:
            raise HTTPException(status_code=501, detail="streaming is not implemented in this MVP")

        a_kwargs = openai_to_anthropic(req.model_dump(exclude_none=True))
        client = _client()
        # Re-build messages as the SDK expects them.
        from .client import Message
        msgs = [Message(role=m["role"], content=m["content"]) for m in a_kwargs.pop("messages")]

        result = client.call(
            messages=msgs,
            system=a_kwargs.get("system"),
            model=a_kwargs.get("model") or cfg.defaults.model,
            max_tokens=a_kwargs.get("max_tokens"),
            temperature=a_kwargs.get("temperature"),
            tools=a_kwargs.get("tools"),
            thinking=("thinking" in a_kwargs) or None,
            thinking_budget_tokens=(a_kwargs.get("thinking", {}).get("budget_tokens")
                                    if "thinking" in a_kwargs else None),
        )
        return anthropic_to_openai(result.raw, model=req.model)

    @app.on_event("shutdown")
    def _shutdown():
        c = client_holder.get("c")
        if c is not None:
            c.close()

    return app
