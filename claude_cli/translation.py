"""Bidirectional translation between OpenAI and Anthropic chat formats.

Kept pure (no I/O, no SDK calls) so it can be unit-tested without keys.
"""

from __future__ import annotations

import time
import typing as t


def openai_to_anthropic(payload: dict) -> dict:
    """Translate an OpenAI Chat Completions request body into Anthropic format.

    Returns a dict with keys: model, system, messages, max_tokens, temperature,
    optional thinking, optional tools.
    """
    msgs = payload.get("messages", [])
    system_parts: list[str] = []
    a_messages: list[dict] = []
    for m in msgs:
        role = m.get("role")
        content = m.get("content", "")
        if role == "system":
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
            system_parts.append(str(content))
        elif role in ("user", "assistant"):
            a_messages.append({"role": role, "content": content})
        elif role == "tool":
            # Map OpenAI tool result to an Anthropic user message containing a
            # tool_result block.
            a_messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id", ""),
                    "content": str(content),
                }],
            })

    out: dict = {
        "model": payload.get("model", ""),
        "messages": a_messages,
        "max_tokens": payload.get("max_tokens", 4096),
    }
    if system_parts:
        out["system"] = "\n\n".join(system_parts)
    if "temperature" in payload:
        out["temperature"] = payload["temperature"]
    if "tools" in payload:
        out["tools"] = [_openai_tool_to_anthropic(t_) for t_ in payload["tools"]]
    # OpenAI's "reasoning_effort" maps loosely onto Anthropic's thinking budget.
    eff = payload.get("reasoning_effort")
    if eff in ("low", "medium", "high"):
        budget = {"low": 2048, "medium": 8192, "high": 32_000}[eff]
        out["thinking"] = {"type": "enabled", "budget_tokens": budget}
    return out


def _openai_tool_to_anthropic(tool: dict) -> dict:
    if tool.get("type") != "function":
        return tool
    f = tool.get("function", {})
    return {
        "name": f.get("name", ""),
        "description": f.get("description", ""),
        "input_schema": f.get("parameters", {"type": "object", "properties": {}}),
    }


def anthropic_to_openai(response: dict, *, model: str) -> dict:
    """Translate an Anthropic message response into an OpenAI Chat Completions
    response dict.
    """
    text_parts: list[str] = []
    tool_calls: list[dict] = []
    for block in response.get("content", []):
        if block.get("type") == "text":
            text_parts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            tool_calls.append({
                "id": block.get("id", ""),
                "type": "function",
                "function": {
                    "name": block.get("name", ""),
                    "arguments": _json_dumps(block.get("input", {})),
                },
            })

    message: dict = {"role": "assistant", "content": "".join(text_parts) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls

    finish_reason_map = {
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
        "tool_use": "tool_calls",
    }
    finish = finish_reason_map.get(response.get("stop_reason", ""), "stop")
    usage = response.get("usage", {})

    return {
        "id": response.get("id", "chatcmpl-unknown"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
    }


def _json_dumps(obj: t.Any) -> str:
    import json
    return json.dumps(obj, separators=(",", ":"))
