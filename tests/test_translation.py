from __future__ import annotations

import json

from claude_cli.translation import anthropic_to_openai, openai_to_anthropic


def test_openai_to_anthropic_basic():
    payload = {
        "model": "claude-opus-4-20250514",
        "messages": [
            {"role": "system", "content": "you are concise"},
            {"role": "user", "content": "hi"},
        ],
        "max_tokens": 256,
        "temperature": 0.5,
    }
    out = openai_to_anthropic(payload)
    assert out["model"] == "claude-opus-4-20250514"
    assert out["system"] == "you are concise"
    assert out["messages"] == [{"role": "user", "content": "hi"}]
    assert out["max_tokens"] == 256
    assert out["temperature"] == 0.5
    assert "thinking" not in out


def test_openai_reasoning_effort_maps_to_thinking():
    payload = {
        "model": "claude-opus-4-20250514",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",
    }
    out = openai_to_anthropic(payload)
    assert out["thinking"]["type"] == "enabled"
    assert out["thinking"]["budget_tokens"] >= 16_000


def test_openai_tool_translation():
    payload = {
        "model": "x",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "search",
                "description": "search the web",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }],
    }
    out = openai_to_anthropic(payload)
    assert out["tools"] == [{
        "name": "search",
        "description": "search the web",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }]


def test_anthropic_to_openai_text_response():
    a = {
        "id": "msg_abc",
        "content": [{"type": "text", "text": "hello there"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    o = anthropic_to_openai(a, model="claude-opus-4-20250514")
    assert o["object"] == "chat.completion"
    assert o["choices"][0]["message"]["content"] == "hello there"
    assert o["choices"][0]["finish_reason"] == "stop"
    assert o["usage"]["prompt_tokens"] == 10
    assert o["usage"]["completion_tokens"] == 5
    assert o["usage"]["total_tokens"] == 15


def test_anthropic_to_openai_tool_use():
    a = {
        "id": "msg_xyz",
        "content": [
            {"type": "text", "text": "let me look that up"},
            {"type": "tool_use", "id": "toolu_1", "name": "search",
             "input": {"q": "tides"}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 2},
    }
    o = anthropic_to_openai(a, model="claude-opus-4-20250514")
    msg = o["choices"][0]["message"]
    assert msg["tool_calls"][0]["function"]["name"] == "search"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"q": "tides"}
    assert o["choices"][0]["finish_reason"] == "tool_calls"
