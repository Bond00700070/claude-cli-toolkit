"""Swarm orchestrator tests use a fake client (no network, no key)."""

from __future__ import annotations

from claude_cli.config import Config
from claude_cli.swarm import _extract_plan, run_swarm
from claude_cli.client import CallResult


class FakeClient:
    def __init__(self, scripted_responses: list[str]):
        self.scripted = list(scripted_responses)
        self.calls: list[dict] = []

    def call(self, **kwargs):
        self.calls.append(kwargs)
        text = self.scripted.pop(0) if self.scripted else "(no more)"
        return CallResult(text=text, raw={"content": [{"type": "text", "text": text}]})


def test_extract_plan_parses_well_formed():
    text = (
        "Some preamble.\n"
        '{"plan": [{"role": "researcher", "instruction": "go"}, '
        '{"role": "coder", "instruction": "code"}]}'
    )
    plan = _extract_plan(text)
    assert len(plan) == 2
    assert plan[0]["role"] == "researcher"


def test_extract_plan_rejects_garbage():
    assert _extract_plan("nope no json here") == []
    assert _extract_plan("{not valid") == []


def test_swarm_runs_full_pipeline():
    cfg = Config()
    cfg.swarm.max_steps = 3
    plan_json = (
        '{"plan": ['
        '{"role": "researcher", "instruction": "find facts"},'
        '{"role": "coder", "instruction": "write a snippet"},'
        '{"role": "reviewer", "instruction": "check the work"}'
        ']}'
    )
    fake = FakeClient([plan_json,
                       "facts: x is 1, y is 2",
                       "def f(): return 3",
                       "looks fine but rename f",
                       "FINAL: combined output"])
    final, steps = run_swarm(cfg=cfg, client=fake, goal="do the thing")
    assert final == "FINAL: combined output"
    assert [s.role for s in steps] == ["researcher", "coder", "reviewer"]
    # 1 planner + 3 role + 1 finalizer = 5 calls
    assert len(fake.calls) == 5
