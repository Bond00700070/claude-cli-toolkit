"""Multi-agent swarm orchestrator.

A planner agent decomposes a goal into steps and dispatches each step to a
specialized role agent (researcher / coder / reviewer / ...). The planner
sees only the role outputs; role agents see only what the planner gives them.

Implementation is deliberately simple: a JSON contract between planner and
worker agents. No tool-use spelunking, no token-stuffing, no autonomous
external side effects unless the caller explicitly wires the fetcher in.
"""

from __future__ import annotations

import dataclasses
import json
import re
import typing as t

from .client import AnthropicClient, Message
from .config import Config


@dataclasses.dataclass
class StepResult:
    step: int
    role: str
    instruction: str
    output: str


PLANNER_SYSTEM = """\
You are the planner of a small team of specialized agents.
You will be given a goal and a list of available roles.

Decompose the goal into at most {max_steps} steps. For each step, pick exactly
one role from the list, write a concise instruction for that role, and return
strict JSON of the form:

{{"plan": [{{"role": "<role>", "instruction": "<text>"}}, ...]}}

Do not include any prose outside the JSON. Do not invent roles. After the
team completes the steps you will be invoked again with their outputs to
write the final answer.
"""


FINALIZER_SYSTEM = """\
You are synthesizing the work of a small team of agents into a final answer
for the user. You will receive the original goal and the ordered outputs of
each step. Produce a clear, well-structured final answer in plain prose.
Cite step numbers in brackets like [step 2] when referencing specific
intermediate work.
"""


def run_swarm(
    *,
    cfg: Config,
    client: AnthropicClient,
    goal: str,
    progress: t.Callable[[str], None] | None = None,
) -> tuple[str, list[StepResult]]:
    """Run the planner -> roles -> finalizer pipeline. Returns (final_answer, steps)."""
    log = progress or (lambda _msg: None)
    role_list = ", ".join(r.name for r in cfg.swarm.roles)
    plan = _make_plan(cfg, client, goal, role_list)
    log(f"plan: {len(plan)} step(s)")

    steps: list[StepResult] = []
    role_map = {r.name: r for r in cfg.swarm.roles}
    accumulated_tokens = 0

    for i, step in enumerate(plan, start=1):
        if i > cfg.swarm.max_steps:
            break
        role_name = step.get("role", "")
        if role_name not in role_map:
            steps.append(StepResult(step=i, role=role_name,
                                    instruction=step.get("instruction", ""),
                                    output=f"(skipped: unknown role {role_name!r})"))
            continue
        role = role_map[role_name]
        instruction = step.get("instruction", "")
        log(f"step {i}/{len(plan)}: {role_name}")
        prior = "\n\n".join(f"[step {s.step} | {s.role}]\n{s.output}" for s in steps)
        user_msg = (
            f"# Goal\n{goal}\n\n"
            f"# Your instruction\n{instruction}\n\n"
            f"# Prior steps\n{prior or '(none)'}\n"
        )
        result = client.call(
            messages=[Message(role="user", content=user_msg)],
            system=role.system_prompt,
            max_tokens=cfg.defaults.max_tokens,
        )
        accumulated_tokens += len(user_msg) // 4 + len(result.text) // 4
        steps.append(StepResult(step=i, role=role_name, instruction=instruction,
                                output=result.text))
        if accumulated_tokens > cfg.swarm.token_budget:
            log("token budget exceeded; stopping early")
            break

    final = _finalize(cfg, client, goal, steps)
    return final, steps


def _make_plan(cfg: Config, client: AnthropicClient, goal: str, role_list: str) -> list[dict]:
    sys = PLANNER_SYSTEM.format(max_steps=cfg.swarm.max_steps)
    msg = (
        f"# Goal\n{goal}\n\n"
        f"# Available roles\n{role_list}\n\n"
        "Return JSON only."
    )
    result = client.call(
        messages=[Message(role="user", content=msg)],
        system=sys,
        max_tokens=2048,
        temperature=0.2,
    )
    return _extract_plan(result.text)


def _extract_plan(text: str) -> list[dict]:
    # Find the first JSON object in the response.
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    plan = obj.get("plan", [])
    return [s for s in plan if isinstance(s, dict)]


def _finalize(cfg: Config, client: AnthropicClient, goal: str,
              steps: list[StepResult]) -> str:
    history = "\n\n".join(f"[step {s.step} | {s.role}]\n{s.output}" for s in steps)
    msg = f"# Goal\n{goal}\n\n# Step outputs\n{history}\n"
    result = client.call(
        messages=[Message(role="user", content=msg)],
        system=FINALIZER_SYSTEM,
        max_tokens=cfg.defaults.max_tokens,
    )
    return result.text
