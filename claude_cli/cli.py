"""Command-line entry point.

Subcommands:
  init    write an example config file
  chat    interactive REPL
  swarm   one-shot planner -> roles -> finalizer pipeline
  serve   run the local OpenAI-compatible HTTP proxy
  fetch   one-off polite URL fetch with PDF support
"""

from __future__ import annotations

import pathlib
import sys

import click

from . import config as config_mod


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--config", "-c", "config_path", type=click.Path(),
              default=None, help="path to a TOML config file")
@click.pass_context
def main(ctx: click.Context, config_path: str | None) -> None:
    """claude-cli: legitimate Claude-backed CLI / proxy."""
    ctx.ensure_object(dict)
    ctx.obj["cfg"] = config_mod.load(config_path)


@main.command("init")
@click.option("--path", type=click.Path(),
              default="./claude-cli.toml", show_default=True)
def cmd_init(path: str) -> None:
    """Write an example config file."""
    p = pathlib.Path(path)
    if p.exists():
        click.echo(f"refusing to overwrite existing file: {p}", err=True)
        sys.exit(1)
    p.write_text(config_mod.example_config())
    click.echo(f"wrote {p}")


@main.command("chat")
@click.option("--system", default=None, help="optional system prompt")
@click.option("--thinking/--no-thinking", default=None,
              help="enable / disable extended thinking (overrides config)")
@click.pass_context
def cmd_chat(ctx: click.Context, system: str | None, thinking: bool | None) -> None:
    """Interactive chat REPL with rolling-summary long-context handling."""
    from .client import AnthropicClient, Message
    from .context import ConversationManager

    cfg = ctx.obj["cfg"]
    cm = ConversationManager(
        trigger_tokens=cfg.context.rolling_summary_trigger_tokens,
        summary_target_tokens=cfg.context.summary_target_tokens,
        retrieval_top_k=cfg.context.retrieval_top_k,
    )

    with AnthropicClient(cfg) as client:
        click.echo("claude-cli chat. blank line to send, /quit to exit, /thinking on|off, /reset.\n")
        thinking_on = (cfg.defaults.thinking_enabled if thinking is None else thinking)
        while True:
            try:
                line = click.prompt("you", prompt_suffix="> ", default="", show_default=False)
            except (EOFError, click.exceptions.Abort):
                click.echo()
                return
            if not line.strip():
                continue
            if line.strip() == "/quit":
                return
            if line.strip() == "/reset":
                cm = ConversationManager(
                    trigger_tokens=cfg.context.rolling_summary_trigger_tokens,
                    summary_target_tokens=cfg.context.summary_target_tokens,
                    retrieval_top_k=cfg.context.retrieval_top_k,
                )
                click.echo("(conversation reset)")
                continue
            if line.startswith("/thinking"):
                arg = line.split(maxsplit=1)[1] if " " in line else ""
                thinking_on = arg.strip().lower() in ("on", "true", "1", "yes")
                click.echo(f"(thinking={'on' if thinking_on else 'off'})")
                continue

            cm.add_turn("user", line)
            if cm.needs_compaction():
                cm.compact(lambda turns, prior: _summarize(client, cfg, turns, prior))

            preamble, turns = cm.render_for_model(latest_query=line)
            full_system = "\n\n".join(p for p in [system, preamble] if p)
            messages = [Message(role=t.role, content=t.content) for t in turns]
            result = client.call(
                messages=messages,
                system=full_system or None,
                thinking=thinking_on,
            )
            click.echo(f"\nassistant> {result.text}\n")
            cm.add_turn("assistant", result.text)


def _summarize(client, cfg, turns, prior):
    from .client import Message
    pieces = "\n".join(f"[{t.role}] {t.content}" for t in turns)
    prior_part = f"\n\n# Existing summary\n{prior}" if prior else ""
    msg = (
        "Summarize the following conversation turns concisely, preserving "
        "decisions, names, numeric facts, and open questions. Aim for "
        f"about {cfg.context.summary_target_tokens} tokens."
        f"{prior_part}\n\n# Turns to summarize\n{pieces}"
    )
    result = client.call(
        messages=[Message(role="user", content=msg)],
        system="You compress conversation history into faithful summaries.",
        max_tokens=cfg.context.summary_target_tokens + 500,
        temperature=0.0,
    )
    return result.text


@main.command("swarm")
@click.argument("goal", nargs=-1, required=True)
@click.pass_context
def cmd_swarm(ctx: click.Context, goal: tuple[str, ...]) -> None:
    """Run a planner -> roles -> finalizer swarm against a goal."""
    from .client import AnthropicClient
    from .swarm import run_swarm

    cfg = ctx.obj["cfg"]
    goal_str = " ".join(goal)
    with AnthropicClient(cfg) as client:
        final, steps = run_swarm(
            cfg=cfg, client=client, goal=goal_str,
            progress=lambda m: click.echo(f"[swarm] {m}", err=True),
        )
    click.echo("\n=== FINAL ANSWER ===\n")
    click.echo(final)
    click.echo("\n=== STEPS ===\n")
    for s in steps:
        click.echo(f"[step {s.step} | {s.role}] {s.instruction}\n---\n{s.output}\n")


@main.command("serve")
@click.option("--host", default=None)
@click.option("--port", type=int, default=None)
@click.pass_context
def cmd_serve(ctx: click.Context, host: str | None, port: int | None) -> None:
    """Run the OpenAI-compatible HTTP proxy."""
    import uvicorn

    from .server import build_app
    cfg = ctx.obj["cfg"]
    app = build_app(cfg)
    uvicorn.run(
        app,
        host=host or cfg.server.host,
        port=port or cfg.server.bind_port,
        log_level="info",
    )


@main.command("fetch")
@click.argument("url")
@click.pass_context
def cmd_fetch(ctx: click.Context, url: str) -> None:
    """Polite single-URL fetch (honors robots.txt; reads PDFs)."""
    from .fetcher import Fetcher
    cfg = ctx.obj["cfg"]
    with Fetcher(cfg) as fetcher:
        result = fetcher.fetch(url)
    click.echo(f"status={result.status} ct={result.content_type} bytes={result.bytes_read}")
    if result.blocked_by_robots:
        click.echo("blocked by robots.txt — stopping per policy", err=True)
        sys.exit(2)
    if result.note:
        click.echo(f"note: {result.note}", err=True)
    if result.text is not None:
        click.echo(result.text)


if __name__ == "__main__":
    main()
