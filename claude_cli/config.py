"""TOML-backed configuration with environment overrides.

Search order for the config file:
    1. --config CLI argument (handled by the CLI)
    2. $CLAUDE_CLI_CONFIG
    3. ./claude-cli.toml in the current directory
    4. ~/.config/claude-cli/config.toml
    5. built-in defaults

Environment variables always override file values:
    ANTHROPIC_API_KEY  - required for any live call
    CLAUDE_CLI_MODEL   - overrides [defaults].model
    CLAUDE_CLI_PROXY   - overrides [network].proxy_url
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import typing as t

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


DEFAULT_CONFIG_PATHS: tuple[pathlib.Path, ...] = (
    pathlib.Path("./claude-cli.toml"),
    pathlib.Path("~/.config/claude-cli/config.toml").expanduser(),
)


@dataclasses.dataclass
class DefaultsConfig:
    model: str = "claude-opus-4-20250514"
    max_tokens: int = 4096
    temperature: float = 1.0
    thinking_enabled: bool = False
    thinking_budget_tokens: int = 8192


@dataclasses.dataclass
class NetworkConfig:
    proxy_url: str | None = None        # http://, socks5://, socks5h:// (e.g. Tor)
    request_timeout_s: float = 60.0
    user_agent: str = "claude-cli/0.1 (+https://example.invalid)"


@dataclasses.dataclass
class ContextConfig:
    rolling_summary_trigger_tokens: int = 50_000  # summarize when window > this
    summary_target_tokens: int = 2_000             # ~size of the rolling summary
    retrieval_top_k: int = 5
    storage_dir: str = "~/.claude-cli/context"


@dataclasses.dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    bind_port: int = 8765
    require_local_token: bool = True
    local_token_env: str = "CLAUDE_CLI_LOCAL_TOKEN"


@dataclasses.dataclass
class FetcherConfig:
    respect_robots_txt: bool = True
    max_response_bytes: int = 10 * 1024 * 1024
    crawl_delay_s: float = 1.0


@dataclasses.dataclass
class SwarmRole:
    name: str
    system_prompt: str


@dataclasses.dataclass
class SwarmConfig:
    max_steps: int = 20
    token_budget: int = 200_000
    roles: list[SwarmRole] = dataclasses.field(default_factory=lambda: [
        SwarmRole(name="researcher",
                  system_prompt=("You are a researcher. Gather information, cite sources, "
                                 "and produce concise factual notes for other agents.")),
        SwarmRole(name="coder",
                  system_prompt=("You are a software engineer. Write minimal, correct code. "
                                 "State assumptions explicitly. Do not invent APIs.")),
        SwarmRole(name="reviewer",
                  system_prompt=("You are a reviewer. Critically evaluate the work of other "
                                 "agents. Identify bugs, gaps, and unsupported claims.")),
    ])


@dataclasses.dataclass
class Config:
    api_key: str | None = None
    defaults: DefaultsConfig = dataclasses.field(default_factory=DefaultsConfig)
    network: NetworkConfig = dataclasses.field(default_factory=NetworkConfig)
    context: ContextConfig = dataclasses.field(default_factory=ContextConfig)
    server: ServerConfig = dataclasses.field(default_factory=ServerConfig)
    fetcher: FetcherConfig = dataclasses.field(default_factory=FetcherConfig)
    swarm: SwarmConfig = dataclasses.field(default_factory=SwarmConfig)


def _coerce(dc_type: type, data: dict) -> t.Any:
    """Build a dataclass from a dict, ignoring unknown keys."""
    fields = {f.name: f for f in dataclasses.fields(dc_type)}
    kwargs: dict[str, t.Any] = {}
    for k, v in data.items():
        if k not in fields:
            continue
        kwargs[k] = v
    return dc_type(**kwargs)


def load(path: str | pathlib.Path | None = None) -> Config:
    """Load configuration. Missing files are tolerated; defaults are used."""
    raw: dict = {}
    used_path: pathlib.Path | None = None
    candidates: list[pathlib.Path] = []
    if path is not None:
        candidates.append(pathlib.Path(path).expanduser())
    elif os.environ.get("CLAUDE_CLI_CONFIG"):
        candidates.append(pathlib.Path(os.environ["CLAUDE_CLI_CONFIG"]).expanduser())
    else:
        candidates.extend(DEFAULT_CONFIG_PATHS)

    for p in candidates:
        if p.exists():
            with p.open("rb") as f:
                raw = tomllib.load(f)
            used_path = p
            break

    cfg = Config(
        defaults=_coerce(DefaultsConfig, raw.get("defaults", {})),
        network=_coerce(NetworkConfig, raw.get("network", {})),
        context=_coerce(ContextConfig, raw.get("context", {})),
        server=_coerce(ServerConfig, raw.get("server", {})),
        fetcher=_coerce(FetcherConfig, raw.get("fetcher", {})),
    )

    swarm_raw = raw.get("swarm", {})
    if swarm_raw:
        roles_raw = swarm_raw.pop("roles", None)
        cfg.swarm = _coerce(SwarmConfig, swarm_raw)
        if roles_raw is not None:
            cfg.swarm.roles = [SwarmRole(**r) for r in roles_raw]

    # Environment overrides — env wins over file.
    cfg.api_key = os.environ.get("ANTHROPIC_API_KEY") or raw.get("api_key")
    if env_model := os.environ.get("CLAUDE_CLI_MODEL"):
        cfg.defaults.model = env_model
    if env_proxy := os.environ.get("CLAUDE_CLI_PROXY"):
        cfg.network.proxy_url = env_proxy

    cfg._loaded_from = used_path  # type: ignore[attr-defined]
    return cfg


def example_config() -> str:
    """Return an example TOML file contents for `--init` style commands."""
    return """\
# claude-cli configuration

# Bring your own Anthropic API key. Never commit this file with the key in it.
# Prefer setting ANTHROPIC_API_KEY in your environment.
# api_key = "sk-ant-..."

[defaults]
model = "claude-opus-4-20250514"
max_tokens = 4096
temperature = 1.0
thinking_enabled = false
thinking_budget_tokens = 8192

[network]
# Optional proxy. Examples:
#   "http://localhost:8888"
#   "socks5h://127.0.0.1:9050"   # Tor SOCKS
proxy_url = ""
request_timeout_s = 60.0
user_agent = "claude-cli/0.1 (+https://example.invalid)"

[context]
rolling_summary_trigger_tokens = 50000
summary_target_tokens = 2000
retrieval_top_k = 5
storage_dir = "~/.claude-cli/context"

[server]
host = "127.0.0.1"
bind_port = 8765
require_local_token = true
local_token_env = "CLAUDE_CLI_LOCAL_TOKEN"

[fetcher]
respect_robots_txt = true
max_response_bytes = 10485760
crawl_delay_s = 1.0

[swarm]
max_steps = 20
token_budget = 200000

[[swarm.roles]]
name = "researcher"
system_prompt = "You are a researcher. Gather information, cite sources, and produce concise factual notes for other agents."

[[swarm.roles]]
name = "coder"
system_prompt = "You are a software engineer. Write minimal, correct code. State assumptions explicitly. Do not invent APIs."

[[swarm.roles]]
name = "reviewer"
system_prompt = "You are a reviewer. Critically evaluate the work of other agents. Identify bugs, gaps, and unsupported claims."
"""
