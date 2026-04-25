from __future__ import annotations

import pathlib

from claude_cli import config as cfg_mod


def test_defaults_load_without_file(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CLI_CONFIG", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_CLI_MODEL", raising=False)
    monkeypatch.delenv("CLAUDE_CLI_PROXY", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = cfg_mod.load()
    assert cfg.defaults.model.startswith("claude")
    assert cfg.api_key is None
    assert cfg.network.proxy_url is None


def test_env_overrides_file(tmp_path: pathlib.Path, monkeypatch):
    p = tmp_path / "c.toml"
    p.write_text(
        '[defaults]\nmodel = "from-file"\n\n'
        '[network]\nproxy_url = "http://from-file"\n'
    )
    monkeypatch.setenv("CLAUDE_CLI_MODEL", "from-env")
    monkeypatch.setenv("CLAUDE_CLI_PROXY", "socks5h://localhost:9050")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    cfg = cfg_mod.load(p)
    assert cfg.defaults.model == "from-env"
    assert cfg.network.proxy_url == "socks5h://localhost:9050"
    assert cfg.api_key == "sk-ant-test"


def test_swarm_roles_parsed(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CLI_CONFIG", raising=False)
    p = tmp_path / "c.toml"
    p.write_text(
        '[swarm]\nmax_steps = 5\n\n'
        '[[swarm.roles]]\nname = "alpha"\nsystem_prompt = "be alpha"\n'
        '[[swarm.roles]]\nname = "beta"\nsystem_prompt = "be beta"\n'
    )
    cfg = cfg_mod.load(p)
    assert cfg.swarm.max_steps == 5
    names = [r.name for r in cfg.swarm.roles]
    assert names == ["alpha", "beta"]


def test_example_config_is_valid_toml():
    import tomllib  # type: ignore
    parsed = tomllib.loads(cfg_mod.example_config())
    assert "defaults" in parsed
    assert "network" in parsed
    assert "swarm" in parsed
