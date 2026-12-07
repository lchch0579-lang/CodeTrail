from __future__ import annotations

from unittest.mock import patch

import pytest

from codetrail.config import ProviderConfig, load_config


def test_provider_api_key_supports_named_environment_interpolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = ProviderConfig(
        name="deepseek",
        protocol="openai-compat",
        base_url="https://api.deepseek.com",
        model="deepseek-v4-flash",
        api_key="${DEEPSEEK_API_KEY}",
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")

    assert provider.resolve_api_key() == "test-secret"
    assert "test-secret" not in repr(provider)


def test_provider_api_key_returns_empty_for_unresolved_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    provider = ProviderConfig(
        name="deepseek",
        protocol="openai-compat",
        base_url="https://api.deepseek.com",
        model="deepseek-v4-flash",
        api_key="${DEEPSEEK_API_KEY}",
    )

    assert provider.resolve_api_key() == ""


def test_layered_config_uses_field_presence_and_allows_false_overrides(
    tmp_path, monkeypatch
) -> None:
    user_home = tmp_path / "home"
    project = tmp_path / "project"
    user_cfg = user_home / ".codetrail" / "config.yaml"
    project_cfg = project / ".codetrail" / "config.yaml"
    user_cfg.parent.mkdir(parents=True)
    project_cfg.parent.mkdir(parents=True)

    user_cfg.write_text(
        """
providers:
  - name: base
    protocol: openai
    base_url: https://example.test/v1
    model: test-model
enable_fork: false
enable_verification_agent: true
enable_coordinator_mode: true
worktree:
  stale_cleanup_interval: 7200
  stale_cutoff_hours: 48
sandbox:
  enabled: true
  auto_allow: true
  network_enabled: true
run_logging:
  enabled: true
  directory: .codetrail/custom-runs
  retain_days: 60
mcp_servers:
  - name: inherited
    command: inherited-server
""".strip(),
        encoding="utf-8",
    )
    # 后续层可以只写想覆盖的字段，不需要重复 providers；显式 false 必须生效。
    project_cfg.write_text(
        """
enable_fork: true
enable_verification_agent: false
enable_coordinator_mode: false
worktree:
  stale_cutoff_hours: 12
sandbox:
  enabled: false
  auto_allow: false
  network_enabled: false
run_logging:
  enabled: false
  retain_days: 14
mcp_servers: []
""".strip(),
        encoding="utf-8",
    )

    monkeypatch.chdir(project)
    with patch("codetrail.config.Path.home", return_value=user_home):
        config = load_config()

    assert [p.name for p in config.providers] == ["base"]
    assert config.enable_fork is True
    assert config.enable_verification_agent is False
    assert config.enable_coordinator_mode is False
    assert config.worktree.stale_cleanup_interval == 7200
    assert config.worktree.stale_cutoff_hours == 12
    assert config.sandbox.enabled is False
    assert config.sandbox.auto_allow is False
    assert config.sandbox.network_enabled is False
    assert config.run_logging.enabled is False
    assert config.run_logging.directory == ".codetrail/custom-runs"
    assert config.run_logging.retain_days == 14
    assert config.mcp_servers == []


def test_unknown_top_level_config_field_is_rejected(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
providers:
  - name: test
    protocol: openai
    base_url: https://example.test/v1
    model: test-model
permisson_mode: default
""".strip(),
        encoding="utf-8",
    )

    from codetrail.config import ConfigError

    with pytest.raises(ConfigError, match="permisson_mode"):
        load_config(path)
