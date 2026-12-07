from __future__ import annotations

import importlib.resources
import json
from pathlib import Path

from codetrail.diagnostics import render_diagnostics, run_diagnostics


def test_init_creates_valid_config_without_overwrite(tmp_path, monkeypatch) -> None:
    from codetrail.cli_tools import dispatch_utility_command
    from codetrail.config import load_config

    monkeypatch.chdir(tmp_path)
    assert dispatch_utility_command(["init"]) == 0
    target = tmp_path / ".codetrail" / "config.yaml"
    original = target.read_text(encoding="utf-8")
    assert load_config(target).providers[0].protocol == "anthropic"
    assert dispatch_utility_command(["init"]) == 1
    assert target.read_text(encoding="utf-8") == original


def test_packaged_and_root_config_examples_are_valid() -> None:
    from codetrail.config import load_config

    packaged = importlib.resources.files("codetrail").joinpath(
        "templates/config.example.yaml"
    )
    assert load_config(Path(str(packaged))).permission_mode == "default"
    assert load_config(Path("config.example.yaml")).run_logging.enabled is True


def _write_config(tmp_path, api_key: str = "test-key"):
    config_dir = tmp_path / ".codetrail"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text(
        f"""
providers:
  - name: test
    protocol: openai
    base_url: https://api.example.test/v1
    api_key: {api_key!r}
    model: test-model
""".strip(),
        encoding="utf-8",
    )


def test_doctor_reports_ready_without_contacting_provider(tmp_path, monkeypatch) -> None:
    _write_config(tmp_path)
    monkeypatch.chdir(tmp_path)

    report = run_diagnostics(tmp_path)

    assert report.ok is True
    assert any(check.name == "provider:test:api_key" for check in report.checks)
    assert "test-key" not in report.to_json()
    assert "Result: READY" in render_diagnostics(report)


def test_doctor_fails_when_provider_key_is_missing(tmp_path, monkeypatch) -> None:
    _write_config(tmp_path, api_key="")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    report = run_diagnostics(tmp_path)

    assert report.ok is False
    failed = [check for check in report.checks if check.status == "fail"]
    assert any(check.name == "provider:test:api_key" for check in failed)
    key_check = next(check for check in failed if check.name == "provider:test:api_key")
    assert "OPENAI_API_KEY" in key_check.remediation
    parsed = json.loads(report.to_json())
    assert parsed["ok"] is False


def test_doctor_reports_invalid_config_instead_of_crashing(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / ".codetrail"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text("providers: [", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    report = run_diagnostics(tmp_path)

    assert report.ok is False
    assert any(check.name == "configuration" for check in report.checks)


def test_doctor_does_not_run_git_in_invalid_directory(tmp_path, monkeypatch) -> None:
    missing = tmp_path / "missing"
    monkeypatch.chdir(tmp_path)

    report = run_diagnostics(missing)

    assert report.ok is False
    assert any(check.name == "project_directory" for check in report.checks)
    assert any(
        check.name == "git" and "skipped" in check.message
        for check in report.checks
    )
