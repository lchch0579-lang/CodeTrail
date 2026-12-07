"""Offline preflight diagnostics for installation and configuration."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from codetrail.config import AppConfig, ConfigError, build_child_env, load_config

CheckStatus = Literal["pass", "warn", "fail"]

_PROVIDER_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai-compat": "OPENAI_API_KEY",
}


@dataclass(frozen=True)
class DiagnosticCheck:
    name: str
    status: CheckStatus
    message: str
    remediation: str = ""


@dataclass
class DiagnosticReport:
    checks: list[DiagnosticCheck]

    @property
    def ok(self) -> bool:
        return not any(check.status == "fail" for check in self.checks)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": [asdict(check) for check in self.checks],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def _url_check(name: str, url: str) -> DiagnosticCheck:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return DiagnosticCheck(
            name,
            "fail",
            "URL must include an http(s) scheme and host.",
            "Use a value such as https://api.example.com/v1.",
        )
    if parsed.scheme == "http" and parsed.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        return DiagnosticCheck(
            name,
            "warn",
            "The endpoint uses unencrypted HTTP.",
            "Use HTTPS unless this is a trusted local development endpoint.",
        )
    return DiagnosticCheck(name, "pass", f"Endpoint is {parsed.scheme.upper()}.")


def _check_config(config_path: Path | None, checks: list[DiagnosticCheck]) -> AppConfig | None:
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        checks.append(
            DiagnosticCheck(
                "configuration",
                "fail",
                str(exc),
                "Copy config.example.yaml to .codetrail/config.yaml and fix the reported field.",
            )
        )
        return None
    checks.append(
        DiagnosticCheck(
            "configuration",
            "pass",
            f"Loaded {len(config.providers)} provider(s) and "
            f"{len(config.mcp_servers)} MCP server(s).",
        )
    )
    return config


def run_diagnostics(
    work_dir: str | Path = ".",
    config_path: Path | None = None,
) -> DiagnosticReport:
    root = Path(work_dir).resolve()
    checks: list[DiagnosticCheck] = []

    version = sys.version_info
    checks.append(
        DiagnosticCheck(
            "python",
            "pass" if version >= (3, 11) else "fail",
            f"Python {version.major}.{version.minor}.{version.micro}",
            "Install Python 3.11 or newer." if version < (3, 11) else "",
        )
    )

    if not root.is_dir():
        checks.append(
            DiagnosticCheck("project_directory", "fail", f"Not a directory: {root}")
        )
    else:
        checks.append(
            DiagnosticCheck("project_directory", "pass", str(root))
        )

    git = shutil.which("git")
    if git is None:
        checks.append(
            DiagnosticCheck(
                "git", "warn", "Git was not found.", "Install Git to use worktrees and teams."
            )
        )
    elif not root.is_dir():
        checks.append(
            DiagnosticCheck(
                "git",
                "warn",
                "Git repository check skipped because the project directory is invalid.",
            )
        )
    else:
        try:
            probe = subprocess.run(
                [git, "rev-parse", "--is-inside-work-tree"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            in_repo = probe.returncode == 0 and probe.stdout.strip() == "true"
        except (OSError, subprocess.SubprocessError) as exc:
            checks.append(
                DiagnosticCheck(
                    "git",
                    "warn",
                    f"Git repository check failed: {exc}",
                    "Verify that Git can run in the project directory.",
                )
            )
            in_repo = None
        if in_repo is None:
            pass
        else:
            checks.append(
                DiagnosticCheck(
                    "git",
                    "pass" if in_repo else "warn",
                    "Git repository detected." if in_repo else "Directory is not a Git repository.",
                    "Run git init before using worktree/team isolation." if not in_repo else "",
                )
            )

    config = _check_config(config_path, checks)
    if config is None:
        return DiagnosticReport(checks)

    for provider in config.providers:
        prefix = f"provider:{provider.name}"
        checks.append(_url_check(f"{prefix}:url", provider.base_url))
        key = provider.resolve_api_key()
        env_var = _PROVIDER_KEY_ENV.get(provider.protocol)
        remediation = "Set the provider api_key"
        if env_var:
            remediation += f" or the {env_var} environment variable"
        remediation += "."
        checks.append(
            DiagnosticCheck(
                f"{prefix}:api_key",
                "pass" if key else "fail",
                "Credential is configured." if key else "Credential is missing.",
                remediation if not key else "",
            )
        )

    for server in config.mcp_servers:
        name = f"mcp:{server.name}"
        if server.is_stdio:
            if not server.command:
                checks.append(
                    DiagnosticCheck(name, "fail", "Stdio command is missing.")
                )
                continue
            child_env = build_child_env(server.env)
            found = shutil.which(server.command, path=child_env.get("PATH"))
            if found is None and Path(server.command).is_file():
                found = server.command
            checks.append(
                DiagnosticCheck(
                    name,
                    "pass" if found else "fail",
                    f"Executable found: {found}" if found else f"Executable not found: {server.command}",
                    f"Install '{server.command}' or use an absolute command path."
                    if not found
                    else "",
                )
            )
        else:
            checks.append(_url_check(name, server.url or ""))

    log_dir = Path(config.run_logging.directory).expanduser()
    if not log_dir.is_absolute():
        log_dir = root / log_dir
    parent = log_dir
    while not parent.exists() and parent.parent != parent:
        parent = parent.parent
    writable = parent.exists() and os.access(parent, os.W_OK)
    checks.append(
        DiagnosticCheck(
            "run_logging",
            "pass" if (not config.run_logging.enabled or writable) else "fail",
            "Disabled by configuration."
            if not config.run_logging.enabled
            else f"Run log directory is writable: {log_dir}",
            "Choose a writable run_logging.directory." if not writable else "",
        )
    )

    if config.sandbox.enabled:
        from codetrail.sandbox import create_sandbox

        sandbox = create_sandbox()
        available = sandbox is not None and sandbox.available()
        checks.append(
            DiagnosticCheck(
                "os_sandbox",
                "pass" if available else "fail",
                "OS sandbox is available." if available else "OS sandbox is enabled but unavailable.",
                "Install bubblewrap on Linux or run on macOS with sandbox-exec; otherwise disable sandbox.enabled.",
            )
        )

    return DiagnosticReport(checks)


def render_diagnostics(report: DiagnosticReport) -> str:
    symbols = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
    lines = ["CodeTrail doctor", ""]
    for check in report.checks:
        lines.append(f"[{symbols[check.status]}] {check.name}: {check.message}")
        if check.remediation:
            lines.append(f"       Fix: {check.remediation}")
    lines.append("")
    lines.append("Result: READY" if report.ok else "Result: NOT READY")
    return "\n".join(lines)
