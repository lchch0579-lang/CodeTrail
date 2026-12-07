"""Small maintenance subcommands kept separate from the interactive CLI."""

from __future__ import annotations

import argparse
import asyncio
import importlib.resources
import json
from dataclasses import asdict
from pathlib import Path

from codetrail.config import ConfigError, RunLoggingConfig, load_config
from codetrail.diagnostics import render_diagnostics, run_diagnostics
from codetrail.io_utils import atomic_write_text
from codetrail.runlog import RunRecorder, RunSummary


def _summary_dict(summary: RunSummary) -> dict:
    data = asdict(summary)
    data["path"] = str(summary.path)
    return data


def _recorder_for_cwd() -> RunRecorder:
    try:
        config = load_config()
        settings = config.run_logging
    except ConfigError:
        settings = RunLoggingConfig()
    return RunRecorder(
        str(Path.cwd()),
        directory=settings.directory,
        retain_days=settings.retain_days,
    )


def _doctor(args: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="codetrail doctor")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    parsed = parser.parse_args(args)
    report = run_diagnostics(Path.cwd(), parsed.config)
    print(report.to_json() if parsed.json else render_diagnostics(report))
    return 0 if report.ok else 1


def _init(args: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="codetrail init")
    parser.add_argument("--force", action="store_true")
    parsed = parser.parse_args(args)
    target = Path.cwd() / ".codetrail" / "config.yaml"
    if target.exists() and not parsed.force:
        print(f"Config already exists: {target}")
        print("Use --force to replace it with the example template.")
        return 1
    template = (
        importlib.resources.files("codetrail")
        .joinpath("templates/config.example.yaml")
        .read_text(encoding="utf-8")
    )
    atomic_write_text(target, template)
    print(f"Created {target}")
    print("Set ANTHROPIC_API_KEY (or configure another provider), then run: codetrail doctor")
    return 0


def _runs(args: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="codetrail runs")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    parsed = parser.parse_args(args)
    summaries = _recorder_for_cwd().list_runs(limit=max(1, parsed.limit))
    if parsed.json:
        print(json.dumps([_summary_dict(item) for item in summaries], indent=2))
        return 0
    if not summaries:
        print("No run logs found.")
        return 0
    print("RUN ID                              STATUS      TURNS  TOOLS  ERRORS  DURATION")
    for item in summaries:
        print(
            f"{item.run_id:<35} {item.status:<11} {item.turns:>5} "
            f"{item.tool_calls:>6} {item.tool_errors:>7} "
            f"{item.duration_ms / 1000:>7.2f}s"
        )
    return 0


def _show_run(args: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="codetrail run")
    parser.add_argument("run_id")
    parser.add_argument("--json", action="store_true")
    parsed = parser.parse_args(args)
    recorder = _recorder_for_cwd()
    path = recorder.find(parsed.run_id)
    if path is None:
        print(f"Run not found: {parsed.run_id}")
        return 1
    from codetrail.runlog import summarize_run

    summary = summarize_run(path)
    if summary is None:
        print(f"Run log is invalid: {parsed.run_id}")
        return 1
    data = _summary_dict(summary)
    if parsed.json:
        print(json.dumps(data, indent=2))
    else:
        for key, value in data.items():
            print(f"{key}: {value}")
    return 0


def _eval(args: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="codetrail eval")
    parser.add_argument("--json", action="store_true")
    parsed = parser.parse_args(args)
    from codetrail.evals import render_eval_report, run_builtin_evals

    report = asyncio.run(run_builtin_evals())
    if parsed.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(render_eval_report(report))
    return 0 if report.ok else 1


def dispatch_utility_command(args: list[str]) -> int | None:
    if not args:
        return None
    command, rest = args[0], args[1:]
    if command == "init":
        return _init(rest)
    if command == "doctor":
        return _doctor(rest)
    if command == "runs":
        return _runs(rest)
    if command == "run":
        return _show_run(rest)
    if command == "eval":
        return _eval(rest)
    return None
