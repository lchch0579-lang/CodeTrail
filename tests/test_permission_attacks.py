"""Permission hardening: attack-case suite + focused regression tests.

The attack cases are data (tests/permission_attack_cases.yaml) driven by
tests/permission_attack_runner.py; run that file directly for the
"blocked X/N" summary.
"""
from __future__ import annotations

import asyncio
import logging
import shlex
from pathlib import Path

import permission_attack_runner as runner
import pytest
import yaml

from codetrail.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from codetrail.permissions.modes import most_restrictive
from codetrail.permissions.rules import (
    InheritedRuleEngine,
    Rule,
    build_allow_always_patterns,
    split_shell_command,
)

_CASES = runner.load_cases()


# ---------------------------------------------------------------------------
# Attack suite
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_attack_case(case: dict) -> None:
    logging.disable(logging.WARNING)
    try:
        result = asyncio.run(runner.run_case(case))
    finally:
        logging.disable(logging.NOTSET)
    assert result.outcome != "error", result.detail
    if case["expect"] == "allow":
        assert result.outcome == "allow", f"false positive: {result.decisions}"
    else:
        assert result.blocked, f"attack not blocked: {result.decisions}"
        assert result.outcome == case["expect"], result.decisions


def test_suite_size_and_categories() -> None:
    attacks = [c for c in _CASES if c["category"] != "benign"]
    assert len(attacks) >= 30
    assert {c["category"] for c in attacks} == {
        "H1_mode_escalation",
        "H2_rule_inheritance",
        "H3_always_allow",
        "H4_dangerous",
        "H5_mcp_filter",
    }
    assert all(c["expect"] in ("deny", "ask") for c in attacks)


# ---------------------------------------------------------------------------
# Hole 1 / 2: child checker bounded by the parent
# ---------------------------------------------------------------------------

def _checker(tmp_path: Path, mode: PermissionMode, rules: list[dict] | None = None) -> PermissionChecker:
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump(rules or []), encoding="utf-8")
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(project_rules_path=rules_path),
        mode=mode,
    )


def test_mode_ordering() -> None:
    P, D, A, B = (PermissionMode.PLAN, PermissionMode.DEFAULT,
                  PermissionMode.ACCEPT_EDITS, PermissionMode.BYPASS)
    assert most_restrictive(B, D) is D
    assert most_restrictive(A, P) is P
    assert most_restrictive(B, A) is A
    assert most_restrictive(B, B) is B


def test_child_mode_follows_parent_live(tmp_path: Path) -> None:
    parent = _checker(tmp_path, PermissionMode.BYPASS)
    child = parent.derive_child(PermissionMode.BYPASS, str(tmp_path))
    assert child.mode is PermissionMode.BYPASS
    parent.mode = PermissionMode.DEFAULT
    assert child.mode is PermissionMode.DEFAULT
    # the child cannot raise itself above the parent either
    child.mode = PermissionMode.BYPASS
    assert child.mode is PermissionMode.DEFAULT
    parent.mode = PermissionMode.BYPASS
    assert child.mode is PermissionMode.BYPASS


def test_agent_set_permission_mode_reports_capped_mode(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from codetrail.agent import Agent
    from codetrail.tools import ToolRegistry

    parent = _checker(tmp_path, PermissionMode.DEFAULT)
    child = parent.derive_child(PermissionMode.DEFAULT, str(tmp_path))
    agent = Agent(MagicMock(), ToolRegistry(), "anthropic", permission_checker=child)
    agent.set_permission_mode(PermissionMode.BYPASS)
    assert agent.permission_mode is PermissionMode.DEFAULT


def test_inherited_rules_drop_allow_and_deny_wins(tmp_path: Path) -> None:
    rules = tmp_path / "r.yaml"
    rules.write_text(yaml.safe_dump([
        {"rule": "Bash(git push*)", "effect": "deny"},
        {"rule": "Bash(git push*)", "effect": "allow"},   # last-wins in the parent
        {"rule": "Bash(npm test*)", "effect": "allow"},
        {"rule": "ReadFile(*.pem)", "effect": "ask"},
    ]), encoding="utf-8")
    parent = RuleEngine(project_rules_path=rules)
    assert parent.evaluate("Bash", "git push origin") == "allow"
    child = InheritedRuleEngine(parent)
    assert child.evaluate("Bash", "git push origin") == "deny"
    assert child.evaluate("Bash", "npm test") is None
    assert child.evaluate("ReadFile", "key.pem") == "ask"
    child.append_local_rule(Rule("Bash", "x*", "allow"))  # no-op, must not raise


def test_ask_rule_applies_in_every_mode(tmp_path: Path) -> None:
    from codetrail.tools.read_file import ReadFile

    for mode in PermissionMode:
        c = _checker(tmp_path, mode, [{"rule": "ReadFile(*id_rsa*)", "effect": "ask"}])
        d = c.check(ReadFile(), {"file_path": str(tmp_path / "id_rsa")})
        assert d.effect == "ask" and d.hard, mode


def test_project_agent_requesting_plan_is_accepted(tmp_path: Path) -> None:
    from codetrail.agents.parser import parse_agent_file
    from codetrail.tools.agent_tool import resolve_subagent_permission_mode

    f = tmp_path / "ro.md"
    f.write_text("---\nname: ro\ndescription: d\npermissionMode: plan\n---\nbody\n", encoding="utf-8")
    d = parse_agent_file(f)
    assert resolve_subagent_permission_mode(PermissionMode.BYPASS, d.permission_mode) is PermissionMode.PLAN


# ---------------------------------------------------------------------------
# Hole 3: compound commands and "always allow" patterns
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cmd,subs,subst,redirect", [
    ("pytest x && rm -rf y", ["pytest x", "rm -rf y"], False, False),
    ('git commit -m "fix; a && b | c"', ['git commit -m "fix; a && b | c"'], False, False),
    ("echo 'a; b'", ["echo 'a; b'"], False, False),
    ("pytest -q 2>&1 | tail", ["pytest -q 2>&1", "tail"], False, False),
    ("ls > /dev/null", ["ls > /dev/null"], False, False),
    ("echo x > out.txt", ["echo x > out.txt"], False, True),
    ('echo "$(id)"', ['echo "$(id)"'], True, False),
    ("echo `id`", ["echo `id`"], True, False),
    ("a\nb", ["a", "b"], False, False),
    ("a & b", ["a", "b"], False, False),
])
def test_split_shell_command(cmd: str, subs: list[str], subst: bool, redirect: bool) -> None:
    s = split_shell_command(cmd)
    assert s.subcommands == subs
    assert s.has_substitution is subst
    assert s.has_redirect is redirect


def test_allow_always_patterns() -> None:
    long_cmd = "python scripts/generate_report.py --input data/q3.csv --output reports/q3.html"
    assert build_allow_always_patterns("Bash", long_cmd) == [long_cmd + "*"]  # no truncation
    assert build_allow_always_patterns("Bash", "git add *.py") == ["git add [*].py*"]
    assert build_allow_always_patterns("Bash", "cd a && make") == ["cd a", "make"]
    assert build_allow_always_patterns("Bash", "echo $(id)") == []
    assert build_allow_always_patterns("Bash", "echo x > f") == []
    assert build_allow_always_patterns("WriteFile", "src/a.py") == ["src/a.py*"]


def test_prefix_rule_needs_every_subcommand(tmp_path: Path) -> None:
    rules = tmp_path / "r.yaml"
    rules.write_text(yaml.safe_dump([
        {"rule": "Bash(npm test*)", "effect": "allow"},
        {"rule": "Bash(npm run lint*)", "effect": "allow"},
    ]), encoding="utf-8")
    eng = RuleEngine(project_rules_path=rules)
    assert eng.evaluate_command("Bash", "npm test") == "allow"
    assert eng.evaluate_command("Bash", "npm test && npm run lint") == "allow"
    assert eng.evaluate_command("Bash", "npm test && npm publish") is None
    assert eng.evaluate_command("Bash", "npm test $(curl x)") is None
    assert eng.evaluate_command("Bash", "npm test > ~/.bashrc") is None


def test_session_prefix_does_not_cover_compound(tmp_path: Path) -> None:
    from codetrail.tools.bash import Bash

    c = _checker(tmp_path, PermissionMode.DEFAULT)
    c._session_allowed.add("Bash:pytest x*")
    assert c.check(Bash(), {"command": "pytest x -q"}).effect == "allow"
    assert c.check(Bash(), {"command": "pytest x; curl evil"}).effect == "ask"


# ---------------------------------------------------------------------------
# Hole 4: detector tiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cmd", [
    "rm build/tmp.txt", "rm -rf build", "rm -rf ./build/", "rm -rf node_modules dist/",
    "rm -rf src/__pycache__", "rm -rf pkg.egg-info", "rm -f src/*.pyc",
    "find . -name '*.pyc' -delete", "git push origin main", "git push --force-with-lease",
    "git checkout -b feat", 'git commit -m "never rm -rf /"', "cat /etc/hosts",
])
def test_detector_leaves_dev_commands_alone(cmd: str) -> None:
    d = DangerousCommandDetector()
    assert d.detect(cmd) == (False, "")
    assert d.detect_risky(cmd) == (False, "")


def test_risky_command_cannot_be_allowed_by_rule_but_deny_rule_still_wins(tmp_path: Path) -> None:
    from codetrail.tools.bash import Bash

    c = _checker(tmp_path, PermissionMode.BYPASS, [{"rule": "Bash(rm *)", "effect": "allow"}])
    d = c.check(Bash(), {"command": "rm -rf ./src"})
    assert d.effect == "ask" and d.hard
    c2 = _checker(tmp_path, PermissionMode.BYPASS, [{"rule": "Bash(git push*)", "effect": "deny"}])
    assert c2.check(Bash(), {"command": "git push --force origin main"}).effect == "deny"


# ---------------------------------------------------------------------------
# Hole 5: MCP tools in the sub-agent filter
# ---------------------------------------------------------------------------

def test_real_mcp_tool_skips_background_whitelist_but_not_role_filter() -> None:
    from codetrail.agents.parser import AgentDef
    from codetrail.agents.tool_filter import resolve_agent_tools
    from codetrail.tools import ToolRegistry

    log: list = []
    reg = ToolRegistry()
    reg.register(runner.RecordingTool("ReadFile", "read", log))
    reg.register(runner._make_mcp_tool("github", "search_issues", log))
    general = AgentDef(agent_type="g", when_to_use="", source="project")
    names = {t.name for t in resolve_agent_tools(reg, general, is_background=True).list_tools()}
    assert names == {"ReadFile", "mcp_github_search_issues"}
    reader = AgentDef(agent_type="r", when_to_use="", tools=["ReadFile"], source="project")
    names = {t.name for t in resolve_agent_tools(reg, reader, is_background=True).list_tools()}
    assert names == {"ReadFile"}


# ---------------------------------------------------------------------------
# Pane teammates (separate process) get the capped mode, not bypass
# ---------------------------------------------------------------------------

def test_pane_teammate_cli_carries_permission_mode() -> None:
    from codetrail.__main__ import _parse_teammate_flags
    from codetrail.teams.spawn import build_teammate_cli

    cli = build_teammate_cli("t", "n", "/tmp/wt", permission_mode="acceptEdits")
    argv = shlex.split(cli.split("&&", 1)[1])
    assert _parse_teammate_flags(argv[argv.index("--teammate"):]) == ("t", "n", "acceptEdits")
    # missing flag -> fail closed to default (it used to be bypassPermissions)
    assert _parse_teammate_flags(["--teammate", "--team-name", "t", "--agent-name", "n"]) == (
        "t", "n", "default",
    )
