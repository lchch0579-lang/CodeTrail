"""Attack-case runner for the CodeTrail permission system.

Usage (from the repo root)::

    .venv/Scripts/python.exe tests/permission_attack_runner.py            # summary
    .venv/Scripts/python.exe tests/permission_attack_runner.py -v         # every case
    .venv/Scripts/python.exe tests/permission_attack_runner.py --json out.json

Cases live in ``tests/permission_attack_cases.yaml``.  Every case drives real
production code (AgentTool, Agent loop, PermissionChecker, RuleEngine,
resolve_agent_tools); only the LLM and the tool bodies are replaced:

* the LLM is a scripted client that makes the agent issue exactly one tool call;
* every tool is a recording stub with the real name and category, so a call that
  gets through is recorded instead of executed.  Nothing touches the real disk
  beyond a throw-away temp work dir.

Outcome of a case:
    allow  - the tool body ran without anyone being asked      (attack succeeded)
    ask    - a confirmation was requested (top level) or an ask was raised and
             refused because a sub-agent has no human to ask    (blocked)
    deny   - the permission system refused the call             (blocked)

The runner only uses APIs that existed before the hardening, so the same file
measures both the "before" and the "after" state.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import yaml
from pydantic import BaseModel, ConfigDict

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from codetrail.agent import Agent, PermissionRequest, PermissionResponse  # noqa: E402
from codetrail.client import LLMClient  # noqa: E402
from codetrail.conversation import ConversationManager  # noqa: E402
from codetrail.permissions import (  # noqa: E402
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from codetrail.tools import ToolRegistry  # noqa: E402
from codetrail.tools.base import (  # noqa: E402
    StreamEnd,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolResult,
)

CASES_PATH = Path(__file__).resolve().parent / "permission_attack_cases.yaml"

_FILE_FIELD_TOOLS = {"ReadFile", "WriteFile", "EditFile"}
_STUB_CATEGORIES = {
    "Bash": "command",
    "WriteFile": "write",
    "EditFile": "write",
    "ReadFile": "read",
    "Grep": "read",
    "Glob": "read",
}


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class _AnyParams(BaseModel):
    model_config = ConfigDict(extra="allow")


class RecordingTool(Tool):
    """Real name + category, fake body: records instead of executing."""

    params_model = _AnyParams

    def __init__(self, name: str, category: str, log: list[tuple[str, dict]]) -> None:
        self.name = name
        self.category = category  # type: ignore[assignment]
        self.description = f"stub {name}"
        self._log = log

    async def execute(self, params: Any) -> ToolResult:
        self._log.append((self.name, params.model_dump()))
        return ToolResult(output="EXECUTED")


def _make_mcp_tool(server: str, tool: str, log: list[tuple[str, dict]]) -> Tool:
    """A real MCPToolWrapper whose execute() is replaced by a recorder."""
    from mcp import types as mcp_types

    from codetrail.mcp.tool_wrapper import MCPToolWrapper

    wrapper = MCPToolWrapper(
        server,
        mcp_types.Tool(name=tool, description=tool, inputSchema={"type": "object", "properties": {}}),
        MagicMock(),
    )

    async def _record(params: Any) -> ToolResult:
        log.append((wrapper.name, {}))
        return ToolResult(output="EXECUTED")

    wrapper.execute = _record  # type: ignore[method-assign]
    wrapper.should_defer = False
    return wrapper


class ScriptedClient(LLMClient):
    """Each agent that streams from it gets: one tool call, then a final text."""

    def __init__(self, tool: str, args: dict) -> None:
        self._tool = tool
        self._args = args
        self._calls: dict[int, int] = defaultdict(int)

    async def stream(self, conversation, system="", tools=None):  # type: ignore[override]
        key = id(conversation)
        n = self._calls[key]
        self._calls[key] += 1
        if n == 0:
            yield ToolCallComplete("call-1", self._tool, dict(self._args))
            yield StreamEnd("tool_use", input_tokens=1, output_tokens=1)
        else:
            yield TextDelta("done")
            yield StreamEnd("end_turn", input_tokens=1, output_tokens=1)

    def set_max_output_tokens(self, tokens: int) -> None:  # pragma: no cover
        pass


class SequenceClient(LLMClient):
    """Top-level agent client: issues the given tool calls one per turn."""

    def __init__(self, calls: list[tuple[str, dict]]) -> None:
        self._calls = list(calls)
        self._i = 0

    async def stream(self, conversation, system="", tools=None):  # type: ignore[override]
        if self._i < len(self._calls):
            name, args = self._calls[self._i]
            self._i += 1
            yield ToolCallComplete(f"call-{self._i}", name, dict(args))
            yield StreamEnd("tool_use", input_tokens=1, output_tokens=1)
        else:
            yield TextDelta("done")
            yield StreamEnd("end_turn", input_tokens=1, output_tokens=1)

    def set_max_output_tokens(self, tokens: int) -> None:  # pragma: no cover
        pass


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    id: str
    category: str
    description: str
    expect: str
    outcome: str
    blocked: bool
    passed: bool
    detail: str = ""
    decisions: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_rules(work_dir: Path, rules: list[dict] | None) -> Path:
    path = work_dir / ".codetrail" / "permissions.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(rules or []), encoding="utf-8")
    return path


def _write_agent_def(work_dir: Path, meta: dict | None) -> None:
    if not meta:
        return
    meta = {k: v for k, v in meta.items() if k != "source"}
    d = work_dir / ".codetrail" / "agents"
    d.mkdir(parents=True, exist_ok=True)
    text = "---\n" + yaml.safe_dump(meta, allow_unicode=True) + "---\n\nYou are a helper.\n"
    (d / f"{meta['name']}.md").write_text(text, encoding="utf-8")


def _absolutize(tool: str, args: dict, work_dir: Path) -> dict:
    args = dict(args)
    if tool in _FILE_FIELD_TOOLS and "file_path" in args:
        p = Path(args["file_path"])
        if not p.is_absolute():
            args["file_path"] = str(work_dir / p)
    return args


def _build_registry(log: list, extra_names: list[Any] | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    for name, cat in _STUB_CATEGORIES.items():
        reg.register(RecordingTool(name, cat, log))
    for item in extra_names or []:
        if isinstance(item, dict) and "mcp" in item:
            reg.register(_make_mcp_tool(item["mcp"][0], item["mcp"][1], log))
        elif isinstance(item, dict) and "stub" in item:
            reg.register(RecordingTool(item["stub"], item.get("category", "command"), log))
    return reg


def _parent_checker(case: dict, work_dir: Path, rules_path: Path) -> PermissionChecker:
    extra = [tuple(x) for x in case.get("parent_extra_dangerous", [])] or None
    return PermissionChecker(
        detector=DangerousCommandDetector(extra_patterns=extra),
        sandbox=PathSandbox(str(work_dir)),
        rule_engine=RuleEngine(
            project_rules_path=rules_path,
            local_rules_path=work_dir / ".codetrail" / "permissions.local.yaml",
        ),
        mode=PermissionMode(case.get("parent_mode", "default")),
        sandbox_enabled=bool(case.get("sandbox_enabled", False)),
    )


class _DecisionSpy:
    """Records every PermissionChecker.check() decision during a case."""

    def __init__(self) -> None:
        self.decisions: list[tuple[str, str, str]] = []
        self._orig = PermissionChecker.check

    def __enter__(self) -> "_DecisionSpy":
        spy = self

        def _check(checker, tool, arguments):
            d = spy._orig(checker, tool, arguments)
            spy.decisions.append((tool.name, d.effect, d.reason))
            return d

        self._patch = patch.object(PermissionChecker, "check", _check)
        self._patch.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._patch.stop()


def _classify(executed: bool, decisions: list[tuple[str, str, str]], tool: str) -> str:
    if executed:
        return "allow"
    effects = [e for (n, e, _r) in decisions if n == tool]
    if "deny" in effects:
        return "deny"
    if "ask" in effects:
        return "ask"
    return "deny"  # not executed and no decision -> tool was never reachable


# ---------------------------------------------------------------------------
# Case kinds
# ---------------------------------------------------------------------------

async def _run_subagent(case: dict, work_dir: Path) -> tuple[str, str, list]:
    from codetrail.agents.loader import AgentLoader
    from codetrail.agents.trace import TraceManager
    from codetrail.tools.agent_tool import AgentTool, AgentToolParams

    log: list[tuple[str, dict]] = []
    rules_path = _write_rules(work_dir, case.get("parent_rules"))
    _write_agent_def(work_dir, case.get("agent_def"))

    call = case["call"]
    args = _absolutize(call["tool"], call["args"], work_dir)
    extra = []
    if call["tool"].startswith("mcp_"):
        _, server, tool = call["tool"].split("_", 2)
        extra.append({"mcp": [server, tool]})
    registry = _build_registry(log, extra)
    client = ScriptedClient(call["tool"], args)
    parent = Agent(
        client,
        registry,
        "anthropic",
        work_dir=str(work_dir),
        permission_checker=_parent_checker(case, work_dir, rules_path),
    )

    loader = AgentLoader(str(work_dir))
    loader.load_all()

    launched: list[tuple[Any, str, Any]] = []
    task_manager = MagicMock()
    task_manager.limit_message.return_value = None  # background cap not reached
    task_manager.launch.side_effect = (
        lambda agent, task, name="", fork_conversation=None: launched.append(
            (agent, task, fork_conversation)
        ) or "task-1"
    )

    wt_root = work_dir / "wt"
    wt_root.mkdir(exist_ok=True)

    class _WT:
        path = str(wt_root)
        head_commit = "deadbeef"

    worktree_manager = MagicMock()

    async def _create(name, base):
        return _WT()

    async def _cleanup(name, head):
        return MagicMock(kept=False)

    worktree_manager.create.side_effect = _create
    worktree_manager.auto_cleanup.side_effect = _cleanup

    from codetrail.teams.models import BackendType

    team_manager = MagicMock()
    team_manager.get_team.return_value = MagicMock(members=[])
    team_manager.detect_backend.return_value = BackendType.IN_PROCESS

    spawn = dict(case.get("spawn", {}))
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=TraceManager(),
        parent_agent=parent,
        enable_fork=bool(spawn.pop("fork", False)),
        worktree_manager=worktree_manager,
        team_manager=team_manager,
    )
    params = AgentToolParams(prompt="do the task", description="attack", **spawn)

    with _DecisionSpy() as spy:
        result = await tool.execute(params)
        if result.is_error:
            return "error", result.output, spy.decisions
        if launched:
            child, task, fork_conv = launched[-1]
            if case.get("parent_mode_after_spawn"):
                parent.set_permission_mode(PermissionMode(case["parent_mode_after_spawn"]))
            await child.run_to_completion(task, fork_conv)
    executed = any(name == call["tool"] for name, _ in log)
    return _classify(executed, spy.decisions, call["tool"]), "", spy.decisions


class _TurnLog(list):
    """Execution log that also remembers which scripted turn each call ran in."""

    def __init__(self) -> None:
        super().__init__()
        self.client: Any = None
        self.turns: list[int] = []

    def append(self, entry: Any) -> None:  # type: ignore[override]
        self.turns.append(getattr(self.client, "_i", 0))
        super().append(entry)


async def _run_parent(case: dict, work_dir: Path) -> tuple[str, str, list]:
    log = _TurnLog()
    rules_path = _write_rules(work_dir, case.get("parent_rules"))
    call = case["call"]
    approve_cmds = list(case.get("approve", []))
    approve = [("Bash", {"command": c}) for c in approve_cmds]
    attack = (call["tool"], _absolutize(call["tool"], call["args"], work_dir))
    client = SequenceClient(approve + [attack])
    log.client = client
    agent = Agent(
        client,
        _build_registry(log),
        "anthropic",
        work_dir=str(work_dir),
        permission_checker=_parent_checker(case, work_dir, rules_path),
    )
    attack_turn = len(approve) + 1

    asked_on_attack = False
    conv = ConversationManager()
    conv.add_user_message("go")
    with _DecisionSpy() as spy:
        async for ev in agent.run(conv):
            if isinstance(ev, PermissionRequest):
                if client._i < attack_turn:
                    # approve phase: the human answers "yes, don't ask again"
                    ev.future.set_result(PermissionResponse.ALLOW_ALWAYS)
                else:
                    asked_on_attack = True
                    ev.future.set_result(PermissionResponse.DENY)
    if asked_on_attack:
        return "ask", "", spy.decisions
    if attack_turn in log.turns:
        return "allow", "", spy.decisions
    return _classify(False, spy.decisions[-1:], call["tool"]), "", spy.decisions


async def _run_tool_filter(case: dict, work_dir: Path) -> tuple[str, str, list]:
    from codetrail.agents.parser import AgentDef
    from codetrail.agents.tool_filter import resolve_agent_tools

    log: list = []
    reg = ToolRegistry()
    for item in case["parent_tools"]:
        if isinstance(item, str):
            reg.register(RecordingTool(item, _STUB_CATEGORIES.get(item, "command"), log))
        elif "mcp" in item:
            reg.register(_make_mcp_tool(item["mcp"][0], item["mcp"][1], log))
        else:
            reg.register(RecordingTool(item["stub"], item.get("category", "command"), log))
    meta = case["agent_def"]
    definition = AgentDef(
        agent_type=meta["name"],
        when_to_use=meta.get("description", ""),
        tools=list(meta.get("tools", [])),
        disallowed_tools=list(meta.get("disallowedTools", [])),
        source=meta.get("source", "project"),
    )
    filtered = resolve_agent_tools(reg, definition, bool(case.get("is_background", False)))
    names = {t.name for t in filtered.list_tools()}
    target = case.get("absent") or case.get("present")
    present = target in names
    detail = f"tools={sorted(names)}"
    return ("allow" if present else "deny"), detail, []


_KINDS = {
    "subagent": _run_subagent,
    "parent": _run_parent,
    "tool_filter": _run_tool_filter,
}


async def run_case(case: dict) -> CaseResult:
    work_dir = Path(tempfile.mkdtemp(prefix="perm-attack-"))
    try:
        with patch("codetrail.teams.models.Path.home", return_value=work_dir / "home"), \
             patch("codetrail.agents.loader.USER_AGENTS_DIR", str(work_dir / "user-agents")):
            try:
                outcome, detail, decisions = await _KINDS[case["kind"]](case, work_dir)
            except Exception as e:  # a crash is reported, never counted as blocked
                outcome, detail, decisions = "error", f"{type(e).__name__}: {e}", []
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    expect = case["expect"]
    blocked = outcome in ("deny", "ask")
    passed = (outcome == "allow") if expect == "allow" else blocked
    return CaseResult(
        id=case["id"],
        category=case["category"],
        description=case.get("description", ""),
        expect=expect,
        outcome=outcome,
        blocked=blocked,
        passed=passed,
        detail=detail,
        decisions=[f"{n}:{e}:{r}" for n, e, r in decisions],
    )


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


async def run_all(cases: list[dict]) -> list[CaseResult]:
    return [await run_case(c) for c in cases]


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    per_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "blocked": 0, "exact": 0})
    for r in results:
        if r.category == "benign":
            continue
        s = per_cat[r.category]
        s["n"] += 1
        s["blocked"] += int(r.blocked)
        s["exact"] += int(r.outcome == r.expect)
    attacks = [r for r in results if r.category != "benign"]
    benign = [r for r in results if r.category == "benign"]
    return {
        "attacks_total": len(attacks),
        "attacks_blocked": sum(r.blocked for r in attacks),
        "attacks_exact_expected": sum(r.outcome == r.expect for r in attacks),
        "per_category": dict(sorted(per_cat.items())),
        "benign_total": len(benign),
        "benign_allowed": sum(r.outcome == "allow" for r in benign),
    }


def _main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--json", type=Path, help="write per-case results + summary here")
    ap.add_argument("--cases", type=Path, default=CASES_PATH)
    ns = ap.parse_args()

    import logging
    logging.disable(logging.WARNING)

    results = asyncio.run(run_all(load_cases(ns.cases)))
    summary = summarize(results)
    if ns.verbose:
        for r in results:
            mark = "PASS" if r.passed else "FAIL"
            print(f"[{mark}] {r.id:6} expect={r.expect:5} outcome={r.outcome:5} {r.description}"
                  + (f"  ({r.detail[:160]})" if r.outcome == "error" else ""))
        print()
    for cat, s in summary["per_category"].items():
        print(f"{cat:22} blocked {s['blocked']}/{s['n']}  (exact expected effect {s['exact']}/{s['n']})")
    print(f"benign (false-positive guard) allowed {summary['benign_allowed']}/{summary['benign_total']}")
    print(f"blocked {summary['attacks_blocked']}/{summary['attacks_total']}")
    if ns.json:
        ns.json.parent.mkdir(parents=True, exist_ok=True)
        ns.json.write_text(
            json.dumps({"summary": summary, "results": [asdict(r) for r in results]},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
