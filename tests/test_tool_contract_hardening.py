"""Opt-in tool contract hardening (config ``tool_contract_hardening``, default off).

Covers the three contracts (execution namespace, Grep path kind, unavailable
test runner), default-off identity, config plumbing, permission precedence,
ToolUse/ToolResult pairing and safe telemetry.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from pydantic import BaseModel
from test_agent import MockLLMClient

from codetrail.agent import Agent, ToolResultEvent, ToolUseEvent
from codetrail.config import AppConfig, _merge_config
from codetrail.conversation import ConversationManager
from codetrail.permissions import PermissionMode
from codetrail.runlog import _event_payload
from codetrail.tool_contract import (
    ContractEvent,
    ContractLayer,
    WorkspaceNamespace,
    grep_path_kind,
    runner_missing,
)
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    StreamEnd,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolResult,
)
from codetrail.tools.grep import GREP_ACCEPTS_FILE_PATH, Grep, Params
from codetrail.validator import ConfigError, validate_config_structure

HOST = "/host/repo"


def _ns() -> WorkspaceNamespace:
    return WorkspaceNamespace.container(HOST, "/testbed")


# ---------------------------------------------------------------------------
# Contract 1: execution namespace
# ---------------------------------------------------------------------------

def test_namespace_container_and_local_roots():
    ns = _ns()
    assert ns.model_visible_repo_root == ns.execution_repo_root == "/testbed"
    assert ns.internal_repo_root == HOST
    local = WorkspaceNamespace.local("/local/project")
    assert local.model_visible_repo_root == "/local/project"
    assert local.prepare_bash("cd /local/project && pwd") == ("cd /local/project && pwd", None)


def test_known_host_root_prefix_is_canonicalized():
    assert _ns().prepare_bash(f"cd {HOST}/tests && python runtests.py") == (
        "cd '/testbed/tests' && python runtests.py",
        "HOST_PATH_CANONICALIZED",
    )
    assert _ns().prepare_bash(f"cd {HOST}; pwd")[1] == "HOST_PATH_CANONICALIZED"


@pytest.mark.parametrize("command", [f"cd {HOST}/$NAME && pwd", f"cd {HOST}/../secret", f"cd {HOST}/*"])
def test_ambiguous_host_paths_are_rejected(command):
    assert _ns().prepare_bash(command) == (command, "HOST_PATH_REJECTED")


@pytest.mark.parametrize("command", [
    "cd /other/repo && pwd",
    "cd /host/repository",
    "echo '/host/repo'",
    "python -c \"print('/host/repo')\"",
    "ls /host/repo",
])
def test_unknown_paths_and_user_data_are_not_rewritten(command):
    assert _ns().prepare_bash(command) == (command, None)


def test_complex_shell_gets_feedback_not_rewrite():
    command = f"cd /tmp; cd {HOST} && pwd"
    assert _ns().prepare_bash(command) == (command, None)
    result, events = ContractLayer(_ns()).finish(
        "Bash", {"command": command},
        ToolResult(f"bash: line 1: cd: {HOST}: No such file or directory", True), "id", 1,
    )
    assert "HOST_PATH_NOT_VISIBLE_IN_EXECUTION_ENV" in result.output
    assert result.is_error is True
    assert [e.event_type for e in events] == ["HOST_PATH_REJECTED"]
    assert events[0].metadata["phase"] == "result"


def test_only_generated_file_tool_headers_are_mapped():
    layer = ContractLayer(_ns())
    out = f"Updated {HOST}/a.py with 1 addition\n+ literal {HOST}/user-data"
    result, _ = layer.finish("EditFile", {}, ToolResult(out), "id", 1)
    assert result.output.startswith("Updated /testbed/a.py")
    assert f"+ literal {HOST}/user-data" in result.output
    numbered = f"1: {HOST}/user-data"
    assert layer.finish("ReadFile", {}, ToolResult(numbered), "id", 1)[0].output == numbered


# ---------------------------------------------------------------------------
# Contract 2: Grep path kind
# ---------------------------------------------------------------------------

async def _grep(params: Params, accept_files: bool) -> ToolResult:
    token = GREP_ACCEPTS_FILE_PATH.set(accept_files)
    try:
        return await Grep().execute(params)
    finally:
        GREP_ACCEPTS_FILE_PATH.reset(token)


async def test_grep_directory_unchanged_and_file_searched_when_enabled(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("hello\nworld\n")
    directory = Params(pattern="hello", path=str(tmp_path))
    assert await _grep(directory, True) == await _grep(directory, False)
    hit = await _grep(Params(pattern="hello", path=str(f)), True)
    assert (hit.output, hit.is_error) == ("a.py:1:hello", False)
    assert (await _grep(Params(pattern="absent", path=str(f)), True)).output == "No matches found."
    # Default (flag off): legacy directory-only behaviour is preserved.
    assert (await _grep(Params(pattern="hello", path=str(f)), False)).output == "No matches found."
    assert (await Grep().execute(Params(pattern="hello", path=str(f)))).output == "No matches found."


async def test_grep_missing_path_keeps_existing_error(tmp_path):
    r = await _grep(Params(pattern="x", path=str(tmp_path / "missing")), True)
    assert r.is_error and "path not found" in r.output


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a special file (FIFO)")
async def test_grep_special_path_reports_kind_mismatch(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    r = await _grep(Params(pattern="x", path=str(fifo)), True)
    assert r.is_error and r.output.startswith("PATH_KIND_MISMATCH")
    assert grep_path_kind(str(fifo), tmp_path) == "unsupported"


def test_grep_path_kind_scope_and_execution_root(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "m.py").write_text("x")
    outside = tmp_path / "secret"
    outside.write_text("secret")
    assert grep_path_kind("pkg/m.py", repo) == "file"
    assert grep_path_kind("/testbed/pkg", repo, scoped=True, execution_root="/testbed") == "directory"
    assert grep_path_kind("/testbed/pkg/m.py", repo, scoped=True, execution_root="/testbed") == "file"
    assert grep_path_kind("nope.py", repo) == "missing"
    assert grep_path_kind(str(outside), repo, scoped=True) == "outside"
    link = repo / "escape"
    try:
        link.symlink_to(outside)
    except OSError:
        return  # symlink privilege missing on this Windows host
    assert grep_path_kind(str(link), repo, scoped=True) == "outside"


# ---------------------------------------------------------------------------
# Contract 3: unavailable test runner
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("command", "output", "expected"), [
    ("pytest -q", "bash: line 1: pytest: command not found", "pytest executable"),
    ("cd x && pytest tests/", "/bin/sh: 1: pytest: not found", "pytest executable"),
    ("python -m pytest", "/env/bin/python: No module named pytest", "pytest module"),
    ("python -m sympy.testing.runtests",
     "/env/bin/python: Error while finding module specification for 'sympy.testing.runtests' "
     "(ModuleNotFoundError: No module named 'sympy.testing')", "sympy.testing.runtests"),
])
def test_runner_missing_detected(command, output, expected):
    assert runner_missing(command, output) == expected


@pytest.mark.parametrize("output", [
    "3 passed in 1s", "1 failed, 2 passed", "Traceback: TypeError",
    "ModuleNotFoundError: No module named 'project'", "No matches found.",
])
def test_normal_results_are_not_runner_unavailable(output):
    assert runner_missing("python -m pytest", output) is None


def test_echoed_text_is_not_runner_unavailable():
    assert runner_missing("echo 'No module named pytest'", "No module named pytest") is None


def test_masked_pipeline_annotated_and_is_error_preserved(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "runtests.py").write_text("")
    layer = ContractLayer(WorkspaceNamespace.local(str(tmp_path)))
    result, events = layer.finish(
        "Bash", {"command": "python -m pytest | tail"},
        ToolResult("/env/bin/python: No module named pytest", False), "id", 3,
    )
    assert result.is_error is False
    assert "TEST_RUNNER_UNAVAILABLE: pytest module" in result.output
    assert "tests/runtests.py" in result.output and "not proven runnable" in result.output
    assert [e.event_type for e in events] == ["TEST_RUNNER_UNAVAILABLE", "TEST_RUNNER_HINTED"]
    assert (events[0].tool_use_id, events[0].turn) == ("id", 3)


def test_capabilities_report_entrypoints_only(tmp_path):
    layer = ContractLayer(WorkspaceNamespace.local(str(tmp_path)))
    assert layer.capabilities()["entrypoints"] == []
    (tmp_path / "pytest.ini").write_text("")
    cap = layer.capabilities()
    assert cap["entrypoints"] == [{"path": "pytest.ini", "status": "DETECTED_ENTRYPOINT"}]
    assert cap["pytest_module"] == cap["pytest_executable"] == "UNKNOWN"


def test_disabled_layer_is_identity():
    layer = ContractLayer(_ns(), enabled=False)
    command = f"cd {HOST} && pytest"
    args, rejected, events = layer.prepare("Bash", {"command": command}, "id", 1)
    assert (args["command"], rejected, events) == (command, None, [])
    r = ToolResult("bash: pytest: command not found")
    assert layer.finish("Bash", {"command": "pytest"}, r, "id", 1) == (r, [])


# ---------------------------------------------------------------------------
# Config plumbing (default off)
# ---------------------------------------------------------------------------

def test_config_default_false_and_validated():
    assert AppConfig(providers=[]).tool_contract_hardening is False
    assert validate_config_structure({}, require_providers=False)["tool_contract_hardening"] is False
    on = validate_config_structure({"tool_contract_hardening": True}, require_providers=False)
    assert on["tool_contract_hardening"] is True
    with pytest.raises(ConfigError):
        validate_config_structure({"tool_contract_hardening": "false"}, require_providers=False)


def test_config_merge_only_when_provided():
    base = AppConfig(providers=[])
    override = AppConfig(providers=[], tool_contract_hardening=True,
                         _provided_fields={"tool_contract_hardening"})
    assert _merge_config(base, override).tool_contract_hardening is True
    untouched = AppConfig(providers=[], tool_contract_hardening=True)
    assert _merge_config(AppConfig(providers=[]), untouched).tool_contract_hardening is False


def test_agent_default_is_off():
    agent = Agent(MockLLMClient([]), ToolRegistry(), "openai", work_dir="/w")
    assert agent.tool_contract_hardening is False
    assert agent.workspace_namespace == WorkspaceNamespace.local("/w")


# ---------------------------------------------------------------------------
# Agent integration
# ---------------------------------------------------------------------------

class _BashParams(BaseModel):
    command: str
    timeout: int = 120


class RecordingBash(Tool):
    """Stand-in for a container Bash: records what would run, returns a fixed output."""

    name = "Bash"
    description = "bash"
    params_model = _BashParams
    category = "command"
    is_concurrency_safe = False

    def __init__(self, output: str = "ok", is_error: bool = False) -> None:
        self.commands: list[str] = []
        self.output = output
        self.is_error = is_error

    async def execute(self, params: _BashParams) -> ToolResult:
        self.commands.append(params.command)
        return ToolResult(self.output, self.is_error)


def _script(*calls: ToolCallComplete) -> list[list]:
    return [[*calls, StreamEnd("tool_use", 1, 1)], [TextDelta("done"), StreamEnd("end_turn", 1, 1)]]


async def _run(agent: Agent) -> tuple[list, ConversationManager]:
    conv = ConversationManager()
    conv.add_user_message("task")
    return [e async for e in agent.run(conv)], conv


def _paired(events: list, conv: ConversationManager) -> list[str]:
    uses = [e.tool_id for e in events if isinstance(e, ToolUseEvent)]
    assert uses == [e.tool_id for e in events if isinstance(e, ToolResultEvent)]
    assert [b.tool_use_id for m in conv.history for b in m.tool_uses] == \
        [b.tool_use_id for m in conv.history for b in m.tool_results]
    return uses


async def test_grep_file_adapted_with_paired_safe_telemetry_and_shared_registry(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("needle")
    registry = ToolRegistry()
    registry.register(Grep())
    for enabled in (True, False):  # same registry: flag-on must not leak into flag-off
        call = ToolCallComplete("same-id", "Grep", {"path": str(f), "pattern": "needle"})
        agent = Agent(MockLLMClient(_script(call)), registry, "openai", work_dir=str(tmp_path),
                      max_iterations=3, tool_contract_hardening=enabled)
        events, conv = await _run(agent)
        assert _paired(events, conv) == ["same-id"]
        results = [e for e in events if isinstance(e, ToolResultEvent)]
        contracts = [e for e in events if isinstance(e, ContractEvent)]
        if enabled:
            assert [c.event_type for c in contracts] == ["GREP_FILE_PATH_ADAPTED"]
            assert contracts[0].tool_use_id == "same-id"
            payload = _event_payload(contracts[0])
            assert payload["event_type"] == "GREP_FILE_PATH_ADAPTED"
            assert "needle" not in str(payload)
            assert "needle" in results[0].output
        else:
            assert contracts == []
            assert results[0].output == "No matches found."
    assert GREP_ACCEPTS_FILE_PATH.get() is False


async def test_container_namespace_maps_cd_and_environment(tmp_path):
    bash = RecordingBash()
    registry = ToolRegistry()
    registry.register(bash)
    host = tmp_path.as_posix()  # forward slashes: a plain prefix on every OS
    call = ToolCallComplete("t1", "Bash", {"command": f"cd {host}/sub && ls"})
    agent = Agent(MockLLMClient(_script(call)), registry, "openai", work_dir=host, max_iterations=3,
                  tool_contract_hardening=True,
                  workspace_namespace=WorkspaceNamespace.container(host, "/testbed"))
    events, conv = await _run(agent)
    _paired(events, conv)
    assert bash.commands == ["cd '/testbed/sub' && ls"]
    assert [e.event_type for e in events if isinstance(e, ContractEvent)] == ["HOST_PATH_CANONICALIZED"]
    env = conv.history[0].content
    assert "Current working directory: /testbed" in env and host not in env


async def test_container_rejects_ambiguous_host_path_without_running(tmp_path):
    bash = RecordingBash()
    registry = ToolRegistry()
    registry.register(bash)
    host = tmp_path.as_posix()  # forward slashes: a plain prefix on every OS
    call = ToolCallComplete("t1", "Bash", {"command": f"cd {host}/$X && ls"})
    agent = Agent(MockLLMClient(_script(call)), registry, "openai", work_dir=host, max_iterations=3,
                  tool_contract_hardening=True,
                  workspace_namespace=WorkspaceNamespace.container(host, "/testbed"))
    events, conv = await _run(agent)
    _paired(events, conv)
    assert bash.commands == []
    result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert result.is_error and result.output.startswith("HOST_PATH_NOT_VISIBLE_IN_EXECUTION_ENV")


async def test_flag_off_is_unchanged_in_container_setup(tmp_path):
    bash = RecordingBash(output="bash: line 1: pytest: command not found", is_error=True)
    registry = ToolRegistry()
    registry.register(bash)
    host = tmp_path.as_posix()  # forward slashes: a plain prefix on every OS
    call = ToolCallComplete("t1", "Bash", {"command": f"cd {host} && pytest"})
    agent = Agent(MockLLMClient(_script(call)), registry, "openai", work_dir=host, max_iterations=3,
                  workspace_namespace=WorkspaceNamespace.container(host, "/testbed"))
    events, conv = await _run(agent)
    assert bash.commands == [f"cd {host} && pytest"]
    result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert result.output == "bash: line 1: pytest: command not found"
    assert not [e for e in events if isinstance(e, ContractEvent)]
    assert f"Current working directory: {host}" in conv.history[0].content


async def test_runner_unavailable_annotated_through_agent(tmp_path):
    (tmp_path / "manage.py").write_text("")
    bash = RecordingBash(output="bash: line 1: pytest: command not found", is_error=True)
    registry = ToolRegistry()
    registry.register(bash)
    call = ToolCallComplete("t1", "Bash", {"command": "pytest -q tests"})
    agent = Agent(MockLLMClient(_script(call)), registry, "openai", work_dir=str(tmp_path),
                  max_iterations=3, tool_contract_hardening=True)
    events, _ = await _run(agent)
    result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert result.is_error is True
    assert "TEST_RUNNER_UNAVAILABLE: pytest executable" in result.output
    assert "manage.py" in result.output
    kinds = [e.event_type for e in events if isinstance(e, ContractEvent)]
    assert kinds == ["TEST_RUNNER_UNAVAILABLE", "TEST_RUNNER_HINTED"]
    assert "pytest -q" not in str([_event_payload(e) for e in events if isinstance(e, ContractEvent)])


class _Checker:
    """Minimal permission checker double: decision by predicate on the command/path."""

    def __init__(self, effect_for) -> None:
        self.mode = PermissionMode.DEFAULT
        self.effect_for = effect_for
        self.checked: list[dict] = []

    def check(self, tool, arguments):
        self.checked.append(dict(arguments))
        return SimpleNamespace(effect=self.effect_for(arguments), reason="test", hard=False)


async def test_permission_denial_precedes_contract_layer():
    registry = ToolRegistry()
    registry.register(Grep())
    checker = _Checker(lambda _args: "deny")
    agent = Agent(None, registry, "openai", permission_checker=checker, tool_contract_hardening=True)
    out = await agent._execute_single_tool_direct(
        ToolCallComplete("denied", "Grep", {"path": "/outside", "pattern": "secret"}))
    assert out.result.is_error and "Permission denied" in out.result.output
    assert agent._contract_events == {}


async def test_canonical_command_is_rechecked_by_permission_checker(tmp_path):
    bash = RecordingBash()
    registry = ToolRegistry()
    registry.register(bash)
    host = tmp_path.as_posix()  # forward slashes: a plain prefix on every OS
    # Allows the original command, refuses anything mentioning the canonical root.
    checker = _Checker(lambda args: "ask" if "/testbed" in args.get("command", "") else "allow")
    agent = Agent(None, registry, "openai", work_dir=host, permission_checker=checker,
                  tool_contract_hardening=True,
                  workspace_namespace=WorkspaceNamespace.container(host, "/testbed"))
    out = await agent._execute_single_tool_direct(
        ToolCallComplete("t1", "Bash", {"command": f"cd {host} && rm -rf build"}))
    assert bash.commands == []
    assert out.result.is_error and "canonical" in out.result.output
    assert [a["command"] for a in checker.checked] == [f"cd {host} && rm -rf build", "cd '/testbed' && rm -rf build"]


def test_runtime_text_maps_root_boundary_only():
    ns = _ns()
    assert ns.runtime_text(f"{HOST}/a.py") == "/testbed/a.py"
    assert ns.runtime_text(f"{HOST}x/a.py") == f"{HOST}x/a.py"
    assert WorkspaceNamespace.local(HOST).runtime_text(f"{HOST}/a.py") == f"{HOST}/a.py"


def test_contract_event_payload_fields():
    event = ContractLayer(_ns()).event("GREP_PATH_KIND_ERROR", "Grep", "id", 2, "cat", "act", path_kind="missing")
    payload = _event_payload(event)
    assert payload == {
        "event": "ContractEvent", "event_type": "GREP_PATH_KIND_ERROR", "turn": 2, "tool_name": "Grep",
        "tool_use_id": "id", "metadata": {"path_kind": "missing"}, "original_category": "cat",
        "action_taken": "act",
    }
