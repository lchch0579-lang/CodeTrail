"""并发上限：一轮内并发工具数有界且结果保序；后台 Agent 超过上限时明确拒绝。"""
from __future__ import annotations

import asyncio
import warnings
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel
from test_agent import MockLLMClient

from codetrail.agent import Agent, StreamingExecutor, ToolResultEvent, _ToolExecResult
from codetrail.agents.task_manager import (
    DEFAULT_MAX_BACKGROUND_AGENTS,
    BackgroundLimitError,
    TaskManager,
)
from codetrail.conversation import ConversationManager
from codetrail.teams.models import BackendType
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    StreamEnd,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolResult,
)
from codetrail.validator import ConfigError, validate_agent_loop


class _Gauge:
    def __init__(self) -> None:
        self.current = 0
        self.peak = 0

    async def run(self, delay: float) -> None:
        self.current += 1
        self.peak = max(self.peak, self.current)
        try:
            await asyncio.sleep(delay)
        finally:
            self.current -= 1


# ---------------------------------------------------------------------------
# StreamingExecutor
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_executor_bounds_concurrency_and_keeps_order() -> None:
    gauge = _Gauge()

    async def slow(i: int) -> _ToolExecResult:
        # 越早提交的越慢，完成顺序与提交顺序相反
        await gauge.run(0.02 * (10 - i))
        return _ToolExecResult(f"t{i}", "Slow", ToolResult(output=f"r{i}"), 0.0)

    executor = StreamingExecutor(max_parallel=3)
    for i in range(10):
        executor.submit(slow(i), tool_id=f"t{i}", tool_name="Slow")
    results = await executor.collect_results()

    assert gauge.peak == 3
    assert [r.tool_id for r in results] == [f"t{i}" for i in range(10)]
    assert [r.result.output for r in results] == [f"r{i}" for i in range(10)]


@pytest.mark.asyncio
async def test_executor_zero_means_unbounded() -> None:
    gauge = _Gauge()

    async def slow(i: int) -> _ToolExecResult:
        await gauge.run(0.02)
        return _ToolExecResult(f"t{i}", "Slow", ToolResult(output="ok"), 0.0)

    executor = StreamingExecutor(max_parallel=0)
    for i in range(12):
        executor.submit(slow(i), tool_id=f"t{i}", tool_name="Slow")
    await executor.collect_results()
    assert gauge.peak == 12


@pytest.mark.asyncio
async def test_cancel_while_queued_does_not_leak_coroutines() -> None:
    started: list[int] = []

    async def slow(i: int) -> _ToolExecResult:
        started.append(i)
        await asyncio.sleep(10)
        return _ToolExecResult(f"t{i}", "Slow", ToolResult(output="ok"), 0.0)

    executor = StreamingExecutor(max_parallel=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # never-awaited 协程会变成异常
        for i in range(5):
            executor.submit(slow(i), tool_id=f"t{i}", tool_name="Slow")
        await asyncio.sleep(0.01)
        await executor.cancel_pending()
    assert sorted(started) == [0, 1]


# ---------------------------------------------------------------------------
# Agent 主循环：真实工具调用路径
# ---------------------------------------------------------------------------

class _P(BaseModel):
    n: int = 0


class _SlowReadTool(Tool):
    name = "SlowRead"
    description = "slow concurrency-safe read"
    category = "read"
    params_model = _P
    is_concurrency_safe = True

    def __init__(self, gauge: _Gauge) -> None:
        self.gauge = gauge

    async def execute(self, params: BaseModel) -> ToolResult:
        assert isinstance(params, _P)
        await self.gauge.run(0.01 * (12 - params.n))
        return ToolResult(output=f"out-{params.n}")


@pytest.mark.asyncio
async def test_agent_parallel_tools_never_exceed_limit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    n = 12
    calls = [ToolCallComplete(f"c{i}", "SlowRead", {"n": i}) for i in range(n)]
    client = MockLLMClient([
        [*calls, StreamEnd("tool_use", 1, 1)],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    gauge = _Gauge()
    registry = ToolRegistry()
    registry.register(_SlowReadTool(gauge))
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path), max_parallel_tools=4)

    conv = ConversationManager()
    conv.add_user_message("go")
    events = [e async for e in agent.run(conv)]

    assert gauge.peak == 4
    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert [e.tool_id for e in results] == [f"c{i}" for i in range(n)]
    blocks = [b for m in conv.history for b in (m.tool_results or [])]
    assert [(b.tool_use_id, b.content) for b in blocks] == [
        (f"c{i}", f"out-{i}") for i in range(n)
    ]


def test_agent_default_parallel_limit_and_inheritance(tmp_path: Path) -> None:
    from codetrail.agent import DEFAULT_MAX_PARALLEL_TOOLS, inherit_runtime_policies

    parent = Agent(MockLLMClient([]), ToolRegistry(), "anthropic", work_dir=str(tmp_path),
                   max_parallel_tools=2)
    child = Agent(MockLLMClient([]), ToolRegistry(), "anthropic", work_dir=str(tmp_path))
    assert child.max_parallel_tools == DEFAULT_MAX_PARALLEL_TOOLS == 8
    inherit_runtime_policies(child, parent)
    assert child.max_parallel_tools == 2


def test_config_validation() -> None:
    cfg = validate_agent_loop(None)
    assert cfg["max_parallel_tools"] == 8
    assert cfg["max_background_agents"] == DEFAULT_MAX_BACKGROUND_AGENTS == 4
    assert validate_agent_loop({"max_parallel_tools": 0})["max_parallel_tools"] == 0
    with pytest.raises(ConfigError):
        validate_agent_loop({"max_parallel_tools": -1})
    with pytest.raises(ConfigError):
        validate_agent_loop({"max_background_agents": "4"})


# ---------------------------------------------------------------------------
# 后台 Agent 上限
# ---------------------------------------------------------------------------

class _BlockingAgent:
    """run_to_completion 一直阻塞到 release 被 set。"""

    def __init__(self, release: asyncio.Event) -> None:
        self.release = release
        self.team_name = ""
        self._team_manager = None
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    async def run_to_completion(self, task: str, conversation=None) -> str:
        await self.release.wait()
        return "done"


async def _wait_until(pred, tries: int = 100) -> None:
    for _ in range(tries):
        if pred():
            return
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_task_manager_rejects_over_cap_and_frees_slot() -> None:
    tm = TaskManager(max_running=2)
    gates = [asyncio.Event() for _ in range(3)]
    tm.launch(_BlockingAgent(gates[0]), "a")
    tm.launch(_BlockingAgent(gates[1]), "b")
    assert tm.running_count() == 2

    with pytest.raises(BackgroundLimitError) as exc:
        tm.launch(_BlockingAgent(gates[2]), "c")
    assert "2/2" in str(exc.value) and "TaskStop" in str(exc.value)
    assert len(tm.list_tasks()) == 2  # 被拒绝的没有登记

    gates[0].set()
    await _wait_until(lambda: tm.running_count() < 2)
    tid = tm.launch(_BlockingAgent(gates[2]), "c")
    assert tm.get(tid) is not None

    for g in gates:
        g.set()
    await _wait_until(lambda: tm.running_count() == 0)
    assert tm.running_count() == 0


@pytest.mark.asyncio
async def test_task_manager_zero_means_unlimited() -> None:
    tm = TaskManager(max_running=0)
    gate = asyncio.Event()
    for i in range(10):
        tm.launch(_BlockingAgent(gate), str(i))
    assert tm.running_count() == 10
    gate.set()
    await _wait_until(lambda: tm.running_count() == 0)


def _agent_tool(tmp_path: Path, task_manager: TaskManager, team_manager=None, worktree_manager=None):
    from codetrail.agents.loader import AgentLoader
    from codetrail.agents.trace import TraceManager
    from codetrail.tools.agent_tool import AgentTool

    parent = Agent(MockLLMClient([]), ToolRegistry(), "anthropic", work_dir=str(tmp_path))
    loader = AgentLoader(str(tmp_path))
    loader.load_all()
    trace = MagicMock(wraps=TraceManager())
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=trace,
        parent_agent=parent,
        worktree_manager=worktree_manager,
        team_manager=team_manager,
    )
    return tool, trace


@pytest.mark.asyncio
async def test_background_subagent_over_cap_returns_error_result(tmp_path: Path) -> None:
    from codetrail.tools.agent_tool import AgentToolParams

    tm = TaskManager(max_running=1)
    gate = asyncio.Event()
    tm.launch(_BlockingAgent(gate), "busy")
    tool, trace = _agent_tool(tmp_path, tm)

    res = await tool.execute(AgentToolParams(
        prompt="look around", description="x",
        subagent_type="general-purpose", run_in_background=True,
    ))
    assert res.is_error
    assert "Background agent limit reached" in res.output
    assert "was NOT started" in res.output
    assert len(tm.list_tasks()) == 1
    trace.create.assert_not_called()  # 拒绝时没有留下追踪节点

    gate.set()
    await _wait_until(lambda: tm.running_count() == 0)


@pytest.mark.asyncio
async def test_inprocess_teammate_over_cap_rejected_before_side_effects(tmp_path: Path) -> None:
    from codetrail.tools.agent_tool import AgentToolParams

    tm = TaskManager(max_running=1)
    gate = asyncio.Event()
    tm.launch(_BlockingAgent(gate), "busy")

    team_manager = MagicMock()
    team_manager.detect_backend.return_value = BackendType.IN_PROCESS
    worktree_manager = MagicMock()
    worktree_manager.create = AsyncMock()
    tool, _ = _agent_tool(tmp_path, tm, team_manager, worktree_manager)

    res = await tool.execute(AgentToolParams(prompt="p", description="d", team_name="squad"))
    assert res.is_error and "Background agent limit reached" in res.output
    worktree_manager.create.assert_not_awaited()
    team_manager.create_team.assert_not_called()
    team_manager.register_member.assert_not_called()

    gate.set()
    await _wait_until(lambda: tm.running_count() == 0)


@pytest.mark.asyncio
async def test_inprocess_teammate_can_be_stopped_with_taskstop(tmp_path: Path) -> None:
    """拒绝信息让模型用 TaskStop 腾名额，那 TaskStop 就得真能停掉进程内队友。"""
    from codetrail.teams.manager import TeamManager
    from codetrail.tools.agent_tool import AgentToolParams
    from codetrail.tools.task_stop import TaskStopParams, TaskStopTool

    wt_dir = tmp_path / "wt"
    wt_dir.mkdir()

    class _WT:
        path = str(wt_dir)
        head_commit = "deadbeef"

    worktree_manager = MagicMock()
    worktree_manager.create = AsyncMock(return_value=_WT())
    team_manager = TeamManager(worktree_manager=worktree_manager)
    team_manager._detected_backend = BackendType.IN_PROCESS

    tm = TaskManager(max_running=1)
    tool, _ = _agent_tool(tmp_path, tm, team_manager, worktree_manager)

    # 队友的模型调用永远不结束，模拟长任务
    async def hang(*args, **kwargs):
        await asyncio.sleep(3600)
        yield  # pragma: no cover

    tool._parent_agent.client.stream = hang  # type: ignore[method-assign]
    res = await tool.execute(
        AgentToolParams(prompt="p", description="d", team_name="squad", name="scout")
    )
    assert not res.is_error, res.output
    assert tm.running_count() == 1
    assert tm.limit_message() is not None

    stop = await TaskStopTool(team_manager=team_manager).execute(TaskStopParams(teammate="scout"))
    assert not stop.is_error and "stopped" in stop.output
    await _wait_until(lambda: tm.running_count() == 0)
    assert tm.running_count() == 0
    assert tm.limit_message() is None
