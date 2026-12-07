"""StreamingExecutor 失败任务保留 tool_id：真实错误文本回给模型，而不是被补成 INTERRUPTED。"""
from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel
from test_agent import MockLLMClient

from codetrail.agent import Agent, StreamingExecutor, ToolResultEvent
from codetrail.conversation import ConversationManager
from codetrail.conversation_pairing import INTERRUPTED_TOOL_RESULT
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    StreamEnd,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolResult,
)


@pytest.mark.asyncio
async def test_failed_task_keeps_tool_id_and_error_text():
    async def boom():
        raise RuntimeError("hook exploded")

    async def ok():
        from codetrail.agent import _ToolExecResult

        return _ToolExecResult("t2", "Glob", ToolResult(output="fine"), 0.0)

    executor = StreamingExecutor()
    executor.submit(boom(), tool_id="t1", tool_name="Grep")
    executor.submit(ok(), tool_id="t2", tool_name="Glob")

    results = await executor.collect_results()

    assert [r.tool_id for r in results] == ["t1", "t2"]
    assert results[0].tool_name == "Grep"
    assert results[0].result.is_error is True
    assert "RuntimeError: hook exploded" in results[0].result.output
    assert results[1].result.output == "fine"


@pytest.mark.asyncio
async def test_cancelled_task_keeps_tool_id():
    async def cancelled():
        raise asyncio.CancelledError

    executor = StreamingExecutor()
    executor.submit(cancelled(), tool_id="t9", tool_name="Read")
    results = await executor.collect_results()
    assert results[0].tool_id == "t9"
    assert "CancelledError" in results[0].result.output


class _P(BaseModel):
    pass


class _SafeTool(Tool):
    name = "SafeTool"
    description = "concurrency-safe tool"
    category = "read"
    params_model = _P
    is_concurrency_safe = True

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output="ok")


@pytest.mark.asyncio
async def test_agent_returns_real_error_for_crashed_streaming_tool(tmp_path, monkeypatch):
    """流式提前执行的工具在 post hook 处崩溃：历史里的结果应是真实错误，不是 INTERRUPTED。"""
    monkeypatch.chdir(tmp_path)
    client = MockLLMClient([
        [ToolCallComplete("t1", "SafeTool", {}), StreamEnd("tool_use", 1, 1)],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    registry = ToolRegistry()
    registry.register(_SafeTool())
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path))

    async def crash(tc, result):
        raise ValueError("post hook crashed")

    monkeypatch.setattr(agent, "_run_post_tool_hooks", crash)

    conv = ConversationManager()
    conv.add_user_message("go")
    events = [e async for e in agent.run(conv)]

    tr_events = [e for e in events if isinstance(e, ToolResultEvent)]
    assert len(tr_events) == 1
    assert tr_events[0].tool_id == "t1"
    assert tr_events[0].tool_name == "SafeTool"
    assert tr_events[0].is_error

    blocks = [b for m in conv.history for b in (m.tool_results or [])]
    assert len(blocks) == 1
    assert blocks[0].tool_use_id == "t1"
    assert "post hook crashed" in blocks[0].content
    assert blocks[0].content != INTERRUPTED_TOOL_RESULT
