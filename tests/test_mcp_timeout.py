"""MCP 工具调用超时：卡住的服务器返回错误 ToolResult，调用被取消，配对不受影响。"""
from __future__ import annotations

import asyncio
import sys
import textwrap
from pathlib import Path

import pytest
from mcp import types as mcp_types
from test_agent import MockLLMClient

from codetrail.agent import Agent, ToolResultEvent
from codetrail.config import ConfigError, MCPServerConfig, load_config
from codetrail.conversation import ConversationManager
from codetrail.mcp.client import MCPClient, MCPToolTimeoutError
from codetrail.mcp.tool_wrapper import MCPToolWrapper
from codetrail.tools import ToolRegistry
from codetrail.tools.base import StreamEnd, TextDelta, ToolCallComplete


class _HangingSession:
    """call_tool 永不返回的假会话，记录是否被取消。"""

    def __init__(self) -> None:
        self.cancelled = False
        self.calls = 0

    async def call_tool(self, name, arguments):
        self.calls += 1
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def _tool_def(name: str = "slow") -> mcp_types.Tool:
    return mcp_types.Tool(
        name=name,
        description="slow tool",
        inputSchema={"type": "object", "properties": {}},
    )


def _hanging_client(timeout: float) -> tuple[MCPClient, _HangingSession]:
    client = MCPClient(MCPServerConfig(name="srv", command="unused", timeout=timeout))
    session = _HangingSession()
    client._session = session  # type: ignore[assignment]
    client._alive = True
    return client, session


@pytest.mark.asyncio
async def test_call_tool_times_out_and_cancels():
    client, session = _hanging_client(timeout=0.05)
    with pytest.raises(MCPToolTimeoutError) as exc:
        await client.call_tool("slow", {})
    assert session.cancelled is True
    assert exc.value.timeout == 0.05
    assert "timed out after 0.05s" in str(exc.value)


@pytest.mark.asyncio
async def test_wrapper_returns_error_result_and_keeps_session():
    client, session = _hanging_client(timeout=0.05)
    wrapper = MCPToolWrapper("srv", _tool_def(), client)
    result = await wrapper.execute(wrapper.params_model())
    assert result.is_error is True
    assert "timed out" in result.output
    assert session.cancelled is True
    # 超时不判死会话，下次调用不会触发重连
    assert client.is_alive is True


@pytest.mark.asyncio
async def test_agent_pairs_timed_out_mcp_call(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client, _session = _hanging_client(timeout=0.05)
    wrapper = MCPToolWrapper("srv", _tool_def(), client)
    registry = ToolRegistry()
    registry.register(wrapper)
    llm = MockLLMClient([
        [ToolCallComplete("m1", wrapper.name, {}), StreamEnd("tool_use", 1, 1)],
        [TextDelta("ok"), StreamEnd("end_turn", 1, 1)],
    ])
    agent = Agent(llm, registry, "anthropic", work_dir=str(tmp_path))
    conv = ConversationManager()
    conv.add_user_message("call it")

    events = await asyncio.wait_for(_drain(agent, conv), timeout=10)
    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert len(results) == 1 and results[0].tool_id == "m1" and results[0].is_error
    blocks = [b for m in conv.history for b in (m.tool_results or [])]
    assert [b.tool_use_id for b in blocks] == ["m1"]
    assert "timed out" in blocks[0].content


async def _drain(agent, conv):
    return [e async for e in agent.run(conv)]


_SERVER = textwrap.dedent('''
    import asyncio
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("hang")

    @mcp.tool()
    async def slow() -> str:
        await asyncio.sleep(30)
        return "late"

    @mcp.tool()
    async def fast() -> str:
        return "quick"

    mcp.run()
''')


@pytest.mark.asyncio
async def test_real_stdio_server_timeout_then_session_still_usable(tmp_path: Path):
    script = tmp_path / "hang_server.py"
    script.write_text(_SERVER, encoding="utf-8")
    client = MCPClient(
        MCPServerConfig(name="hang", command=sys.executable, args=[str(script)], timeout=0.5)
    )
    try:
        await asyncio.wait_for(client.connect(), timeout=30)
    except Exception as e:  # pragma: no cover - 环境问题时跳过而不是误报
        pytest.skip(f"cannot start stdio MCP server: {e}")
    try:
        wrappers = {t.name: MCPToolWrapper("hang", t, client) for t in await client.list_tools()}
        slow = wrappers["slow"]
        result = await slow.execute(slow.params_model())
        assert result.is_error and "timed out after 0.5s" in result.output

        fast = wrappers["fast"]
        result = await asyncio.wait_for(fast.execute(fast.params_model()), timeout=10)
        assert result.is_error is False
        assert result.output == "quick"
    finally:
        await client.close()


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


_BASE = """\
    providers:
      - name: t
        protocol: openai
        base_url: http://localhost
        model: gpt-4o
    mcp_servers:
"""


def test_config_timeout_default_and_override(tmp_path: Path):
    path = _write(tmp_path, _BASE + """\
      - name: a
        command: npx
      - name: b
        command: npx
        timeout: 5
      - name: c
        url: https://example.com/mcp
        timeout: 0
""")
    servers = {s.name: s for s in load_config(path).mcp_servers}
    assert servers["a"].timeout == 60.0
    assert servers["b"].timeout == 5.0
    assert servers["c"].timeout == 0.0


@pytest.mark.parametrize("bad", ["-1", "true", '"slow"'])
def test_config_timeout_rejects_invalid(tmp_path: Path, bad: str):
    path = _write(tmp_path, _BASE + f"""\
      - name: a
        command: npx
        timeout: {bad}
""")
    with pytest.raises(ConfigError, match="timeout"):
        load_config(path)


@pytest.mark.asyncio
async def test_zero_timeout_means_unbounded():
    client, session = _hanging_client(timeout=0)
    task = asyncio.create_task(client.call_tool("slow", {}))
    await asyncio.sleep(0.1)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
