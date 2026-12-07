"""Regression tests: a cancelled (Esc) turn must still reach the JSONL session.

Before the fix, ``CodeTrailApp._send_message`` and
``RemoteServer._handle_user_message`` only synced the ``SessionJournal`` on
``TurnComplete`` / ``LoopComplete``.  A cancel during tool execution left the
assistant ``tool_use`` message in memory only, and the next message's journal
marked it as already written, so it was never persisted and disappeared after
a restart.  A related crash case: resuming a session whose last line is torn
used to glue the next appended record onto the garbage, losing it too.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from codetrail.agent import Agent
from codetrail.client import LLMClient
from codetrail.conversation import ConversationManager, Message
from codetrail.conversation_pairing import ensure_tool_pairing
from codetrail.memory.session import SessionJournal, SessionManager
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    StreamEnd,
    Tool,
    ToolCallComplete,
    ToolCallStart,
    ToolResult,
)


class _Params(BaseModel):
    pass


class _BlockingWrite(Tool):
    name = "BlockingWrite"
    description = "side-effect tool that blocks until cancelled"
    params_model = _Params
    category = "write"
    is_concurrency_safe = False

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def execute(self, params: BaseModel) -> ToolResult:
        self.started.set()
        await asyncio.Future()  # until cancelled
        return ToolResult("unreachable")


class _OneToolClient(LLMClient):
    async def stream(self, conversation, system="", tools=None):
        yield ToolCallStart("BlockingWrite", "tu-1")
        yield ToolCallComplete("tu-1", "BlockingWrite", {})
        yield StreamEnd("tool_use", input_tokens=1, output_tokens=1)


def _make_agent(work_dir: str) -> tuple[Agent, _BlockingWrite]:
    tool = _BlockingWrite()
    registry = ToolRegistry()
    registry.register(tool)
    return Agent(_OneToolClient(), registry, "anthropic", work_dir=work_dir), tool


def _assert_tool_use_persisted(manager: SessionManager, session_id: str) -> None:
    resumed = manager.resume(session_id)
    assert resumed is not None
    resumed.session.close()
    uses = [tu.tool_use_id for m in resumed.messages for tu in m.tool_uses]
    assert uses == ["tu-1"], "cancelled turn's tool_use was not persisted"
    repaired = ensure_tool_pairing(resumed.messages)
    results = [tr for m in repaired for tr in m.tool_results]
    assert [tr.tool_use_id for tr in results] == ["tu-1"]
    assert results[0].is_error  # filled in as INTERRUPTED on the next request


async def test_tui_escape_cancel_persists_the_cancelled_turn(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("codetrail.agent.build_system_prompt", lambda **_kw: "test")
    from codetrail.app import CodeTrailApp

    app = CodeTrailApp(providers=[])
    async with app.run_test():
        manager = SessionManager(str(tmp_path))
        app.session_manager = manager
        app.session = manager.create()
        agent, tool = _make_agent(str(tmp_path))
        agent.session_id = app.session.session_id
        app.agent = agent

        app._agent_task = asyncio.create_task(app._send_message("do the write"))
        task = app._agent_task
        await asyncio.wait_for(tool.started.wait(), timeout=10)
        app.action_cancel()  # what the Esc binding calls
        await asyncio.wait_for(task, timeout=10)
        session_id = app.session.session_id
        app.session.close()

    _assert_tool_use_persisted(manager, session_id)


async def test_remote_cancel_persists_the_cancelled_turn(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("codetrail.agent.build_system_prompt", lambda **_kw: "test")
    from codetrail.remote import RemoteServer

    manager = SessionManager(str(tmp_path))
    session = manager.create()
    agent, tool = _make_agent(str(tmp_path))
    server = RemoteServer(providers=[], access_token="test")
    server._broadcast = AsyncMock()  # type: ignore[method-assign]
    server.agent = agent
    server.conversation = ConversationManager()
    server.session = session
    server._session_journal = SessionJournal(session, server.conversation)

    assert server._start_user_message("do the write")
    task = server._active_run_task
    await asyncio.wait_for(tool.started.wait(), timeout=10)
    assert server._cancel_active_run()
    await asyncio.wait_for(task, timeout=10)
    session.close()

    _assert_tool_use_persisted(manager, session.session_id)


@pytest.mark.parametrize("tear", ["newline_lost", "mid_record"])
def test_resume_after_torn_last_line_keeps_next_append(tmp_path, tear: str) -> None:
    manager = SessionManager(str(tmp_path))
    session = manager.create()
    session.append(Message(role="user", content="first"))
    session.append(Message(role="assistant", content="second, torn by a crash"))
    session.close()
    jsonl = tmp_path / ".codetrail" / "sessions" / f"{session.session_id}.jsonl"
    data = jsonl.read_bytes().rstrip(b"\r\n")
    jsonl.write_bytes(data if tear == "newline_lost" else data[:-6])

    resumed = manager.resume(session.session_id)
    assert resumed is not None
    assert resumed.messages[0].content == "first"
    resumed.session.append(Message(role="user", content="after restart"))
    resumed.session.close()

    again = manager.resume(session.session_id)
    assert again is not None
    again.session.close()
    assert [m.content for m in again.messages][-1] == "after restart"
