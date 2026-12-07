from __future__ import annotations

import json

import pytest

from codetrail.agent import (
    Agent,
    LoopComplete,
    StreamText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
)
from codetrail.client import LLMClient
from codetrail.conversation import ConversationManager
from codetrail.runlog import RunRecorder, summarize_run
from codetrail.tools import ToolRegistry
from codetrail.tools.base import StreamEnd, TextDelta


class _OneShotClient(LLMClient):
    async def stream(self, conversation, system="", tools=None):
        yield TextDelta("done")
        yield StreamEnd("end_turn", input_tokens=5, output_tokens=1)


def test_run_log_records_metadata_without_sensitive_content(tmp_path) -> None:
    recorder = RunRecorder(str(tmp_path))
    trace = recorder.start(
        agent_id="agent-1",
        session_id="session-1",
        protocol="openai",
        parent_id=None,
    )
    assert trace is not None

    trace.record(StreamText("private model output"))
    trace.record(
        ToolUseEvent(
            tool_name="Bash",
            tool_id="tool-1",
            arguments={"command": "echo secret-value", "token": "secret-token"},
        )
    )
    trace.record(
        ToolResultEvent(
            tool_id="tool-1",
            tool_name="Bash",
            output="secret tool output",
            is_error=True,
            elapsed=0.25,
        )
    )
    trace.record(UsageEvent(input_tokens=100, output_tokens=20))
    trace.record(TurnComplete(turn=1))
    trace.record(LoopComplete(total_turns=1))
    trace.close("completed")

    raw = trace.path.read_text(encoding="utf-8")
    assert "private model output" not in raw
    assert "secret-value" not in raw
    assert "secret-token" not in raw
    assert "secret tool output" not in raw
    assert '"argument_keys":["command","token"]' in raw

    summary = summarize_run(trace.path)
    assert summary is not None
    assert summary.status == "completed"
    assert summary.turns == 1
    assert summary.tool_calls == 1
    assert summary.tool_errors == 1
    assert summary.input_tokens == 100
    assert summary.output_tokens == 20


def test_run_recorder_rejects_path_traversal_lookup(tmp_path) -> None:
    recorder = RunRecorder(str(tmp_path))
    assert recorder.find("../../config") is None


def test_run_summary_tolerates_truncated_last_line(tmp_path) -> None:
    path = tmp_path / "run_partial.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "run_started",
                "run_id": "run_partial",
                "ts": "2026-01-01T00:00:00+00:00",
            }
        )
        + "\n{truncated",
        encoding="utf-8",
    )

    summary = summarize_run(path)
    assert summary is not None
    assert summary.status == "incomplete"


@pytest.mark.asyncio
async def test_agent_automatically_records_a_complete_run(tmp_path) -> None:
    recorder = RunRecorder(str(tmp_path))
    agent = Agent(
        client=_OneShotClient(),
        registry=ToolRegistry(),
        protocol="openai",
        work_dir=str(tmp_path),
        run_recorder=recorder,
    )
    conversation = ConversationManager()
    conversation.add_user_message("hello")

    events = [event async for event in agent.run(conversation)]

    assert any(isinstance(event, LoopComplete) for event in events)
    summaries = recorder.list_runs()
    assert len(summaries) == 1
    assert summaries[0].status == "completed"
    assert summaries[0].input_tokens == 5
