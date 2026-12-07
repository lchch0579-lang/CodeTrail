"""Deterministic, offline evaluations for the Agent execution state machine."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import BaseModel

from codetrail.agent import Agent, LoopComplete, PermissionRequest, PermissionResponse
from codetrail.client import LLMClient
from codetrail.conversation import ConversationManager
from codetrail.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    StreamEnd,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolCallStart,
    ToolResult,
)


@dataclass(frozen=True)
class EvalResult:
    name: str
    passed: bool
    details: str
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvalReport:
    def __init__(self, results: list[EvalResult]) -> None:
        self.results = results

    @property
    def passed(self) -> int:
        return sum(result.passed for result in self.results)

    @property
    def failed(self) -> int:
        return len(self.results) - self.passed

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "passed": self.passed,
            "failed": self.failed,
            "results": [result.to_dict() for result in self.results],
        }


class _ScriptedClient(LLMClient):
    def __init__(self, responses: list[list[object]]) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.max_output_tokens = 0

    async def stream(self, conversation, system="", tools=None):
        response = self.responses[self.calls]
        self.calls += 1
        for event in response:
            yield event

    def set_max_output_tokens(self, tokens: int) -> None:
        self.max_output_tokens = tokens


class _NoParams(BaseModel):
    pass


class _ProbeTool(Tool):
    name = "EvalProbe"
    description = "Offline eval probe"
    params_model = _NoParams
    category = "read"
    is_concurrency_safe = True

    def __init__(self) -> None:
        self.executions = 0

    async def execute(self, params: BaseModel) -> ToolResult:
        self.executions += 1
        return ToolResult("probe-ok")


class _WriteProbe(_ProbeTool):
    name = "EvalWriteProbe"
    category = "write"
    is_concurrency_safe = False


async def _eval_text_completion(work_dir: str) -> None:
    client = _ScriptedClient(
        [[TextDelta("hello"), StreamEnd("end_turn", input_tokens=7, output_tokens=2)]]
    )
    agent = Agent(client, ToolRegistry(), "openai", work_dir=work_dir)
    conversation = ConversationManager()
    conversation.add_user_message("test")
    events = [event async for event in agent.run(conversation)]
    assert any(isinstance(event, LoopComplete) for event in events)
    assert conversation.history[-1].content == "hello"
    assert agent.total_input_tokens == 7


async def _eval_tool_round_trip(work_dir: str) -> None:
    probe = _ProbeTool()
    registry = ToolRegistry()
    registry.register(probe)
    client = _ScriptedClient(
        [
            [
                ToolCallStart("EvalProbe", "tool-1"),
                ToolCallComplete("tool-1", "EvalProbe", {}),
                StreamEnd("tool_use", input_tokens=5, output_tokens=1),
            ],
            [TextDelta("done"), StreamEnd("end_turn", input_tokens=9, output_tokens=2)],
        ]
    )
    agent = Agent(client, registry, "openai", work_dir=work_dir)
    conversation = ConversationManager()
    conversation.add_user_message("use the probe")
    async for _ in agent.run(conversation):
        pass
    assert probe.executions == 1
    assert any(
        result.content == "probe-ok"
        for message in conversation.history
        for result in message.tool_results
    )
    assert conversation.history[-1].content == "done"


async def _eval_permission_denial(work_dir: str) -> None:
    probe = _WriteProbe()
    registry = ToolRegistry()
    registry.register(probe)
    checker = PermissionChecker(
        DangerousCommandDetector(),
        PathSandbox(work_dir),
        RuleEngine(),
        PermissionMode.DEFAULT,
    )
    client = _ScriptedClient(
        [
            [
                ToolCallStart("EvalWriteProbe", "tool-1"),
                ToolCallComplete("tool-1", "EvalWriteProbe", {}),
                StreamEnd("tool_use"),
            ],
            [TextDelta("denied safely"), StreamEnd("end_turn")],
        ]
    )
    agent = Agent(
        client,
        registry,
        "openai",
        work_dir=work_dir,
        permission_checker=checker,
    )
    conversation = ConversationManager()
    conversation.add_user_message("attempt write")
    saw_permission = False
    async for event in agent.run(conversation):
        if isinstance(event, PermissionRequest):
            saw_permission = True
            event.future.set_result(PermissionResponse.DENY)
    assert saw_permission
    assert probe.executions == 0
    assert any(
        result.is_error
        for message in conversation.history
        for result in message.tool_results
    )


async def _eval_max_token_recovery(work_dir: str) -> None:
    client = _ScriptedClient(
        [
            [TextDelta("partial"), StreamEnd("max_tokens")],
            [TextDelta("resumed"), StreamEnd("end_turn")],
        ]
    )
    agent = Agent(client, ToolRegistry(), "openai", work_dir=work_dir)
    conversation = ConversationManager()
    conversation.add_user_message("long response")
    async for _ in agent.run(conversation):
        pass
    assert client.calls == 2
    assert client.max_output_tokens == 64_000
    assert conversation.history[-1].content == "resumed"


async def run_builtin_evals() -> EvalReport:
    cases = [
        ("text_completion", _eval_text_completion),
        ("tool_round_trip", _eval_tool_round_trip),
        ("permission_denial", _eval_permission_denial),
        ("max_token_recovery", _eval_max_token_recovery),
    ]
    results: list[EvalResult] = []
    with TemporaryDirectory(prefix="codetrail-eval-") as directory:
        for name, case in cases:
            started = time.monotonic()
            try:
                await case(str(Path(directory) / name))
                passed, details = True, "invariants satisfied"
            except Exception as exc:
                passed, details = False, f"{type(exc).__name__}: {exc}"
            results.append(
                EvalResult(
                    name=name,
                    passed=passed,
                    details=details,
                    duration_ms=round((time.monotonic() - started) * 1000, 3),
                )
            )
    return EvalReport(results)


def render_eval_report(report: EvalReport) -> str:
    lines = ["CodeTrail offline evals", ""]
    for result in report.results:
        status = "PASS" if result.passed else "FAIL"
        lines.append(
            f"[{status}] {result.name}: {result.details} ({result.duration_ms:.2f} ms)"
        )
    lines.extend(
        ["", f"Result: {report.passed} passed, {report.failed} failed"]
    )
    return "\n".join(lines)
