"""重复工具调用检测（loop guard）与主 Agent 轮数上限。"""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel
from test_agent import MockLLMClient

from codetrail.agent import (
    Agent,
    ErrorEvent,
    LoopComplete,
    ToolResultEvent,
    inherit_runtime_policies,
)
from codetrail.config import AgentLoopConfig, ConfigError, load_config
from codetrail.conversation import ConversationManager
from codetrail.loop_guard import (
    LoopDetector,
    LoopGuardConfig,
    call_signature,
    normalize_output,
)
from codetrail.retry import RetryPolicy
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    MAX_OUTPUT_CHARS,
    StreamEnd,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolResult,
)

# ---------------------------------------------------------------------------
# LoopDetector 单元测试
# ---------------------------------------------------------------------------


def _actions(det: LoopDetector, calls) -> list[str]:
    return [det.observe(*c).action for c in calls]


def test_identical_call_and_result_warns_then_stops():
    det = LoopDetector(LoopGuardConfig(warn_after=3, stop_after=5))
    call = ("Grep", {"pattern": "foo"}, "no matches", False)
    verdicts = [det.observe(*call) for _ in range(5)]
    assert [v.action for v in verdicts] == ["ok", "ok", "warn", "warn", "stop"]
    assert "第 3 次用相同参数调用 Grep 且结果相同" in verdicts[2].note
    assert "再原样重复 2 次" in verdicts[2].note
    assert "本轮已被自动终止" in verdicts[4].note
    assert verdicts[4].count == 5 and det.stopped


def test_same_command_with_changing_output_is_not_a_loop():
    """改代码-跑测试：命令相同但输出不同，是正常迭代。"""
    det = LoopDetector()
    calls = [("Bash", {"command": "pytest -q"}, f"{n} failed", True) for n in (5, 3, 1)]
    calls.append(("Bash", {"command": "pytest -q"}, "all passed", False))
    assert _actions(det, calls) == ["ok", "ok", "ok", "ok"]


def test_failing_call_retried_unchanged_warns_on_second_try():
    det = LoopDetector(LoopGuardConfig(fail_warn_after=2))
    call = ("ReadFile", {"file_path": "/nope.py"}, "Error: file not found", True)
    first, second = det.observe(*call), det.observe(*call)
    assert first.action == "ok"
    assert second.action == "warn"
    assert "失败的 ReadFile 调用已经第 2 次原样重试" in second.note


def test_window_limits_how_far_back_repeats_count():
    det = LoopDetector(LoopGuardConfig(window=4, warn_after=3))
    same = ("Glob", {"pattern": "*.py"}, "a.py", False)
    seq = [same, ("ReadFile", {"file_path": "a"}, "x", False),
           ("ReadFile", {"file_path": "b"}, "y", False),
           ("ReadFile", {"file_path": "c"}, "z", False),
           same, same]
    # 第 1 次已滑出 4 格窗口，最后一次只数到 2
    assert _actions(det, seq) == ["ok"] * 6


def test_argument_normalization():
    assert call_signature("Bash", {"command": "ls", "timeout": None}) == call_signature(
        "Bash", {"command": "ls"}
    )
    assert call_signature("Grep", {"a": 1, "b": 2}) == call_signature("Grep", {"b": 2, "a": 1})
    assert call_signature("Grep", {"pattern": "x"}) != call_signature("Glob", {"pattern": "x"})
    # 字符串逐字比较：缩进修改是真实的不同参数
    assert call_signature("EditFile", {"s": "  a"}) != call_signature("EditFile", {"s": "    a"})
    assert call_signature("Bash", {"command": "ls "}) != call_signature("Bash", {"command": "ls"})


def test_output_normalization_masks_run_noise():
    a = normalize_output("1 failed in 0.53s at 2026-11-29 10:00:01 obj 0x7f12ab34cd")
    b = normalize_output("1 failed in 1.20s at 2026-11-29 10:05:09 obj 0x7f99ee00aa")
    assert a == b
    assert normalize_output("1 failed") != normalize_output("2 failed")


def test_disabled_detector_never_fires():
    det = LoopDetector(LoopGuardConfig(enabled=False))
    call = ("Grep", {"pattern": "foo"}, "same", True)
    assert _actions(det, [call] * 10) == ["ok"] * 10


def test_stop_zero_means_soft_only():
    det = LoopDetector(LoopGuardConfig(stop_after=0))
    call = ("Grep", {"pattern": "foo"}, "same", False)
    acts = _actions(det, [call] * 8)
    assert "stop" not in acts and acts[2:] == ["warn"] * 6


# ---------------------------------------------------------------------------
# Agent 集成：脚本化假模型
# ---------------------------------------------------------------------------


class _P(BaseModel):
    query: str = ""


class _EchoTool(Tool):
    name = "Lookup"
    description = "returns a fixed answer"
    category = "read"
    params_model = _P

    def __init__(self, output: str = "nothing found", is_error: bool = False) -> None:
        self._output = output
        self._is_error = is_error
        self.calls = 0

    async def execute(self, params: BaseModel) -> ToolResult:
        self.calls += 1
        return ToolResult(output=self._output, is_error=self._is_error)


def _same_call_turns(n: int, args: dict | None = None) -> list:
    args = args if args is not None else {"query": "x"}
    return [
        [TextDelta(f"try {i}"), ToolCallComplete(f"t{i}", "Lookup", args), StreamEnd("tool_use", 1, 1)]
        for i in range(n)
    ]


def _assert_paired(conv: ConversationManager) -> None:
    use_ids = [u.tool_use_id for m in conv.history for u in (m.tool_uses or [])]
    result_ids = [r.tool_use_id for m in conv.history for r in (m.tool_results or [])]
    assert use_ids == result_ids


async def _run(agent: Agent, prompt: str = "go") -> tuple[list, ConversationManager]:
    conv = ConversationManager()
    conv.add_user_message(prompt)
    events = [e async for e in agent.run(conv)]
    return events, conv


@pytest.fixture(autouse=True)
def _chdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.asyncio
async def test_agent_injects_note_then_hard_stops(tmp_path: Path):
    client = MockLLMClient(_same_call_turns(8))
    tool = _EchoTool()
    registry = ToolRegistry()
    registry.register(tool)
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path))

    events, conv = await _run(agent)

    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert len(results) == 5 and tool.calls == 5
    assert client._call_index == 5  # 第 5 次之后不再请求模型
    assert "[loop-guard]" not in results[1].output
    assert "第 3 次用相同参数调用 Lookup" in results[2].output
    assert "本轮已被自动终止" in results[4].output

    errors = [e for e in events if isinstance(e, ErrorEvent)]
    assert len(errors) == 1 and "loop guard" in errors[0].message
    assert not any(isinstance(e, LoopComplete) for e in events)
    assert agent.termination_reason == "loop_guard"

    # 提示写进对应 tool_result 的内容，没有新增消息，配对完整
    blocks = [b for m in conv.history for b in (m.tool_results or [])]
    assert blocks[2].content.startswith("nothing found\n\n[loop-guard]")
    assert blocks[0].content == "nothing found"
    assert not any("[loop-guard]" in (m.content or "") for m in conv.history)
    _assert_paired(conv)


@pytest.mark.asyncio
async def test_agent_failing_call_gets_note_on_second_retry(tmp_path: Path):
    client = MockLLMClient(_same_call_turns(2) + [[TextDelta("giving up"), StreamEnd("end_turn", 1, 1)]])
    registry = ToolRegistry()
    registry.register(_EchoTool(output="Error: permission denied", is_error=True))
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path))

    events, conv = await _run(agent)
    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert "[loop-guard]" not in results[0].output
    assert "原样重试" in results[1].output and results[1].is_error
    assert agent.termination_reason == "completed"
    _assert_paired(conv)


@pytest.mark.asyncio
async def test_note_survives_spill_of_large_result(tmp_path: Path):
    big = "x" * (MAX_OUTPUT_CHARS + 500)
    client = MockLLMClient(_same_call_turns(3) + [[TextDelta("ok"), StreamEnd("end_turn", 1, 1)]])
    registry = ToolRegistry()
    registry.register(_EchoTool(output=big))
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path))
    _events, conv = await _run(agent)
    blocks = [b for m in conv.history for b in (m.tool_results or [])]
    assert len(blocks[2].content) < len(big)  # 已溢写成预览
    assert "[loop-guard]" in blocks[2].content


@pytest.mark.asyncio
async def test_detector_resets_between_user_messages(tmp_path: Path):
    """一次 run 对应一条用户消息；用户说“再试一次”不该继承上一轮的计数。"""
    turns = _same_call_turns(2) + [[TextDelta("done"), StreamEnd("end_turn", 1, 1)]]
    client = MockLLMClient(turns + turns)
    registry = ToolRegistry()
    registry.register(_EchoTool())
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path))
    conv = ConversationManager()
    for prompt in ("first", "again"):
        conv.add_user_message(prompt)
        events = [e async for e in agent.run(conv)]
        assert not any("[loop-guard]" in e.output for e in events if isinstance(e, ToolResultEvent))


@pytest.mark.asyncio
async def test_loop_guard_can_be_disabled(tmp_path: Path):
    client = MockLLMClient(_same_call_turns(6) + [[TextDelta("done"), StreamEnd("end_turn", 1, 1)]])
    registry = ToolRegistry()
    registry.register(_EchoTool())
    agent = Agent(
        client, registry, "anthropic", work_dir=str(tmp_path),
        loop_guard=LoopGuardConfig(enabled=False),
    )
    events, _ = await _run(agent)
    assert len([e for e in events if isinstance(e, ToolResultEvent)]) == 6
    assert agent.termination_reason == "completed"


@pytest.mark.asyncio
async def test_max_turns_cap_stops_with_reason(tmp_path: Path):
    # 每轮参数都不同，循环检测不会触发，只有轮数上限能停下来
    turns = [
        [ToolCallComplete(f"t{i}", "Lookup", {"query": str(i)}), StreamEnd("tool_use", 1, 1)]
        for i in range(10)
    ]
    client = MockLLMClient(turns)
    registry = ToolRegistry()
    registry.register(_EchoTool())
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path), max_iterations=3)
    events, conv = await _run(agent)
    errors = [e for e in events if isinstance(e, ErrorEvent)]
    assert len(errors) == 1 and "maximum iterations (3)" in errors[0].message
    assert agent.termination_reason == "max_turns"
    assert client._call_index == 3
    _assert_paired(conv)


# ---------------------------------------------------------------------------
# 配置与继承
# ---------------------------------------------------------------------------

_BASE = "providers:\n  - name: t\n    protocol: openai\n    base_url: http://x\n    model: m\n"


def test_agent_loop_defaults(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text(_BASE, encoding="utf-8")
    cfg = load_config(p).agent_loop
    assert cfg == AgentLoopConfig()
    assert cfg.max_turns == 100
    guard = cfg.to_loop_guard()
    assert (guard.enabled, guard.window, guard.warn_after, guard.fail_warn_after, guard.stop_after) == (
        True, 20, 3, 2, 5,
    )


def test_agent_loop_override_and_validation(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text(_BASE + "agent_loop:\n  max_turns: 0\n  loop_stop_after: 0\n", encoding="utf-8")
    cfg = load_config(p).agent_loop
    assert cfg.max_turns == 0 and cfg.loop_stop_after == 0 and cfg.loop_warn_after == 3

    for bad in (
        "  max_turns: -1\n",
        "  loop_warn_after: 1\n",
        "  loop_stop_after: 3\n",          # 不大于 warn_after
        "  loop_window: 4\n",             # stop_after=5 超过窗口
        "  loop_detection: yes-please\n",
        "  unknown: 1\n",
    ):
        p.write_text(_BASE + "agent_loop:\n" + bad, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(p)


def test_layered_config_merges_agent_loop(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    (home / ".codetrail").mkdir(parents=True)
    (proj / ".codetrail").mkdir(parents=True)
    (home / ".codetrail" / "config.yaml").write_text(
        _BASE + "agent_loop:\n  max_turns: 40\n", encoding="utf-8"
    )
    (proj / ".codetrail" / "config.yaml").write_text(
        "agent_loop:\n  loop_stop_after: 8\n", encoding="utf-8"
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.chdir(proj)
    cfg = load_config().agent_loop
    assert (cfg.max_turns, cfg.loop_stop_after, cfg.loop_warn_after) == (40, 8, 3)


def test_subagents_inherit_loop_guard_and_retry_policy():
    class _Parent:
        loop_guard = LoopGuardConfig(stop_after=9)
        retry_policy = RetryPolicy(max_retries=1)

    class _Child:
        loop_guard = LoopGuardConfig()
        retry_policy = RetryPolicy()

    child = _Child()
    inherit_runtime_policies(child, _Parent())
    assert child.loop_guard.stop_after == 9 and child.retry_policy.max_retries == 1

    class _Weird:  # 测试替身的父 Agent：属性类型不对时不覆盖
        loop_guard = object()

    child2 = _Child()
    inherit_runtime_policies(child2, _Weird())
    assert child2.loop_guard == LoopGuardConfig()
