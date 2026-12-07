"""Skill inline 正文要真正到达模型请求，且只出现一次。

斜杠命令 /name args 走 SkillExecutor.execute_inline：以前正文只存进
agent.active_skills，而环境上下文从不渲染它；用户消息只带 args，模型请求里
看不到 SOP 正文（除非恰好触发压缩，从 RecoveryState 补回来）。
"""
from __future__ import annotations

from typing import Any, AsyncIterator
from unittest.mock import MagicMock

import pytest

from codetrail.agent import Agent
from codetrail.client import LLMClient
from codetrail.commands.handlers.skill_register import register_skill_commands
from codetrail.commands.registry import CommandContext, CommandRegistry
from codetrail.context.manager import build_recovery_attachment
from codetrail.conversation import ConversationManager
from codetrail.skills.executor import SkillExecutor
from codetrail.skills.parser import SkillDef
from codetrail.tools import ToolRegistry
from codetrail.tools.base import StreamEnd, StreamEvent, TextDelta, ToolCallComplete

SOP = "SOP-MARKER: always run the linter before committing."


class CapturingClient(LLMClient):
    """记录每次模型请求时对话里的全部文本，按脚本回放响应。"""

    def __init__(self, responses: list[list[StreamEvent]] | None = None) -> None:
        self.requests: list[str] = []
        self._responses = list(responses or [])

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        parts = [system]
        for m in conversation.history:
            parts.append(m.content or "")
            for tr in m.tool_results or []:
                parts.append(str(tr.content))
        self.requests.append("\n".join(parts))
        events = self._responses.pop(0) if self._responses else [
            TextDelta("ok"), StreamEnd("end_turn", 1, 1),
        ]
        for e in events:
            yield e


class _UI:
    def __init__(self, conv: ConversationManager) -> None:
        self.conv = conv
        self.sent: list[str] = []
        self.messages: list[str] = []

    def add_system_message(self, text: str) -> None:
        self.messages.append(text)

    def send_user_message(self, text: str) -> None:
        # 与 TUI/remote 一致：触发文本作为一条用户消息进入对话
        self.sent.append(text)
        self.conv.add_user_message(text)

    def set_plan_mode(self, enabled: bool) -> None:
        pass

    def get_token_count(self) -> tuple[int, int]:
        return 0, 0

    def refresh_status(self) -> None:
        pass


def _loader(skill: SkillDef) -> MagicMock:
    loader = MagicMock()
    loader.get_catalog.return_value = [(skill.name, skill.description)]
    loader.get.side_effect = lambda n: skill if n == skill.name else None
    return loader


@pytest.mark.asyncio
async def test_slash_inline_skill_body_reaches_model_exactly_once(tmp_path) -> None:
    client = CapturingClient()
    agent = Agent(client, ToolRegistry(), "anthropic", work_dir=str(tmp_path))
    conv = ConversationManager()
    skill = SkillDef(name="lintfirst", description="Lint first", prompt_body=SOP)
    loader = _loader(skill)
    executor = SkillExecutor(agent=agent, client=client, protocol="anthropic")

    registry = CommandRegistry()
    register_skill_commands(registry, loader, executor)
    cmd = registry.find("lintfirst")
    assert cmd is not None

    ui = _UI(conv)
    ctx = CommandContext(
        args="fix the parser", agent=agent, conversation=conv, session=None,
        session_manager=None, memory_manager=None, ui=ui,
        config={"skill_loader": loader, "skill_executor": executor},
    )
    await cmd.handler(ctx)
    assert ui.sent == ["fix the parser"]

    [e async for e in agent.run(conv)]
    assert len(client.requests) == 1
    assert client.requests[0].count("SOP-MARKER") == 1

    # 下一条用户消息不会再注入一遍
    conv.add_user_message("next")
    [e async for e in agent.run(conv)]
    assert client.requests[1].count("SOP-MARKER") == 1

    # /clear 清掉待注入队列：已激活但尚未发出的 skill 不会在清屏后冒出来
    executor.execute_inline(skill, "")
    agent.clear_active_skills()
    conv2 = ConversationManager()
    conv2.add_user_message("fresh")
    [e async for e in agent.run(conv2)]
    assert "SOP-MARKER" not in client.requests[2]


@pytest.mark.asyncio
async def test_load_skill_inline_is_recorded_for_compaction_recovery(tmp_path) -> None:
    from codetrail.tools.load_skill import LoadSkill

    client = CapturingClient([
        [ToolCallComplete("t1", "LoadSkill", {"name": "lintfirst"}), StreamEnd("tool_use", 1, 1)],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    registry = ToolRegistry()
    tool = LoadSkill()
    registry.register(tool)
    agent = Agent(client, registry, "anthropic", work_dir=str(tmp_path))
    skill = SkillDef(name="lintfirst", description="Lint first", prompt_body=SOP)
    tool.set_loader(_loader(skill))
    tool.set_agent(agent)

    conv = ConversationManager()
    conv.add_user_message("go")
    [e async for e in agent.run(conv)]

    # 工具结果里出现一次，第二次请求能看到
    assert client.requests[1].count("SOP-MARKER") == 1
    # 压缩后的恢复附件里也带上它，和斜杠命令加载的 skill 一致
    attachment = build_recovery_attachment(agent.recovery_state, None)
    assert "lintfirst" in attachment and "SOP-MARKER" in attachment
