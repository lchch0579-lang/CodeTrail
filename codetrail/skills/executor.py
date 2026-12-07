from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from codetrail.conversation import ConversationManager, Message
from codetrail.skills.parser import SkillDef, substitute_arguments

if TYPE_CHECKING:
    from codetrail.agent import Agent
    from codetrail.client import LLMClient

log = logging.getLogger(__name__)

FORK_RECENT_COUNT = 5


class SkillExecutor:


    def __init__(
        self,
        agent: Agent,
        client: LLMClient,
        protocol: str,
    ) -> None:
        self.agent = agent
        self.client = client
        self.protocol = protocol


    def execute_inline(self, skill: SkillDef, args: str) -> None:
        prompt = substitute_arguments(skill.prompt_body, args)
        self.agent.activate_skill(skill.name, prompt)
        # 正文必须进入对话：active_skills 不会被渲染进任何提示词
        self.agent.queue_skill_message(skill.name, prompt)
        if getattr(self.agent, "recovery_state", None) is not None:
            self.agent.recovery_state.record_skill_invocation(skill.name, prompt)


    async def execute_fork(
        self, skill: SkillDef, args: str
    ) -> str:
        prompt = substitute_arguments(skill.prompt_body, args)
        if getattr(self.agent, "recovery_state", None) is not None:
            self.agent.recovery_state.record_skill_invocation(
                skill.name, skill.prompt_body
            )

        fork_conv = ConversationManager()

        context_messages = self._build_fork_context(skill.context)
        for msg in context_messages:
            if msg.role == "user":
                fork_conv.add_user_message(msg.content)
            else:
                fork_conv.add_assistant_message(msg.content)

        fork_conv.add_user_message(prompt)

        from codetrail.agent import (
            Agent as AgentClass,
        )
        from codetrail.agent import (
            ErrorEvent,
            LoopComplete,
            PermissionRequest,
            PermissionResponse,
            StreamText,
            inherit_runtime_policies,
        )
        from codetrail.permissions.checker import PermissionChecker
        from codetrail.permissions.dangerous import DangerousCommandDetector
        from codetrail.permissions.modes import PermissionMode
        from codetrail.permissions.rules import RuleEngine
        from codetrail.permissions.sandbox import PathSandbox

        checker = self.agent.permission_checker
        if checker is None:
            checker = PermissionChecker(
                detector=DangerousCommandDetector(),
                sandbox=PathSandbox(self.agent.work_dir),
                rule_engine=RuleEngine(),
                mode=PermissionMode.DEFAULT,
            )

        fork_agent = AgentClass(
            client=self.client,
            registry=self.agent.registry,
            protocol=self.protocol,
            work_dir=self.agent.work_dir,
            max_iterations=self.agent.max_iterations,
            permission_checker=checker,
            context_window=self.agent.context_window,
            run_recorder=self.agent.run_recorder,
        )
        inherit_runtime_policies(fork_agent, self.agent)

        result_parts: list[str] = []
        async for event in fork_agent.run(fork_conv):
            if isinstance(event, StreamText):
                result_parts.append(event.text)
            elif isinstance(event, ErrorEvent):
                result_parts.append(f"\n[Error: {event.message}]")
            elif isinstance(event, PermissionRequest):
                response = (
                    PermissionResponse.ALLOW
                    if checker.mode == PermissionMode.BYPASS
                    else PermissionResponse.DENY
                )
                if not event.future.done():
                    event.future.set_result(response)
            elif isinstance(event, LoopComplete):
                break

        return "".join(result_parts)


    def _build_fork_context(self, mode: str) -> list[Message]:
        if mode == "none":
            return []

        conversation = getattr(self.agent, "_current_conversation", None)
        history = conversation.history if conversation is not None else []
        if not history:
            main_history = []
        else:
            main_history = history

        if mode == "recent":
            content_messages = [
                m for m in main_history
                if m.content and not m.tool_results
            ]
            return content_messages[-FORK_RECENT_COUNT:]

        if mode == "full":
            content_messages = [
                m for m in main_history
                if m.content and not m.tool_results
            ]
            if not content_messages:
                return []
            summary_parts = []
            for m in content_messages:
                prefix = "User" if m.role == "user" else "Assistant"
                text = m.content[:200]
                if len(m.content) > 200:
                    text += "..."
                summary_parts.append(f"{prefix}: {text}")
            summary = "## Previous conversation summary\n\n" + "\n\n".join(summary_parts)
            return [Message(role="user", content=summary)]

        return []
