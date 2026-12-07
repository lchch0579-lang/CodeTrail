from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Coroutine

from pydantic import ValidationError

from codetrail.client import LLMClient
from codetrail.context import (
    CompactBoundary,
    CompactCircuitBreaker,
    CompactEvent,
    RecoveryState,
    apply_tool_result_budget,
    auto_compact,
    ensure_session_dir,
    is_spill_readback,
)
from codetrail.conversation import ConversationManager, ToolResultBlock, ToolUseBlock
from codetrail.conversation import ThinkingBlock as ConvThinkingBlock
from codetrail.conversation_pairing import REJECTED_TOOL_RESULT
from codetrail.hooks import HookContext, HookEngine
from codetrail.loop_guard import LoopDetector, LoopGuardConfig, stop_message
from codetrail.memory.auto_memory import MemoryManager
from codetrail.permissions import (
    PermissionChecker,
    PermissionMode,
)
from codetrail.prompts import (
    build_environment_context,
    build_plan_mode_reminder,
    build_system_prompt,
)
from codetrail.retry import RetryNotice, RetryPolicy, stream_with_retry
from codetrail.secret_guard import redact as redact_secrets
from codetrail.tool_contract import (
    ContractEvent,
    ContractLayer,
    WorkspaceNamespace,
    grep_path_kind,
)
from codetrail.tools import ToolRegistry
from codetrail.tools.base import (
    MAX_OUTPUT_CHARS,
    StreamEnd,
    StreamEvent,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    Tool,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
    ToolResult,
)
from codetrail.tools.grep import GREP_ACCEPTS_FILE_PATH

if TYPE_CHECKING:
    from codetrail.runlog import RunRecorder

log = logging.getLogger(__name__)

MEMORY_EXTRACTION_INTERVAL = 1
MAX_TOKENS_CEILING = 64000
MAX_OUTPUT_TOKENS_RECOVERIES = 3


# ---------------------------------------------------------------------------
# AgentEvent 事件类型
# ---------------------------------------------------------------------------

@dataclass
class StreamText:
    text: str


@dataclass
class ThinkingText:
    text: str


@dataclass
class RetryEvent:
    reason: str
    wait: float = 0.0


@dataclass
class ToolUseEvent:
    tool_name: str
    tool_id: str
    arguments: dict[str, Any]


@dataclass
class ToolResultEvent:
    tool_id: str
    tool_name: str
    output: str
    is_error: bool
    elapsed: float


@dataclass
class TurnComplete:
    turn: int


@dataclass
class LoopComplete:
    total_turns: int


@dataclass
class UsageEvent:
    input_tokens: int
    output_tokens: int


@dataclass
class ErrorEvent:
    message: str


@dataclass
class CompactNotification:
    before_tokens: int
    message: str
    # 结构化 boundary（摘要 + 原文保留尾部），UI/session 层用它持久化 compact_boundary 记录。
    # 失败路径下为 None。
    boundary: "CompactBoundary | None" = None


@dataclass
class HookEvent:
    hook_id: str
    event: str
    output: str
    success: bool


class PermissionResponse(Enum):
    ALLOW = "allow"
    DENY = "deny"
    ALLOW_ALWAYS = "allow_always"


@dataclass
class PermissionRequest:
    tool_name: str
    description: str
    future: asyncio.Future[PermissionResponse]
    # True: the ask comes from an explicit ask rule or a high-risk command and
    # must not be auto-approved by a non-interactive loop (sub-agent in bypass).
    hard: bool = False


AgentEvent = (
    StreamText
    | ThinkingText
    | RetryEvent
    | ToolUseEvent
    | ToolResultEvent
    | TurnComplete
    | LoopComplete
    | UsageEvent
    | ErrorEvent
    | PermissionRequest
    | CompactNotification
    | HookEvent
    | ContractEvent
)


# ---------------------------------------------------------------------------
# LLM 响应收集器
# ---------------------------------------------------------------------------

@dataclass
class ThinkingBlock:
    thinking: str
    signature: str


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCallComplete] = field(default_factory=list)
    thinking_blocks: list[ThinkingBlock] = field(default_factory=list)
    stop_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_creation: int = 0


class StreamCollector:
    def __init__(self) -> None:
        self.response = LLMResponse()

    async def consume(
        self, stream: AsyncIterator[StreamEvent | RetryNotice]
    ) -> AsyncIterator[AgentEvent]:
        async for event in stream:
            if isinstance(event, RetryNotice):
                yield RetryEvent(
                    reason=(
                        f"model request failed ({event.error}); "
                        f"retry {event.retry_number}/{event.max_retries} "
                        f"in {event.wait:.1f}s"
                    ),
                    wait=event.wait,
                )
            elif isinstance(event, TextDelta):
                self.response.text += event.text
                yield StreamText(text=event.text)
            elif isinstance(event, ThinkingDelta):
                yield ThinkingText(text=event.text)
            elif isinstance(event, ThinkingComplete):
                self.response.thinking_blocks.append(
                    ThinkingBlock(thinking=event.thinking, signature=event.signature)
                )
            elif isinstance(event, ToolCallStart):
                pass
            elif isinstance(event, ToolCallDelta):
                pass
            elif isinstance(event, ToolCallComplete):
                self.response.tool_calls.append(event)
                yield ToolUseEvent(
                    tool_name=event.tool_name,
                    tool_id=event.tool_id,
                    arguments=event.arguments,
                )
            elif isinstance(event, StreamEnd):
                self.response.stop_reason = event.stop_reason
                self.response.input_tokens = event.input_tokens
                self.response.output_tokens = event.output_tokens
                self.response.cache_read = event.cache_read
                self.response.cache_creation = event.cache_creation


# ---------------------------------------------------------------------------
# tool 批量执行
# ---------------------------------------------------------------------------

@dataclass
class ToolBatch:
    concurrent: bool
    calls: list[ToolCallComplete]


def partition_tool_calls(
    tool_calls: list[ToolCallComplete],
    registry: ToolRegistry,
) -> list[ToolBatch]:
    batches: list[ToolBatch] = []
    for tc in tool_calls:
        tool = registry.get(tc.tool_name)
        safe = tool is not None and tool.is_concurrency_safe and registry.is_enabled(tc.tool_name)

        if safe and batches and batches[-1].concurrent:
            batches[-1].calls.append(tc)
        else:
            batches.append(ToolBatch(concurrent=safe, calls=[tc]))
    return batches


# ---------------------------------------------------------------------------
# streaming 执行器 — 在 LLM streaming 期间启动 tool 执行
# ---------------------------------------------------------------------------

@dataclass
class _ToolExecResult:
    tool_id: str
    tool_name: str
    result: ToolResult
    elapsed: float


@dataclass
class _SubmittedTool:
    order: int
    tool_id: str
    tool_name: str
    task: asyncio.Task[_ToolExecResult]
    started: float


# 同一轮里并发执行的只读工具上限（agent_loop.max_parallel_tools）。
# 模型一次吐出几十个 Grep/ReadFile 时不加限制会同时打开几十个文件句柄、
# MCP 连接和线程，还会把下游限流打满；8 足以覆盖常见的扇出读取。
DEFAULT_MAX_PARALLEL_TOOLS = 8


class StreamingExecutor:
    def __init__(self, max_parallel: int = 0) -> None:
        self._tasks: list[_SubmittedTool] = []
        self._order = 0
        # <=0 表示不限；信号量只管“同时在跑几个”，提交顺序和结果顺序不受影响
        self._sem = asyncio.Semaphore(max_parallel) if max_parallel > 0 else None

    async def _bounded(
        self, coro: Coroutine[Any, Any, _ToolExecResult]
    ) -> _ToolExecResult:
        assert self._sem is not None
        try:
            async with self._sem:
                return await coro
        finally:
            # 还在排队就被取消：协程从未启动，关掉它免得 never-awaited 警告
            if inspect.getcoroutinestate(coro) == inspect.CORO_CREATED:
                coro.close()

    def submit(
        self,
        coro: Coroutine[Any, Any, _ToolExecResult],
        tool_id: str = "",
        tool_name: str = "",
    ) -> None:
        # 记下 tool_id / tool_name：任务若抛异常，结果里只剩异常对象，
        # 没有这份登记就无法把错误配回原调用，真实调用会被补成 INTERRUPTED，错误文本丢失。
        task = asyncio.create_task(
            self._bounded(coro) if self._sem is not None else coro
        )
        self._tasks.append(
            _SubmittedTool(self._order, tool_id, tool_name, task, time.monotonic())
        )
        self._order += 1

    async def collect_results(self) -> list[_ToolExecResult]:
        if not self._tasks:
            return []
        submitted = sorted(self._tasks, key=lambda s: s.order)
        results = await asyncio.gather(
            *(s.task for s in submitted), return_exceptions=True
        )
        out: list[_ToolExecResult] = []
        for sub, r in zip(submitted, results):
            # asyncio.CancelledError is a BaseException on supported Python
            # versions.  Treat it as a failed tool result instead of letting a
            # cancelled task leak into the successful-result path below.
            if isinstance(r, BaseException):
                detail = f"{type(r).__name__}: {r}" if str(r) else type(r).__name__
                out.append(_ToolExecResult(
                    tool_id=sub.tool_id,
                    tool_name=sub.tool_name,
                    result=ToolResult(output=f"Tool execution error: {detail}", is_error=True),
                    elapsed=time.monotonic() - sub.started,
                ))
            else:
                out.append(r)
        self._tasks.clear()
        return out

    async def cancel_pending(self) -> None:
        """Cancel and reap tool tasks when the owning LLM turn is abandoned."""
        if not self._tasks:
            return
        tasks = [s.task for s in self._tasks]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()


def _redact_result(result: ToolResult) -> ToolResult:
    """Mask known secret values (see codetrail.secret_guard) in a tool result."""
    redacted = redact_secrets(result.output)
    if redacted is result.output:
        return result
    return ToolResult(output=redacted, is_error=result.is_error)


def _with_note(text: str, note: str) -> str:
    return f"{text}\n\n{note}" if note else text


def inherit_runtime_policies(child: Any, parent: Any) -> None:
    """子 Agent / fork 沿用父 Agent 的模型重试策略和循环检测配置（来自用户配置）。

    轮数上限不在这里继承：子 Agent 的上限来自 Agent 定义的 maxTurns。
    """
    for attr, kind in (
        ("retry_policy", RetryPolicy),
        ("loop_guard", LoopGuardConfig),
        ("max_parallel_tools", int),
    ):
        value = getattr(parent, attr, None)
        if isinstance(value, kind) and not isinstance(value, bool):
            try:
                setattr(child, attr, value)
            except AttributeError:
                pass


# ---------------------------------------------------------------------------
# Agent 主循环
# ---------------------------------------------------------------------------

class Agent:
    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        protocol: str,
        work_dir: str = ".",
        max_iterations: int = 0,
        permission_checker: PermissionChecker | None = None,
        context_window: int = 200_000,
        instructions_content: str = "",
        memory_manager: MemoryManager | None = None,
        hook_engine: HookEngine | None = None,
        run_recorder: RunRecorder | None = None,
        retry_policy: RetryPolicy | None = None,
        loop_guard: LoopGuardConfig | None = None,
        tool_contract_hardening: bool = False,
        workspace_namespace: WorkspaceNamespace | None = None,
        max_parallel_tools: int = DEFAULT_MAX_PARALLEL_TOOLS,
    ) -> None:
        self.client = client
        # 一轮内并发执行的只读工具上限；0 表示不限（agent_loop.max_parallel_tools）
        self.max_parallel_tools = max_parallel_tools
        # 模型调用的唯一重试层（SDK 重试已关），只在流还没吐出任何事件时重试
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self.registry = registry
        self.protocol = protocol
        self.work_dir = work_dir
        # 每次 run()（即每条用户消息）最多跑多少轮模型调用；0 表示不限。
        # 构造器默认 0 保持向后兼容，CLI/TUI/remote 从 agent_loop.max_turns 传入（默认 100）。
        self.max_iterations = max_iterations
        # 重复工具调用检测：软提示 + 硬停止，见 codetrail/loop_guard.py
        self.loop_guard = loop_guard if loop_guard is not None else LoopGuardConfig()
        # 最近一次 run() 的结束原因：completed / max_turns / loop_guard / plan_exit；
        # 异常退出或被取消时保持为空
        self.termination_reason: str = ""
        self.permission_checker = permission_checker
        self.permission_mode: PermissionMode = (
            permission_checker.mode if permission_checker else PermissionMode.DEFAULT
        )
        self.context_window = context_window
        self.compact_breaker = CompactCircuitBreaker()
        # 保存重建工作上下文所需的快照，在 Layer 2 压缩对话后使用：
        # 最近的文件读取和 skill 调用。每次 ReadFile / skill 调用时记录，
        # auto_compact 触发阈值时消费。
        self.recovery_state: RecoveryState = RecoveryState()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.instructions_content = instructions_content
        self.memory_manager = memory_manager
        self.hook_engine = hook_engine
        self.run_recorder = run_recorder
        # Opt-in tool contract hardening (default off): see codetrail.tool_contract.
        self.tool_contract_hardening = tool_contract_hardening
        self.workspace_namespace = workspace_namespace or WorkspaceNamespace.local(work_dir)
        self._contract = ContractLayer(self.workspace_namespace, enabled=tool_contract_hardening)
        self._contract_events: dict[str, list[ContractEvent]] = {}
        self._contract_turn = 0
        self._loop_count = 0
        # 记忆提取合并策略：_extracting 期间触发新请求会标记 _pending_extraction，
        # _extracting: 标记是否有提取正在进行
        # _pending_extraction: 提取期间又触发了新请求，标记需要尾随提取
        self._extracting = False
        self._pending_extraction = False
        self._consolidator: MemoryConsolidator | None = None
        if memory_manager is not None:
            from codetrail.memory.consolidation import MemoryConsolidator
            self._consolidator = MemoryConsolidator(work_dir)
        self.session_id: str = ""
        self.active_skills: dict[str, str] = {}
        # 斜杠命令 /name 加载的 inline skill 正文：下一次 run() 开始时作为一条
        # 用户消息写进对话，恰好一次（LoadSkill 走工具结果，不经过这里）
        self._pending_skill_messages: list[tuple[str, str]] = []
        self._skill_catalog: str = ""
        self._agent_catalog: str = ""
        self._agent_catalog_list: list[tuple[str, str]] = []
        self.agent_id: str = uuid.uuid4().hex[:12]
        self.parent_id: str | None = None
        self.trace_id: str | None = None
        self.team_name: str = ""
        self._team_manager: Any = None
        # coordinator 模式的开关，由配置显式打开
        self.enable_coordinator_mode: bool = False
        self.notification_fn: Callable[[], list[str]] | None = None
        self.file_history: Any = None

        # 非阻塞 memory recall：prefetch task 与主 LLM 调用并行，工具执行后注入
        self.memory_recall_task: Any | None = None
        self._memory_recall_consumed: bool = False

    @property
    def session_dir(self) -> Path:
        # 溢写目录跟随当前会话 id（resume 换会话后自动指向新目录）
        return ensure_session_dir(self.work_dir, self.session_id)

    @property
    def _transcript_path(self) -> str:
        if self.session_id:
            return str(Path(self.work_dir) / ".codetrail" / "sessions" / f"{self.session_id}.jsonl")
        return ""

    @property
    def plan_mode(self) -> bool:
        return self.permission_mode == PermissionMode.PLAN


    @property
    def coordinator_mode(self) -> bool:
        """coordinator 模式是否生效，只看配置开关。

        不看团队是否存在：模式在会话中途切换会留下麻烦，已经发出去的调度指引
        留在对话历史里撤不回来，模型会照着过期的约束继续做事。
        配置说了算，从第一轮到最后一轮都是同一套规则。
        """
        return self.enable_coordinator_mode

    _plan_path_cache: Path | None = None

    def _get_plan_path(self) -> Path:
        if self._plan_path_cache is not None:
            return self._plan_path_cache
        import datetime
        import random
        _ADJECTIVES = ["bold", "bright", "calm", "cool", "deep", "fair", "fast", "fine",
                       "glad", "keen", "kind", "lean", "mild", "neat", "pure", "safe",
                       "slim", "soft", "tall", "warm", "wise", "grand", "swift", "vivid"]
        _NOUNS = ["sketch", "draft", "spark", "bloom", "trail", "ridge", "creek", "grove",
                  "cliff", "cloud", "field", "forge", "frost", "haven", "pearl", "stone",
                  "storm", "river", "tower", "delta", "flame", "orbit", "pulse", "shore"]
        plans_dir = Path(self.work_dir) / ".codetrail" / "plans"
        plans_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%m%d-%H%M")
        slug = f"{random.choice(_ADJECTIVES)}-{random.choice(_NOUNS)}-{ts}"
        self._plan_path_cache = plans_dir / f"{slug}.md"
        return self._plan_path_cache

    def set_permission_mode(self, mode: PermissionMode) -> None:
        if self.permission_checker:
            self.permission_checker.mode = mode
            # 子 Agent 的检查器受父 Agent 模式封顶，这里同步“生效后”的模式
            mode = self.permission_checker.mode
        self.permission_mode = mode

    def activate_skill(self, name: str, prompt_body: str) -> None:
        self.active_skills[name] = prompt_body

    def queue_skill_message(self, name: str, prompt_body: str) -> None:
        """Deliver an inline skill body to the model once, on the next run().

        active_skills is bookkeeping only (it is not rendered into any prompt),
        so a slash-loaded skill must be put into the conversation explicitly.
        """
        self._pending_skill_messages.append((name, prompt_body))

    def _flush_pending_skill_messages(self, conversation: ConversationManager) -> None:
        while self._pending_skill_messages:
            name, body = self._pending_skill_messages.pop(0)
            conversation.add_user_message(
                f"The user invoked the /{name} skill. Follow its instructions.\n\n"
                f"# Skill: {name}\n\n{body}"
            )

    def clear_active_skills(self) -> None:
        self.active_skills.clear()
        self._pending_skill_messages.clear()

    def set_skill_catalog(self, catalog: str) -> None:
        self._skill_catalog = catalog


    def set_agent_catalog(self, catalog: str, catalog_list: list[tuple[str, str]] | None = None) -> None:
        self._agent_catalog = catalog
        if catalog_list is not None:
            self._agent_catalog_list = catalog_list

    def _build_hook_context(self, event: str, **kwargs: Any) -> HookContext:
        tool_args = kwargs.get("tool_args", {})
        if not isinstance(tool_args, dict):
            tool_args = {}
        return HookContext(
            event_name=event,
            tool_name=str(kwargs.get("tool_name", "")),
            tool_args=tool_args,
            file_path=str(kwargs.get("file_path", "")),
            message=str(kwargs.get("message", "")),
            error=str(kwargs.get("error", "")),
            agent_runner=self._run_hook_agent,
        )

    async def _run_hook_agent(self, prompt: str) -> str:
        """Run a configured agent hook without recursively invoking hooks."""
        hook_agent = Agent(
            client=self.client,
            registry=self.registry,
            protocol=self.protocol,
            work_dir=self.work_dir,
            max_iterations=5,
            permission_checker=self.permission_checker,
            context_window=self.context_window,
            instructions_content=(
                "You are executing a CodeTrail lifecycle hook. Complete only the "
                "requested check and return a concise result."
            ),
            run_recorder=self.run_recorder,
            retry_policy=self.retry_policy,
            loop_guard=self.loop_guard,
        )
        hook_agent.parent_id = self.agent_id
        hook_agent.trace_id = self.trace_id or self.agent_id
        return await hook_agent.run_to_completion(prompt)

    def _infer_file_path(self, args: dict) -> str:
        return str(args.get("file_path", args.get("path", "")))

    def _drain_hook_events(self) -> list[HookEvent]:
        if not self.hook_engine:
            return []
        return [
            HookEvent(
                hook_id=n.hook_id,
                event=n.event,
                output=n.output,
                success=n.success,
            )
            for n in self.hook_engine.drain_notifications()
        ]

    async def run(
        self, conversation: ConversationManager
    ) -> AsyncIterator[AgentEvent]:
        """Run the event engine with a privacy-preserving local audit trace."""
        trace = None
        if self.run_recorder is not None:
            trace = self.run_recorder.start(
                agent_id=self.agent_id,
                session_id=self.session_id,
                protocol=self.protocol,
                parent_id=self.parent_id,
            )
        status = "incomplete"
        try:
            async for event in self._run_events(conversation):
                if trace is not None:
                    trace.record(event)
                if isinstance(event, LoopComplete):
                    status = "completed"
                yield event
        except (asyncio.CancelledError, GeneratorExit):
            status = "cancelled"
            raise
        except BaseException:
            status = "failed"
            raise
        finally:
            if trace is not None:
                trace.close(status)

    async def _run_events(
        self, conversation: ConversationManager
    ) -> AsyncIterator[AgentEvent]:
        self._current_conversation = conversation
        env_context = build_environment_context(
            self._visible_work_dir(), self.active_skills, self._skill_catalog, self._agent_catalog
        )
        conversation.inject_environment(env_context)

        memory_content = self.memory_manager.load() if self.memory_manager else ""
        conversation.inject_long_term_memory(self.instructions_content, memory_content)
        self._flush_pending_skill_messages(conversation)

        if self.hook_engine:
            ctx = self._build_hook_context("session_start")
            await self.hook_engine.run_hooks("session_start", ctx)
            for he in self._drain_hook_events():
                yield he

        iteration = 0
        max_tokens_escalated = False
        output_recoveries = 0
        self.termination_reason = ""
        # 每次 run 一个检测器：重复只在同一条用户消息驱动的循环内累计
        loop_detector = LoopDetector(self.loop_guard)
        loop_stop_message = ""

        while True:
            iteration += 1
            self._contract_turn = iteration

            if loop_stop_message:
                # 上一轮的结果（含终止提示）已经入历史，配对完整，这里只是不再发起请求
                self.termination_reason = "loop_guard"
                yield ErrorEvent(message=loop_stop_message)
                break

            if self.max_iterations > 0 and iteration > self.max_iterations:
                self.termination_reason = "max_turns"
                yield ErrorEvent(
                    message=(
                        f"Agent reached maximum iterations ({self.max_iterations}). "
                        "Send a new message to continue, or raise agent_loop.max_turns "
                        "in config (0 = unlimited)."
                    )
                )
                break

            if self.hook_engine:
                ctx = self._build_hook_context("turn_start")
                await self.hook_engine.run_hooks("turn_start", ctx)
                for he in self._drain_hook_events():
                    yield he

            self._consume_mailbox(conversation)
            if self.notification_fn:
                for note in self.notification_fn():
                    conversation.add_system_reminder(note)

            if self.hook_engine:
                ctx = self._build_hook_context("pre_send")
                await self.hook_engine.run_hooks("pre_send", ctx)
                for he in self._drain_hook_events():
                    yield he

            hook_prompts = (
                self.hook_engine.get_prompt_messages() if self.hook_engine else None
            )
            # build_system_prompt 会跑 git 子进程（有 TTL 缓存），放到线程里，
            # 不让它卡住事件循环（TUI 刷新、并行子 Agent、MCP 心跳都在这个循环上）。
            system = await asyncio.to_thread(
                build_system_prompt, hook_prompts=hook_prompts
            )

            if self.plan_mode:
                plan_path = str(self._get_plan_path())
                if self.permission_checker:
                    self.permission_checker.plan_file_path = plan_path
                plan_exists = self._get_plan_path().exists()
                plan_reminder = build_plan_mode_reminder(
                    plan_path, plan_exists, iteration
                )
                conversation.add_system_reminder(plan_reminder)

            # Coordinator 模式：工具集被收窄的同时注入调度指引。
            # 走 system-reminder 而不是替换系统提示词：长会话里开头那份约束会被淹没，
            # 每轮追加一次才拉得回来，而且 Lead 仍然需要身份、环境、项目指令和记忆这些基础段落。
            if self.coordinator_mode:
                from codetrail.teams.coordinator import get_coordinator_reminder

                conversation.add_system_reminder(
                    get_coordinator_reminder(
                        iteration,
                        agent_catalog=self._agent_catalog_list or None,
                    )
                )

            if self.hook_engine:
                for note in self.hook_engine.drain_notifications():
                    conversation.add_system_reminder(
                        f"Hook [{note.hook_id}] {note.event}: {note.output}"
                    )

            deferred_names = self.registry.get_deferred_tool_names()
            if deferred_names:
                conversation.add_system_reminder(
                    "The following deferred tools are available via ToolSearch. "
                    "Their schemas are NOT loaded - use ToolSearch with "
                    'query "select:<name>[,<name>...]" to load tool schemas before calling them:\n'
                    + "\n".join(deferred_names)
                )

            tools = self.registry.get_all_schemas(self.protocol)

            # Layer 2: 接近 context window 上限时自动 compact
            # Layer 1（工具结果预算）在结果入历史时已处理完，历史里的内容
            # 就是最终大小，直接用 conversation.history 估算
            compact_result = await auto_compact(
                conversation,
                self.client,
                self.context_window,
                self.session_dir,
                protocol=self.protocol,
                breaker=self.compact_breaker,
                recovery=self.recovery_state,
                tool_schemas=self.registry.get_all_schemas(self.protocol),
                transcript_path=self._transcript_path,
            )
            if isinstance(compact_result, CompactEvent):
                yield CompactNotification(
                    before_tokens=compact_result.before_tokens,
                    message=f"上下文已压缩（压缩前 {compact_result.before_tokens:,} tokens）",
                    boundary=compact_result.boundary,
                )
                conversation.inject_environment(env_context)
                mem = self.memory_manager.load() if self.memory_manager else ""
                conversation.inject_long_term_memory(
                    self.instructions_content, mem
                )
            elif isinstance(compact_result, str):
                yield ErrorEvent(message=compact_result)

            collector = StreamCollector()
            executor = StreamingExecutor(self.max_parallel_tools)
            sequential_tool_calls: list[ToolCallComplete] = []
            llm_stream = stream_with_retry(
                functools.partial(
                    self.client.stream, conversation, system=system, tools=tools
                ),
                self.retry_policy,
            )
            try:
                async for event in collector.consume(llm_stream):
                    # 只有明确声明并发安全的工具可以在模型仍在流式输出时
                    # 提前执行。有副作用的写入/命令工具必须等完整响应结束，
                    # 避免断流、取消或 max_tokens 后产生无法记账的副作用。
                    if isinstance(event, ToolUseEvent):
                        tc = collector.response.tool_calls[-1]
                        tool = self.registry.get(tc.tool_name)
                        needs_ask = False
                        if tool and self.permission_checker:
                            decision = self.permission_checker.check(tool, tc.arguments)
                            needs_ask = decision.effect == "ask"
                        can_stream = bool(
                            tool and tool.is_concurrency_safe and not needs_ask
                        )
                        if can_stream:
                            executor.submit(
                                self._execute_single_tool_direct(tc),
                                tool_id=tc.tool_id,
                                tool_name=tc.tool_name,
                            )
                        else:
                            sequential_tool_calls.append(tc)
                    yield event
            except BaseException:
                await executor.cancel_pending()
                raise

            response = collector.response

            if self.hook_engine:
                ctx = self._build_hook_context("post_receive", message=response.text)
                await self.hook_engine.run_hooks("post_receive", ctx)
                for he in self._drain_hook_events():
                    yield he

            self.total_input_tokens += response.input_tokens
            self.total_output_tokens += response.output_tokens
            yield UsageEvent(
                input_tokens=self.total_input_tokens,
                output_tokens=self.total_output_tokens,
            )

            conv_thinking = [
                ConvThinkingBlock(thinking=tb.thinking, signature=tb.signature)
                for tb in response.thinking_blocks
            ]

            if response.stop_reason == "max_tokens":
                # 这轮响应不会进入对话历史，不能让提前启动的任务脱离本轮
                # 生命周期继续运行。
                await executor.cancel_pending()
                if not max_tokens_escalated:
                    self.client.set_max_output_tokens(MAX_TOKENS_CEILING)
                    max_tokens_escalated = True
                    if response.text:
                        conversation.add_assistant_message(
                            response.text, thinking_blocks=conv_thinking
                        )
                        conversation.add_user_message(
                            "Output token limit hit. Resume directly from where you stopped. "
                            "Do not apologize or repeat previous content. Pick up mid-thought if needed."
                        )
                    yield RetryEvent(reason="max_tokens escalation")
                    continue
                elif output_recoveries < MAX_OUTPUT_TOKENS_RECOVERIES:
                    output_recoveries += 1
                    conversation.add_assistant_message(
                        response.text, thinking_blocks=conv_thinking
                    )
                    conversation.add_user_message(
                        "Output token limit hit. Resume directly from where you stopped. "
                        "Break remaining work into smaller pieces."
                    )
                    yield RetryEvent(
                        reason=f"max_tokens recovery {output_recoveries}/{MAX_OUTPUT_TOKENS_RECOVERIES}"
                    )
                    continue
            else:
                output_recoveries = 0

            if not response.tool_calls:
                conversation.add_assistant_message(
                    response.text, thinking_blocks=conv_thinking
                )
                self._loop_count += 1
                if (
                    self._loop_count % MEMORY_EXTRACTION_INTERVAL == 0
                    and self.memory_manager
                ):
                    asyncio.ensure_future(self._extract_memories(conversation))
                if self._consolidator is not None:
                    asyncio.ensure_future(
                        self._consolidator.maybe_run(self.client, conversation, self.protocol)
                    )
                if self.hook_engine:
                    ctx = self._build_hook_context("turn_end")
                    await self.hook_engine.run_hooks("turn_end", ctx)
                    ctx = self._build_hook_context("session_end")
                    await self.hook_engine.run_hooks("session_end", ctx)
                    for he in self._drain_hook_events():
                        yield he
                if self.file_history is not None:
                    summary = response.text[:60] + "..." if len(response.text) > 60 else response.text
                    self.file_history.make_snapshot(len(conversation.history), summary)
                self.termination_reason = "completed"
                yield LoopComplete(total_turns=iteration)
                break

            tool_uses = [
                ToolUseBlock(
                    tool_use_id=tc.tool_id,
                    tool_name=tc.tool_name,
                    arguments=tc.arguments,
                )
                for tc in response.tool_calls
            ]
            conversation.add_assistant_message(
                response.text, tool_uses, thinking_blocks=conv_thinking
            )
            # 在 assistant 回复加入历史后锚定实际用量：基线（input + cache + output）
            # 覆盖到当前位置，因此下一轮迭代顶部的 auto-compact 检查只需对
            # 接下来追加的 tool results 做字符估算。
            conversation.record_usage_anchor(
                response.input_tokens,
                response.output_tokens,
                response.cache_read,
                response.cache_creation,
            )

            # 溢写文件的回读结果豁免溢写：把模型刚读回来的内容再写盘换成
            # 预览，模型就永远看不到全文，还会在「读回、溢写」之间打转
            exempt_ids = {
                tc.tool_id
                for tc in response.tool_calls
                if is_spill_readback(tc.tool_name, tc.arguments, self.session_dir)
            }

            # 收集流式执行器中已提交的工具结果（工具在 LLM 流式输出期间已开始执行）
            tool_results: list[ToolResultBlock] = []
            # (tool_results 下标, 提示)：循环检测的提示在聚合预算之后才追加，
            # 免得提示跟着大结果一起被溢写成预览
            loop_notes: list[tuple[int, str]] = []
            args_by_id = {tc.tool_id: tc.arguments for tc in response.tool_calls}
            streaming_results = await executor.collect_results()

            for br in streaming_results:
                # 密钥脱敏放在一切下游之前：历史、会话 JSONL、溢写文件、UI/stream-json
                # 事件拿到的都是同一份已脱敏文本
                br.result = _redact_result(br.result)
                for contract_event in self._contract_events.pop(br.tool_id, []):
                    yield contract_event
                content = self._maybe_persist_or_truncate(
                    br.tool_id, br.result.output, exempt_ids
                )
                tool_results.append(
                    ToolResultBlock(
                        tool_use_id=br.tool_id,
                        content=content,
                        is_error=br.result.is_error,
                    )
                )
                verdict = loop_detector.observe(
                    br.tool_name, args_by_id.get(br.tool_id, {}),
                    br.result.output, br.result.is_error,
                )
                if verdict.note:
                    loop_notes.append((len(tool_results) - 1, verdict.note))
                if verdict.action == "stop" and not loop_stop_message:
                    loop_stop_message = stop_message(br.tool_name, verdict.count)
                yield ToolResultEvent(
                    tool_id=br.tool_id,
                    tool_name=br.tool_name,
                    output=_with_note(br.result.output, verdict.note),
                    is_error=br.result.is_error,
                    elapsed=br.elapsed,
                )
                for he in self._drain_hook_events():
                    yield he

            # 有副作用或需要交互式权限确认的工具，在流结束后顺序执行。
            for tc in sequential_tool_calls:
                result: ToolResult | None = None
                elapsed = 0.0

                async for item in self._execute_tool(tc):
                    if isinstance(item, PermissionRequest):
                        yield item
                    else:
                        result, elapsed = item

                if result is None:
                    result = ToolResult(output="Error: no result from tool", is_error=True)
                result = _redact_result(result)

                for contract_event in self._contract_events.pop(tc.tool_id, []):
                    yield contract_event
                content = self._maybe_persist_or_truncate(
                    tc.tool_id, result.output, exempt_ids
                )
                tool_results.append(
                    ToolResultBlock(
                        tool_use_id=tc.tool_id,
                        content=content,
                        is_error=result.is_error,
                    )
                )
                verdict = loop_detector.observe(
                    tc.tool_name, tc.arguments, result.output, result.is_error
                )
                if verdict.note:
                    loop_notes.append((len(tool_results) - 1, verdict.note))
                if verdict.action == "stop" and not loop_stop_message:
                    loop_stop_message = stop_message(tc.tool_name, verdict.count)
                yield ToolResultEvent(
                    tool_id=tc.tool_id,
                    tool_name=tc.tool_name,
                    output=_with_note(result.output, verdict.note),
                    is_error=result.is_error,
                    elapsed=elapsed,
                )
                for he in self._drain_hook_events():
                    yield he

            exit_plan_called = any(
                tc.tool_name == "ExitPlanMode" for tc in response.tool_calls
            )
            # 聚合预算：一轮并行工具的结果落在同一条消息里，单条阈值管不住
            # 合计超限的情况。进历史前把整批处理完，消息一出生就是终态
            apply_tool_result_budget(tool_results, self.session_dir, exempt_ids)
            if self.tool_contract_hardening:
                self._present_spill_pointers(tool_results)
            for idx, note in loop_notes:
                tool_results[idx].content = _with_note(tool_results[idx].content, note)
            conversation.add_tool_results_message(tool_results)

            # 非阻塞 memory recall：工具执行完后检查 prefetch 是否就绪
            if self.memory_recall_task and not self._memory_recall_consumed:
                if self.memory_recall_task.done():
                    try:
                        recall = self.memory_recall_task.result()
                        if recall:
                            conversation.add_system_reminder(recall)
                    except Exception:
                        pass
                    self._memory_recall_consumed = True

            if exit_plan_called:
                self.termination_reason = "plan_exit"
                yield TurnComplete(turn=iteration)
                yield LoopComplete(total_turns=iteration)
                break

            if self.hook_engine:
                ctx = self._build_hook_context("turn_end")
                await self.hook_engine.run_hooks("turn_end", ctx)
                for he in self._drain_hook_events():
                    yield he
            yield TurnComplete(turn=iteration)


    def _consume_mailbox(self, conversation: ConversationManager) -> None:
        if not self.team_name or not self._team_manager:
            return
        try:
            mailbox = self._team_manager.get_mailbox(self.team_name)
            if mailbox is None:
                return
            messages = mailbox.consume(self.agent_id)
            for msg in messages:
                prefix = f"[Message from {msg.from_agent}]"
                if msg.type != "text":
                    prefix = f"[{msg.type} from {msg.from_agent}]"
                content = f"{prefix} {msg.text}"
                conversation.add_user_message(content)
        except Exception as e:
            log.debug("Mailbox consumption failed: %s", e)

    def _build_permission_description(self, tc: ToolCallComplete) -> str:
        """为 HITL 权限确认生成人类可读的操作描述。"""
        return PermissionChecker.describe_tool_action(tc.tool_name, tc.arguments)

    async def _run_pre_tool_hooks(
        self, tc: ToolCallComplete
    ) -> ToolResult | None:
        if not self.hook_engine:
            return None
        hook_ctx = self._build_hook_context(
            "pre_tool_use",
            tool_name=tc.tool_name,
            tool_args=tc.arguments,
            file_path=self._infer_file_path(tc.arguments),
        )
        rejection = await self.hook_engine.run_pre_tool_hooks(hook_ctx)
        if rejection is None:
            return None
        return ToolResult(
            output=f"Hook rejected: {rejection.reason}",
            is_error=True,
        )

    async def _run_post_tool_hooks(
        self, tc: ToolCallComplete, result: ToolResult
    ) -> None:
        if not self.hook_engine:
            return
        hook_ctx = self._build_hook_context(
            "post_tool_use",
            tool_name=tc.tool_name,
            tool_args=tc.arguments,
            file_path=self._infer_file_path(tc.arguments),
            error=result.output if result.is_error else "",
        )
        await self.hook_engine.run_hooks("post_tool_use", hook_ctx)

    async def _execute_single_tool_direct(
        self, tc: ToolCallComplete
    ) -> _ToolExecResult:
        tool = self.registry.get(tc.tool_name)
        start = time.monotonic()

        if tool is None:
            # 工具名不存在只回一条错误结果，让模型自己换个工具重来，不打断循环。
            return _ToolExecResult(
                tool_id=tc.tool_id,
                tool_name=tc.tool_name,
                result=ToolResult(output=f"Error: unknown tool '{tc.tool_name}'", is_error=True),
                elapsed=time.monotonic() - start,
            )

        if not self.registry.is_enabled(tc.tool_name):
            return _ToolExecResult(
                tool_id=tc.tool_id,
                tool_name=tc.tool_name,
                result=ToolResult(output=f"Error: tool '{tc.tool_name}' is disabled", is_error=True),
                elapsed=time.monotonic() - start,
            )

        hook_rejection = await self._run_pre_tool_hooks(tc)
        if hook_rejection is not None:
            return _ToolExecResult(
                tool_id=tc.tool_id,
                tool_name=tc.tool_name,
                result=hook_rejection,
                elapsed=time.monotonic() - start,
            )

        if self.permission_checker:
            decision = self.permission_checker.check(tool, tc.arguments)
            if decision.effect == "deny":
                return _ToolExecResult(
                    tool_id=tc.tool_id,
                    tool_name=tc.tool_name,
                    result=ToolResult(output=f"Permission denied: {decision.reason}", is_error=True),
                    elapsed=time.monotonic() - start,
                )

        try:
            params = tool.params_model.model_validate(tc.arguments)
            result = await self._invoke_tool(tool, params, tc)
        except ValidationError as e:
            result = ToolResult(output=f"Parameter validation error: {e}", is_error=True)
        except Exception as e:
            result = ToolResult(output=f"Tool execution error: {e}", is_error=True)

        await self._run_post_tool_hooks(tc, result)
        self._snapshot_for_recovery(tc, result)

        return _ToolExecResult(
            tool_id=tc.tool_id,
            tool_name=tc.tool_name,
            result=result,
            elapsed=time.monotonic() - start,
        )


    async def _execute_batch_parallel(
        self, calls: list[ToolCallComplete]
    ) -> list[_ToolExecResult]:
        executor = StreamingExecutor(self.max_parallel_tools)
        for tc in calls:
            executor.submit(
                self._execute_single_tool_direct(tc),
                tool_id=tc.tool_id,
                tool_name=tc.tool_name,
            )
        return await executor.collect_results()

    async def _execute_tool(
        self, tc: ToolCallComplete
    ) -> AsyncIterator[tuple[ToolResult, float] | PermissionRequest]:
        tool = self.registry.get(tc.tool_name)
        start = time.monotonic()

        if tool is None:
            # 工具名不存在只回一条错误结果，让模型自己换个工具重来，不打断循环。
            result = ToolResult(
                output=f"Error: unknown tool '{tc.tool_name}'", is_error=True
            )
            elapsed = time.monotonic() - start
            yield result, elapsed
            return

        if not self.registry.is_enabled(tc.tool_name):
            result = ToolResult(
                output=f"Error: tool '{tc.tool_name}' is disabled in current mode",
                is_error=True,
            )
            elapsed = time.monotonic() - start
            yield result, elapsed
            return

        hook_rejection = await self._run_pre_tool_hooks(tc)
        if hook_rejection is not None:
            elapsed = time.monotonic() - start
            yield hook_rejection, elapsed
            return

        # 权限检查
        if self.permission_checker:
            decision = self.permission_checker.check(tool, tc.arguments)

            if decision.effect == "deny":
                result = ToolResult(
                    output=f"Permission denied: {decision.reason}",
                    is_error=True,
                )
                elapsed = time.monotonic() - start
                yield result, elapsed
                return

            if decision.effect == "ask":
                loop = asyncio.get_running_loop()
                future: asyncio.Future[PermissionResponse] = loop.create_future()
                desc = self._build_permission_description(tc)
                # 向调用方 yield 权限请求事件，由调用方处理
                yield PermissionRequest(
                    tool_name=tc.tool_name,
                    description=desc,
                    future=future,
                    hard=decision.hard,
                )
                response = await future

                if response == PermissionResponse.DENY:
                    result = ToolResult(
                        output=REJECTED_TOOL_RESULT,
                        is_error=True,
                    )
                    elapsed = time.monotonic() - start
                    yield result, elapsed
                    return

                if response == PermissionResponse.ALLOW_ALWAYS:
                    from codetrail.permissions.rules import (
                        Rule,
                        build_allow_always_patterns,
                        extract_content,
                    )
                    content = extract_content(tc.tool_name, tc.arguments)
                    # 持久化规则写入本地文件。模式经过 glob 转义、不再截断到 60 字符；
                    # 复合命令按子命令各存一条精确规则；含命令替换/重定向的命令
                    # 不持久化（本次放行而已），避免一条前缀规则放行任意拼接。
                    for pattern in build_allow_always_patterns(tc.tool_name, content):
                        rule = Rule(tool_name=tc.tool_name, pattern=pattern, effect="allow")
                        self.permission_checker.rule_engine.append_local_rule(rule)
                    # 同时加入会话级放行集合（精确匹配），本轮立即生效无需磁盘读取
                    self.permission_checker.add_session_allow(tc.tool_name, content)

        try:
            params = tool.params_model.model_validate(tc.arguments)
            result = await self._invoke_tool(tool, params, tc)
        except ValidationError as e:
            result = ToolResult(
                output=f"Parameter validation error: {e}", is_error=True
            )
        except Exception as e:
            result = ToolResult(
                output=f"Tool execution error: {e}", is_error=True
            )

        await self._run_post_tool_hooks(tc, result)
        self._snapshot_for_recovery(tc, result)

        elapsed = time.monotonic() - start
        yield result, elapsed

    def _visible_work_dir(self) -> str:
        if self.tool_contract_hardening:
            return self.workspace_namespace.model_visible_repo_root
        return self.work_dir

    def _present_spill_pointers(self, tool_results: list[ToolResultBlock]) -> None:
        # Only the Runtime-generated spill pointer line, never preview data.
        for block in tool_results:
            if isinstance(block.content, str) and block.content.startswith("<persisted-output>\n"):
                lines = block.content.split("\n")
                if len(lines) > 2:
                    lines[2] = self.workspace_namespace.runtime_text(lines[2])
                    block.content = "\n".join(lines)

    async def _invoke_tool(self, tool: Tool, params: Any, tc: ToolCallComplete) -> ToolResult:
        """Execute a tool; with tool_contract_hardening on, apply the contract layer.

        Runs after hooks and the permission check. Contract events are queued
        per tool_use_id and yielded next to the matching ToolResultEvent.
        """
        if not self.tool_contract_hardening:
            return await tool.execute(params)
        layer = self._contract
        turn = self._contract_turn
        original_args = params.model_dump()
        args, rejected, events = layer.prepare(tc.tool_name, original_args, tc.tool_id, turn)
        self._contract_events[tc.tool_id] = events
        if rejected is not None:
            return rejected
        if args != original_args and self.permission_checker:
            # Canonicalization must never bypass rules for the command actually run.
            decision = self.permission_checker.check(tool, args)
            if decision.effect != "allow":
                return ToolResult(
                    "Permission required for canonical command; resubmit using canonical workspace paths.",
                    True,
                )
        kind = None
        token = None
        if tc.tool_name == "Grep":
            ns = self.workspace_namespace
            container = ns.execution_mode == "container"
            kind = grep_path_kind(
                args.get("path", "."),
                ns.internal_repo_root,
                scoped=container,
                execution_root=ns.execution_repo_root if container else None,
            )
            token = GREP_ACCEPTS_FILE_PATH.set(True)
        try:
            result = await tool.execute(tool.params_model.model_validate(args))
        finally:
            if token is not None:
                GREP_ACCEPTS_FILE_PATH.reset(token)
        if kind == "file" and not result.is_error:
            events.append(layer.event(
                "GREP_FILE_PATH_ADAPTED", tc.tool_name, tc.tool_id, turn,
                "Grep file supplied to directory-only schema", "single-file search", path_kind="file",
            ))
        elif kind in ("missing", "unsupported"):
            events.append(layer.event(
                "GREP_PATH_KIND_ERROR", tc.tool_name, tc.tool_id, turn,
                "missing or unsupported path", "existing actionable error", path_kind=kind,
            ))
        result, extra = layer.finish(tc.tool_name, args, result, tc.tool_id, turn)
        events.extend(extra)
        return result

    def _snapshot_for_recovery(
        self, tc: ToolCallComplete, result: ToolResult
    ) -> None:
        """捕获 ReadFile 刚交给模型的内容，以便 Layer 2 压缩对话后
        auto_compact 能重新附加这些数据。每次 ReadFile 多一次磁盘读取，
        比从 tool 输出中反向解析行号要划算。
        """
        if result.is_error or tc.tool_name != "ReadFile":
            return
        path = tc.arguments.get("file_path") if isinstance(tc.arguments, dict) else None
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
        except OSError:
            return
        if self.tool_contract_hardening:
            path = self.workspace_namespace.runtime_text(path)
        # 压缩后会把这份快照重新塞回对话，同样要脱敏
        self.recovery_state.record_file_read(path, redact_secrets(content))

    async def _extract_memories(
        self, conversation: ConversationManager
    ) -> None:
        """触发记忆提取，合并策略见类内字段注释。

        当提取正在进行时，新的触发不会启动并发提取，而是标记 _pending_extraction。
        当前提取完成后检查该标志，如果有 pending 则立即执行一次尾随提取，
        防止多个触发器同时执行导致重复提取。
        """
        if not self.memory_manager:
            return

        # 合并策略：正在提取时暂存新请求，等当前提取完成后尾随执行
        if self._extracting:
            log.debug("[extractMemories] extraction in progress — stashing for trailing run")
            self._pending_extraction = True
            return

        self._extracting = True
        try:
            await self.memory_manager.extract(
                self.client, conversation, self.protocol
            )
        except Exception as e:
            log.debug("Memory extraction failed: %s", e)
        finally:
            self._extracting = False
            # 检查是否有尾随提取请求
            if self._pending_extraction:
                self._pending_extraction = False
                log.debug("[extractMemories] running trailing extraction for stashed context")
                # 递归调用自身处理尾随请求
                await self._extract_memories(conversation)

    async def manual_compact(
        self, conversation: ConversationManager
    ) -> CompactNotification | ErrorEvent:
        # auto_compact 会用摘要替换 conversation.history，所有 tool-result 内容
        # （原始或已替换的）都将被丢弃。这里跳过 apply_tool_result_budget —
        # 它在主循环中的唯一目的是为 LLM 调用生成 api_conv，而本路径不需要
        # 发起看到替换结果的 LLM 调用（auto_compact 内部的摘要调用操作的是原始对话）。
        result = await auto_compact(
            conversation,
            self.client,
            self.context_window,
            self.session_dir,
            protocol=self.protocol,
            manual=True,
            breaker=self.compact_breaker,
            recovery=self.recovery_state,
            tool_schemas=self.registry.get_all_schemas(self.protocol),
            transcript_path=self._transcript_path,
        )
        if isinstance(result, CompactEvent):
            env_context = build_environment_context(
            self._visible_work_dir(), self.active_skills, self._skill_catalog, self._agent_catalog
        )
            conversation.inject_environment(env_context)
            memory_content = self.memory_manager.load() if self.memory_manager else ""
            conversation.inject_long_term_memory(
                self.instructions_content, memory_content
            )
            return CompactNotification(
                before_tokens=result.before_tokens,
                message=f"上下文已压缩（压缩前 {result.before_tokens:,} tokens）",
                boundary=result.boundary,
            )
        return ErrorEvent(message=result or "压缩失败：对话历史为空或未达到压缩条件")

    async def run_to_completion(
        self,
        task: str,
        conversation: ConversationManager | None = None,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        """Run the same event engine used by TUI/CLI and return final text.

        Sub-agents and teammates used to have a second, gradually diverging Agent
        loop. Keeping this method as an adapter around :meth:`run` makes streaming,
        hooks, permissions, deferred tools, compaction and cancellation share one
        implementation across every entry point.
        """
        if conversation is None:
            conversation = ConversationManager()
        if task:
            conversation.add_user_message(task)

        current_text: list[str] = []
        last_turn_text = ""

        async for event in self.run(conversation):
            if isinstance(event, StreamText):
                current_text.append(event.text)
                if event_callback:
                    event_callback(
                        {"type": "stream_text", "text": "".join(current_text)}
                    )

            elif isinstance(event, ThinkingText):
                if event_callback:
                    event_callback({"type": "thinking", "text": event.text})

            elif isinstance(event, ToolUseEvent):
                if event_callback:
                    event_callback({
                        "type": "tool_use",
                        "toolName": event.tool_name,
                        "toolId": event.tool_id,
                        "args": event.arguments,
                    })

            elif isinstance(event, ToolResultEvent):
                if event_callback:
                    event_callback({
                        "type": "tool_result",
                        "toolName": event.tool_name,
                        "toolId": event.tool_id,
                        "output": event.output,
                        "isError": event.is_error,
                    })

            elif isinstance(event, PermissionRequest):
                # 非交互调用没有可展示的确认框。只有显式 BYPASS 模式可以
                # 自动批准；其他模式统一拒绝 ASK 请求。模式取检查器的“生效”
                # 模式（子 Agent 受父 Agent 封顶）；来自 ask 规则或高风险命令的
                # 硬询问（hard）即使在 BYPASS 下也只能拒绝。
                effective_mode = (
                    self.permission_checker.mode
                    if self.permission_checker
                    else self.permission_mode
                )
                response = (
                    PermissionResponse.ALLOW
                    if effective_mode == PermissionMode.BYPASS and not event.hard
                    else PermissionResponse.DENY
                )
                if not event.future.done():
                    event.future.set_result(response)

            elif isinstance(event, UsageEvent):
                if event_callback:
                    event_callback({
                        "type": "usage",
                        "usage": {
                            "inputTokens": event.input_tokens,
                            "outputTokens": event.output_tokens,
                        },
                    })

            elif isinstance(event, TurnComplete):
                last_turn_text = "".join(current_text)
                current_text.clear()
                if event_callback:
                    event_callback({"type": "turn_complete", "turn": event.turn})

            elif isinstance(event, RetryEvent):
                if event_callback:
                    event_callback({
                        "type": "retry",
                        "reason": event.reason,
                        "wait": event.wait,
                    })

            elif isinstance(event, ErrorEvent):
                if event_callback:
                    event_callback({"type": "error", "message": event.message})

            elif isinstance(event, LoopComplete):
                if event_callback:
                    event_callback({
                        "type": "loop_complete",
                        "totalTurns": event.total_turns,
                    })
                break

        return "".join(current_text) or last_turn_text

    def _maybe_persist_or_truncate(
        self, tool_use_id: str, text: str, exempt_ids: set[str] | None = None
    ) -> str:
        from codetrail.context.manager import (
            make_persisted_preview,
            persist_tool_result,
        )

        # 超过阈值的输出持久化到磁盘，对话里只保留预览和文件路径。
        # 溢写文件的回读结果豁免；写盘失败会原样保留，同一块磁盘
        # 聚合预算也不必再试，所以两种结果都标记豁免
        if exempt_ids is not None and tool_use_id in exempt_ids:
            return text
        if len(text) > MAX_OUTPUT_CHARS:
            try:
                fp = persist_tool_result(tool_use_id, text, self.session_dir)
            except OSError:
                if exempt_ids is not None:
                    exempt_ids.add(tool_use_id)
                return text
            if exempt_ids is not None:
                exempt_ids.add(tool_use_id)
            if self.tool_contract_hardening:
                fp = Path(self.workspace_namespace.runtime_text(str(fp)))
            return make_persisted_preview(text, fp)
        return text
