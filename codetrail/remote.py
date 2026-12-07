
"""
Remote Control 服务器：通过 WebSocket 桥接 Agent 事件和 Web UI。

使用 websockets 库提供 HTTP（静态 HTML）+ WebSocket 服务，
让用户在浏览器中与 CodeTrail Agent 交互。
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import websockets
from websockets.asyncio.server import ServerConnection
from websockets.http11 import Request, Response

from codetrail.agent import (
    Agent,
    CompactNotification,
    ErrorEvent,
    HookEvent,
    LoopComplete,
    PermissionRequest,
    PermissionResponse,
    RetryEvent,
    StreamText,
    ThinkingText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
)
from codetrail.client import create_client
from codetrail.commands import CommandContext, CommandRegistry, CommandType
from codetrail.commands.handlers import register_all_commands
from codetrail.commands.parser import parse_command
from codetrail.config import (
    AgentLoopConfig,
    MCPServerConfig,
    ModelRetryConfig,
    ProviderConfig,
)
from codetrail.conversation import ConversationManager
from codetrail.hooks import HookEngine
from codetrail.mcp import MCPManager
from codetrail.memory import MemoryManager, load_instructions
from codetrail.memory.session import (
    Session,
    SessionJournal,
    SessionManager,
    make_compact_boundary,
)
from codetrail.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from codetrail.skills.loader import SkillLoader
from codetrail.tools import ToolRegistry, create_default_registry
from codetrail.tools.impl.tool_search import ToolSearchTool
from codetrail.tools.load_skill import LoadSkill
from codetrail.web_content import INDEX_HTML

log = logging.getLogger(__name__)


def _config_section(config: object | None, name: str, default_cls: type) -> Any:
    section = getattr(config, name, None)
    return section if isinstance(section, default_cls) else default_cls()


class RemoteServer:
    """Remote Control 核心：桥接 Agent 事件和 WebSocket 客户端。"""

    def __init__(
        self,
        providers: list[ProviderConfig],
        mcp_servers: list[MCPServerConfig] | None = None,
        hook_engine: HookEngine | None = None,
        permission_mode: PermissionMode = PermissionMode.DEFAULT,
        addr: str = "127.0.0.1",
        port: int = 18888,
        access_token: str | None = None,
        config: object | None = None,
    ) -> None:
        self._config = config
        self.providers = providers
        self._mcp_server_configs = mcp_servers or []
        self.hook_engine = hook_engine
        self.permission_mode = permission_mode
        self.addr = addr
        self.port = port
        self.access_token = (
            access_token
            or os.environ.get("CODETRAIL_REMOTE_TOKEN")
            or secrets.token_urlsafe(32)
        )

        # WebSocket 连接池（支持多客户端广播）
        self._connections: set[ServerConnection] = set()

        # Agent 相关状态
        self.agent: Agent | None = None
        self.conversation: ConversationManager | None = None
        self.registry: ToolRegistry | None = None
        self.session_id: str = ""
        self._streaming = False
        self._active_run_task: asyncio.Task[None] | None = None
        self._session_journal: SessionJournal | None = None

        # 权限请求的 pending 队列：id -> Future
        self._pending_perms: dict[str, asyncio.Future[PermissionResponse]] = {}

        # 命令注册表
        self.command_registry = CommandRegistry()
        register_all_commands(self.command_registry)

        # MCP 相关
        self.mcp_manager: MCPManager | None = None
        self._mcp_instructions: str = ""

        # Skill 加载器
        self.skill_loader: SkillLoader | None = None

        # Memory / Session
        self.memory_manager: MemoryManager | None = None
        self.session_manager: SessionManager | None = None
        self.session: Session | None = None

    # ------------------------------------------------------------------
    # 启动入口
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """启动 HTTP + WebSocket 服务器。"""
        # 初始化 Agent
        self._init_agent()

        # 初始化 MCP（如果有配置）
        await self._init_mcp()

        display_host = self.addr
        # This only normalizes a display URL; the actual bind happens below
        # with the explicitly configured ``self.addr``.
        if display_host in {"0.0.0.0", "::", "[::]"}:  # nosec B104
            display_host = "localhost"
        elif ":" in display_host and not display_host.startswith("["):
            display_host = f"[{display_host}]"
        query = urlencode({"token": self.access_token})
        print(f"\n  Remote UI: http://{display_host}:{self.port}/?{query}\n")

        # websockets 的 serve 支持 process_request 回调来处理普通 HTTP
        try:
            async with websockets.serve(
                self._ws_handler,
                self.addr,
                self.port,
                process_request=self._process_http_request,
                max_size=4 * 1024 * 1024,  # 4MB 消息上限
            ):
                # 服务器启动后永久阻塞
                await asyncio.Future()
        finally:
            task = self._active_run_task
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if self.mcp_manager is not None:
                await self.mcp_manager.shutdown()
            if self.session is not None:
                self.session.close()

    # ------------------------------------------------------------------
    # HTTP 请求处理（为 / 路径提供前端 HTML）
    # ------------------------------------------------------------------

    def _process_http_request(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        """拦截 HTTP 请求，对 / 路径返回 HTML 页面。
        返回 None 表示继续走 WebSocket 升级流程。
        """
        parsed = urlsplit(request.path)
        if parsed.path == "/":
            if not self._is_authorized_path(request.path):
                return self._unauthorized_response()
            return Response(
                200,
                "OK",
                websockets.Headers({"Content-Type": "text/html; charset=utf-8"}),
                INDEX_HTML.encode("utf-8"),
            )
        if parsed.path != "/ws":
            return Response(404, "Not Found", websockets.Headers(), b"404 Not Found")
        if not self._is_authorized_path(request.path):
            return self._unauthorized_response()
        # /ws path with a valid token: continue the WebSocket upgrade.
        return None

    def _is_authorized_path(self, path: str) -> bool:
        """Validate the per-process token supplied in the query string."""
        supplied = parse_qs(urlsplit(path).query).get("token", [""])[0]
        return bool(supplied) and hmac.compare_digest(supplied, self.access_token)

    @staticmethod
    def _unauthorized_response() -> Response:
        return Response(
            401,
            "Unauthorized",
            websockets.Headers({"Content-Type": "text/plain; charset=utf-8"}),
            b"401 Unauthorized",
        )

    # ------------------------------------------------------------------
    # WebSocket 连接处理
    # ------------------------------------------------------------------

    async def _ws_handler(self, websocket: ServerConnection) -> None:
        """处理单个 WebSocket 连接的全生命周期。"""
        self._connections.add(websocket)
        try:
            # 连接建立时推送会话信息
            await self._broadcast({
                "type": "connected",
                "data": {
                    "session": self.session_id,
                    "cwd": os.getcwd(),
                },
            })

            # 推送命令列表
            await self._broadcast({
                "type": "commands",
                "data": self._build_command_list(),
            })

            # 消息循环
            async for raw in websocket:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                msg_type = msg.get("type", "")
                data = msg.get("data", {})

                if msg_type == "user_message":
                    content = data.get("content", "").strip()
                    if content:
                        if not self._start_user_message(content):
                            await self._broadcast({
                                "type": "error",
                                "data": {
                                    "message": "An agent run is already in progress."
                                },
                            })

                elif msg_type == "permission_response":
                    self._handle_permission_response(data)

                elif msg_type == "cancel":
                    self._cancel_active_run()

                elif msg_type == "ping":
                    # 应用层保活
                    await self._broadcast({"type": "pong", "data": None})

        except websockets.ConnectionClosed:
            pass
        finally:
            self._connections.discard(websocket)

    # ------------------------------------------------------------------
    # Agent 初始化（复刻 TUI 的 _select_provider 流程）
    # ------------------------------------------------------------------

    def _init_agent(self) -> None:
        """初始化 Agent 及相关子系统。"""
        provider = self.providers[0]
        work_dir = os.getcwd()
        home = Path.home()

        # 权限系统
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(work_dir),
            rule_engine=RuleEngine(
                user_rules_path=home / ".codetrail" / "permissions.yaml",
                project_rules_path=Path(work_dir) / ".codetrail" / "permissions.yaml",
                local_rules_path=Path(work_dir) / ".codetrail" / "permissions.local.yaml",
            ),
            mode=self.permission_mode,
        )

        # 加载自定义指令和记忆
        instructions = load_instructions(work_dir)
        self.memory_manager = MemoryManager(work_dir)
        self.session_manager = SessionManager(work_dir)
        self.session = self.session_manager.create()
        self.session_id = self.session.session_id

        # 创建 LLM 客户端
        client = create_client(provider)

        # 工具注册表
        self.registry = create_default_registry()
        self.registry.register(ToolSearchTool(self.registry, protocol=provider.protocol))

        # Skill 加载
        self.skill_loader = SkillLoader(work_dir)
        self.skill_loader.load_all()
        load_skill_tool = LoadSkill()
        self.registry.register(load_skill_tool)

        # 创建 Agent
        run_cfg = getattr(self._config, "run_logging", None)
        run_recorder = None
        if run_cfg is not None and run_cfg.enabled:
            from codetrail.runlog import RunRecorder

            run_recorder = RunRecorder(
                work_dir,
                directory=run_cfg.directory,
                retain_days=run_cfg.retain_days,
            )
        loop_cfg = _config_section(self._config, "agent_loop", AgentLoopConfig)
        self.agent = Agent(
            client=client,
            registry=self.registry,
            protocol=provider.protocol,
            work_dir=work_dir,
            permission_checker=checker,
            context_window=provider.get_context_window(),
            instructions_content=instructions,
            memory_manager=self.memory_manager,
            hook_engine=self.hook_engine,
            run_recorder=run_recorder,
            retry_policy=_config_section(self._config, "model_retry", ModelRetryConfig).to_policy(),
            max_iterations=loop_cfg.max_turns,
            loop_guard=loop_cfg.to_loop_guard(),
            max_parallel_tools=loop_cfg.max_parallel_tools,
        )
        self.agent.session_id = self.session_id

        # 团队工具在 remote 模式下同样可用，Lead 能在浏览器会话里组建团队把活派出去
        from codetrail.agents.loader import AgentLoader
        from codetrail.agents.task_manager import TaskManager
        from codetrail.agents.trace import TraceManager
        from codetrail.config import WorktreeConfig
        from codetrail.teams.manager import TeamManager
        from codetrail.tools.agent_tool import AgentTool
        from codetrail.tools.synthetic_output import SyntheticOutputTool
        from codetrail.tools.task_stop import TaskStopTool
        from codetrail.tools.team_create import TeamCreateTool
        from codetrail.tools.team_delete import TeamDeleteTool
        from codetrail.worktree import WorktreeManager

        cfg = self._config
        enable_fork = getattr(cfg, "enable_fork", False)
        enable_verification = getattr(cfg, "enable_verification_agent", False)
        enable_coordinator = getattr(cfg, "enable_coordinator_mode", False)
        wt_cfg = getattr(cfg, "worktree", None) or WorktreeConfig()

        wt_manager = WorktreeManager(
            repo_root=work_dir,
            symlink_directories=wt_cfg.symlink_directories,
        )
        trace_manager = TraceManager()
        self.task_manager = TaskManager(max_running=loop_cfg.max_background_agents)
        agent_loader = AgentLoader(work_dir, enable_verification=enable_verification)
        agent_loader.load_all()
        self.team_manager = TeamManager(
            worktree_manager=wt_manager, trace_manager=trace_manager
        )

        self.registry.register(AgentTool(
            agent_loader=agent_loader,
            task_manager=self.task_manager,
            trace_manager=trace_manager,
            parent_agent=self.agent,
            enable_fork=enable_fork,
            provider_config=provider,
            worktree_manager=wt_manager,
            team_manager=self.team_manager,
        ))
        self.registry.register(TeamCreateTool(
            team_manager=self.team_manager,
            parent_agent=self.agent,
            teammate_mode="in-process",
            is_interactive=False,
            enable_coordinator_mode=enable_coordinator,
        ))
        self.registry.register(TeamDeleteTool(
            team_manager=self.team_manager, parent_agent=self.agent
        ))
        self.registry.register(TaskStopTool(team_manager=self.team_manager))
        self.registry.register(SyntheticOutputTool())

        # 队员干完活的回传落在 lead 信箱里，每轮排空成 system-reminder 交给 Lead
        self.agent.notification_fn = self.team_manager.drain_lead_mailbox

        # 连接 Skill 到 Agent
        load_skill_tool.set_loader(self.skill_loader)
        load_skill_tool.set_agent(self.agent)

        catalog = self.skill_loader.get_catalog()
        if catalog:
            lines = ["You can use the following Skills:", ""]
            for name, desc in catalog:
                lines.append(f"- {name}: {desc}")
            lines.append("")
            lines.append("If the user's request matches a Skill, call LoadSkill to activate it.")
            self.agent.set_skill_catalog("\n".join(lines))

        # 初始化对话管理器
        self.conversation = ConversationManager()
        self._session_journal = SessionJournal(self.session, self.conversation)

        log.info("Agent initialized: session=%s, model=%s", self.session_id, provider.model)

    # ------------------------------------------------------------------
    # MCP 初始化
    # ------------------------------------------------------------------

    async def _init_mcp(self) -> None:
        """连接所有配置的 MCP 服务器，注册工具。"""
        if not self._mcp_server_configs or self.registry is None:
            return

        manager = MCPManager()
        manager.load_configs(self._mcp_server_configs)
        connect_result = await manager.register_all_tools(self.registry)
        self.mcp_manager = manager

        for err in connect_result.errors:
            log.warning("MCP error: %s", err)

        # 构建 MCP 指令（首次发送消息时注入 conversation）
        if connect_result.servers:
            parts = []
            for srv_info in connect_result.servers:
                section = f"## {srv_info.name}\n"
                if srv_info.instructions:
                    section += srv_info.instructions
                else:
                    from codetrail.mcp.tool_wrapper import mcp_tools_of

                    tool_names = [
                        t.name for t in mcp_tools_of(self.registry.list_tools(), srv_info.name)
                    ]
                    if tool_names:
                        section += "Available tools: " + ", ".join(tool_names)
                parts.append(section)
            self._mcp_instructions = (
                "# MCP Server Instructions\n\n"
                "The following MCP servers have provided instructions "
                "for how to use their tools and resources:\n\n"
                + "\n\n".join(parts)
            )

    # ------------------------------------------------------------------
    # 用户消息处理
    # ------------------------------------------------------------------

    def _start_user_message(self, content: str) -> bool:
        """Schedule exactly one active run and make cancellation immediate."""
        if self._active_run_task is not None and not self._active_run_task.done():
            return False
        task = asyncio.create_task(self._handle_user_message(content))
        self._active_run_task = task

        def clear_active(done: asyncio.Task[None]) -> None:
            if self._active_run_task is done:
                self._active_run_task = None
            if done.cancelled():
                self._streaming = False
                asyncio.create_task(self._broadcast({
                    "type": "error",
                    "data": {"message": "Operation cancelled"},
                }))
                return
            exc = done.exception()
            if exc is not None:
                log.error(
                    "Unhandled remote message task error",
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                self._streaming = False
                asyncio.create_task(self._broadcast({
                    "type": "error",
                    "data": {"message": f"Internal remote error: {exc}"},
                }))

        task.add_done_callback(clear_active)
        return True

    def _cancel_active_run(self) -> bool:
        task = self._active_run_task
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def _handle_user_message(self, content: str) -> None:
        """处理来自 Web UI 的用户消息或斜杠命令。"""
        if self._streaming:
            return

        # 斜杠命令
        if content.startswith("/"):
            await self._handle_slash_command(content)
            return

        # 普通消息 → 发给 Agent
        self._streaming = True
        start_time = time.monotonic()
        stream_buf = ""
        try:
            if self.conversation is None or self.agent is None:
                raise RuntimeError("Remote agent is not initialized")

            self.conversation.add_user_message(content)
            if self.session is not None:
                self.session.append(self.conversation.history[-1])
            if self._session_journal is not None:
                self._session_journal.mark_current(self.conversation)

            if self._mcp_instructions:
                self.conversation.add_system_reminder(self._mcp_instructions)
                self._mcp_instructions = ""

            async for event in self.agent.run(self.conversation):
                if isinstance(event, StreamText):
                    stream_buf += event.text
                    await self._broadcast({
                        "type": "stream_text",
                        "data": {"text": event.text},
                    })

                elif isinstance(event, ThinkingText):
                    await self._broadcast({
                        "type": "thinking_text",
                        "data": {"text": event.text},
                    })

                elif isinstance(event, ToolUseEvent):
                    await self._broadcast({
                        "type": "tool_use",
                        "data": {
                            "toolId": event.tool_id,
                            "toolName": event.tool_name,
                            "args": event.arguments,
                        },
                    })

                elif isinstance(event, ToolResultEvent):
                    # 如果之前有累积的流式文本，先结束它
                    if stream_buf:
                        await self._broadcast({
                            "type": "stream_end",
                            "data": {"text": stream_buf},
                        })
                        stream_buf = ""
                    await self._broadcast({
                        "type": "tool_result",
                        "data": {
                            "toolId": event.tool_id,
                            "toolName": event.tool_name,
                            "output": event.output,
                            "isError": event.is_error,
                            "elapsed": event.elapsed,
                        },
                    })

                elif isinstance(event, PermissionRequest):
                    # 生成唯一 ID，等待 Web 端回复
                    perm_id = f"perm_{time.time_ns()}"
                    self._pending_perms[perm_id] = event.future
                    await self._broadcast({
                        "type": "permission_request",
                        "data": {
                            "id": perm_id,
                            "toolName": event.tool_name,
                            "description": event.description,
                        },
                    })

                elif isinstance(event, TurnComplete):
                    if self._session_journal is not None:
                        self._session_journal.sync(self.conversation)
                    if stream_buf:
                        await self._broadcast({
                            "type": "stream_end",
                            "data": {"text": stream_buf},
                        })
                        stream_buf = ""
                    await self._broadcast({
                        "type": "turn_complete",
                        "data": {"turn": event.turn},
                    })

                elif isinstance(event, LoopComplete):
                    if self._session_journal is not None:
                        self._session_journal.sync(self.conversation)
                    if self.session is not None:
                        self.session.update_total_tokens(
                            self.agent.total_input_tokens
                            + self.agent.total_output_tokens
                        )
                    if stream_buf:
                        await self._broadcast({
                            "type": "stream_end",
                            "data": {"text": stream_buf},
                        })
                        stream_buf = ""
                    elapsed = time.monotonic() - start_time
                    await self._broadcast({
                        "type": "loop_complete",
                        "data": {
                            "totalTurns": event.total_turns,
                            "elapsed": elapsed,
                        },
                    })

                elif isinstance(event, UsageEvent):
                    await self._broadcast({
                        "type": "usage",
                        "data": {
                            "inputTokens": event.input_tokens,
                            "outputTokens": event.output_tokens,
                        },
                    })

                elif isinstance(event, ErrorEvent):
                    await self._broadcast({
                        "type": "error",
                        "data": {"message": event.message},
                    })

                elif isinstance(event, CompactNotification):
                    if self.session is not None and event.boundary is not None:
                        self.session.append_record(
                            make_compact_boundary(
                                event.boundary.summary,
                                event.boundary.keep,
                            )
                        )
                    if self._session_journal is not None:
                        self._session_journal.mark_current(self.conversation)
                    await self._broadcast({
                        "type": "compact",
                        "data": {"message": event.message},
                    })

                elif isinstance(event, RetryEvent):
                    await self._broadcast({
                        "type": "retry",
                        "data": {
                            "reason": event.reason,
                            "waitMs": int(event.wait * 1000),
                        },
                    })

                elif isinstance(event, HookEvent):
                    status = "ok" if event.success else "error"
                    await self._broadcast({
                        "type": "system",
                        "data": {
                            "message": f"Hook [{event.hook_id}] {status}: {event.output}"
                        },
                    })

        except asyncio.CancelledError:
            await self._broadcast({
                "type": "error",
                "data": {"message": "Operation cancelled"},
            })
        except Exception as exc:
            log.exception("Agent run error")
            await self._broadcast({
                "type": "error",
                "data": {"message": str(exc)},
            })
        finally:
            # 取消或出错时也把本轮已进入历史的消息落盘，否则下一条消息的
            # mark_current 会把它们当成已写入而永久丢失。
            if self._session_journal is not None and self.conversation is not None:
                self._session_journal.sync(self.conversation)
            self._streaming = False
            for perm_id, future in list(self._pending_perms.items()):
                if future.done():
                    self._pending_perms.pop(perm_id, None)

    # ------------------------------------------------------------------
    # 斜杠命令处理
    # ------------------------------------------------------------------

    async def _handle_slash_command(self, input_text: str) -> None:
        """分发斜杠命令。"""
        name, args, is_command = parse_command(input_text)
        if not is_command or not name:
            return

        cmd = self.command_registry.find(name)
        if cmd is None:
            await self._broadcast({
                "type": "error",
                "data": {"message": f"Unknown command: /{name} — type /help to see available commands"},
            })
            await self._broadcast({"type": "command_done", "data": None})
            return

        # 需要参数但没给
        if not args and cmd.arg_prompt:
            await self._broadcast({
                "type": "system",
                "data": {"message": cmd.arg_prompt},
            })
            await self._broadcast({"type": "command_done", "data": None})
            return

        if cmd.type == CommandType.LOCAL:
            # 本地命令直接执行
            ctx = self._build_command_context(args)
            try:
                await cmd.handler(ctx)
            except Exception as exc:
                await self._broadcast({
                    "type": "error",
                    "data": {"message": f"Command error: {exc}"},
                })
            await self._broadcast({"type": "command_done", "data": None})

        elif cmd.type == CommandType.LOCAL_UI:
            # UI 命令需要特殊处理
            if name == "clear":
                if self.session is not None:
                    self.session.close()
                self.conversation = ConversationManager()
                if self.session_manager is not None:
                    self.session = self.session_manager.create()
                    self.session_id = self.session.session_id
                    if self.agent is not None:
                        self.agent.session_id = self.session_id
                self._session_journal = SessionJournal(
                    self.session, self.conversation
                )
                if self.agent is not None:
                    self.agent.clear_active_skills()
                await self._broadcast({"type": "clear", "data": None})

            elif name == "compact":
                await self._handle_compact()
                return

            else:
                await self._broadcast({
                    "type": "system",
                    "data": {"message": f"/{name} is not fully supported in remote mode."},
                })

            await self._broadcast({"type": "command_done", "data": None})

        elif cmd.type == CommandType.PROMPT:
            # Prompt 类命令：handler 返回 prompt 文本，注入给 agent
            ctx = self._build_command_context(args)
            try:
                await cmd.handler(ctx)
            except Exception as exc:
                await self._broadcast({
                    "type": "error",
                    "data": {"message": f"Command error: {exc}"},
                })
                await self._broadcast({"type": "command_done", "data": None})

    def _build_command_context(self, args: str) -> CommandContext:
        """构建命令上下文。"""
        return CommandContext(
            args=args,
            agent=self.agent,
            conversation=self.conversation,
            session=self.session,
            session_manager=self.session_manager,
            memory_manager=self.memory_manager,
            ui=self,  # type: ignore[arg-type]
            config={
                "registry": self.command_registry,
                "set_session": self._set_session,
                "set_conversation": self._set_conversation,
                "clear_chat": self._clear_chat,
                "render_restored": self._render_restored_messages,
                "skill_loader": self.skill_loader,
            },
        )

    def _set_session(self, session: Session) -> None:
        self.session = session
        self.session_id = session.session_id
        if self.agent is not None:
            self.agent.session_id = session.session_id
        if self.conversation is not None:
            self._session_journal = SessionJournal(session, self.conversation)

    def _set_conversation(self, conversation: ConversationManager) -> None:
        self.conversation = conversation
        self._session_journal = SessionJournal(self.session, conversation)

    def _clear_chat(self) -> None:
        asyncio.create_task(self._broadcast({"type": "clear", "data": None}))

    async def _render_restored_messages(self, messages: list[Any]) -> None:
        await self._broadcast({"type": "clear", "data": None})
        for message in messages:
            if message.tool_results or not message.content:
                continue
            event_type = (
                "replay_user" if message.role == "user" else "replay_assistant"
            )
            if message.role in {"user", "assistant"}:
                await self._broadcast({
                    "type": event_type,
                    "data": {"content": message.content},
                })

    async def _handle_compact(self) -> None:
        """处理 /compact 命令。"""
        if self.agent is None or self.conversation is None:
            await self._broadcast({
                "type": "error",
                "data": {"message": "Compact requires an active agent."},
            })
            await self._broadcast({"type": "command_done", "data": None})
            return

        await self._broadcast({
            "type": "system",
            "data": {"message": "Compacting conversation..."},
        })

        result = await self.agent.manual_compact(self.conversation)
        if isinstance(result, CompactNotification):
            await self._broadcast({
                "type": "system",
                "data": {"message": result.message},
            })
        elif isinstance(result, ErrorEvent):
            await self._broadcast({
                "type": "error",
                "data": {"message": result.message},
            })

        await self._broadcast({"type": "command_done", "data": None})

    # ------------------------------------------------------------------
    # UIController 协议实现（供命令系统回调）
    # ------------------------------------------------------------------

    def add_system_message(self, text: str) -> None:
        """同步接口 — 在事件循环中调度广播。"""
        asyncio.ensure_future(self._broadcast({
            "type": "system",
            "data": {"message": text},
        }))

    def send_user_message(self, text: str) -> None:
        """同步接口 — 注入用户消息并触发 agent。"""
        self._start_user_message(text)

    def set_plan_mode(self, enabled: bool) -> None:
        if self.agent is None:
            return
        if enabled:
            self.agent.set_permission_mode(PermissionMode.PLAN)
        else:
            self.agent.set_permission_mode(self.permission_mode)

    def get_token_count(self) -> tuple[int, int]:
        if self.agent:
            return self.agent.total_input_tokens, self.agent.total_output_tokens
        return 0, 0

    def refresh_status(self) -> None:
        pass  # Remote 模式不需要刷新 TUI 状态栏

    # ------------------------------------------------------------------
    # 权限响应处理
    # ------------------------------------------------------------------

    def _handle_permission_response(self, data: dict[str, Any]) -> None:
        """处理来自 Web UI 的权限回复。"""
        perm_id = data.get("id", "")
        response_str = data.get("response", "deny")

        future = self._pending_perms.pop(perm_id, None)
        if future is None or future.done():
            return

        # 映射字符串到枚举
        mapping = {
            "allow": PermissionResponse.ALLOW,
            "deny": PermissionResponse.DENY,
            "allowAlways": PermissionResponse.ALLOW_ALWAYS,
        }
        response = mapping.get(response_str, PermissionResponse.DENY)
        future.set_result(response)

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def _build_command_list(self) -> list[dict[str, str]]:
        """构建命令列表，推送给前端用于斜杠命令菜单。"""
        result = []
        for cmd in self.command_registry.list_commands():
            result.append({
                "name": cmd.name,
                "description": cmd.description,
            })
        return result

    async def _broadcast(self, msg: dict[str, Any]) -> None:
        """向所有已连接的 WebSocket 客户端广播消息。"""
        if not self._connections:
            return
        data = json.dumps(msg, ensure_ascii=False)
        # 复制集合避免迭代中修改
        closed = []
        for ws in list(self._connections):
            try:
                await ws.send(data)
            except websockets.ConnectionClosed:
                closed.append(ws)
            except Exception:
                closed.append(ws)
        for ws in closed:
            self._connections.discard(ws)
