from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from codetrail.agent import Agent

log = logging.getLogger(__name__)


@dataclass
class ProgressInfo:
    tool_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    last_activity: str = ""


@dataclass
class BackgroundTask:
    id: str
    name: str
    agent: Agent
    task: str
    status: str = "running"
    result: str = ""
    start_time: float = field(default_factory=time.monotonic)
    end_time: float | None = None
    cancel: Callable[[], bool] | None = None
    progress: ProgressInfo = field(default_factory=ProgressInfo)


# 同时存活的后台 Agent 上限（agent_loop.max_background_agents）。每个后台 Agent
# 都是一条独立的模型调用链：并发数直接乘到 token 花费、provider 限流（429）
# 和本机进程/文件句柄上，而且模型一次扇出十几个后台任务时用户很难跟踪。
DEFAULT_MAX_BACKGROUND_AGENTS = 4


class BackgroundLimitError(RuntimeError):
    """后台 Agent 数已达上限，本次没有启动。"""


class TaskManager:


    def __init__(self, max_running: int = DEFAULT_MAX_BACKGROUND_AGENTS) -> None:
        self._tasks: dict[str, BackgroundTask] = {}
        self._notify_queue: asyncio.Queue[str] = asyncio.Queue()
        self._async_tasks: dict[str, asyncio.Task[None]] = {}
        # <=0 表示不限
        self.max_running = max_running

    def running_count(self) -> int:
        """仍存活的后台协程数。

        数协程而不是 status=="running"：进程内队友交完第一轮后 status 记为
        completed，但还会在邮箱上空等新任务（最长约 60 秒），醒来就会再调模型，
        所以它仍占一个名额。
        """
        return sum(1 for t in self._async_tasks.values() if not t.done())

    def limit_message(self) -> str | None:
        """已达上限时返回给模型看的说明，否则 None。"""
        if self.max_running <= 0:
            return None
        running = self.running_count()
        if running < self.max_running:
            return None
        return (
            f"Background agent limit reached: {running}/{self.max_running} background "
            "agents are already running (config: agent_loop.max_background_agents). "
            "This agent was NOT started. Wait for a running task's <task-notification> "
            "before launching another, stop a teammate you no longer need with TaskStop, "
            "or run the work in the foreground (run_in_background: false) if it does not "
            "need to run in parallel."
        )

    def get_async_task(self, task_id: str) -> asyncio.Task[None] | None:
        return self._async_tasks.get(task_id)


    def launch(
        self,
        agent: Agent,
        task: str,
        name: str = "",
        fork_conversation: Any = None,
    ) -> str:
        # 超限直接拒绝而不是排队：排队时调用方已经拿到“已启动”的回执，
        # 模型会去等一个其实没在跑的任务；拒绝则让模型当场知道并自己决定
        # 是等通知、停掉旧的，还是改成前台执行。调用方应在产生副作用
        # （建 worktree、登记队员）之前先查 limit_message()，这里是兜底。
        limit = self.limit_message()
        if limit is not None:
            raise BackgroundLimitError(limit)
        task_id = uuid.uuid4().hex[:8]
        bg = BackgroundTask(
            id=task_id,
            name=name or task_id,
            agent=agent,
            task=task,
        )
        self._tasks[task_id] = bg

        async_task = asyncio.create_task(
            self._run_background(task_id, fork_conversation)
        )
        self._async_tasks[task_id] = async_task

        bg.cancel = async_task.cancel
        return task_id


    async def _run_background(
        self, task_id: str, fork_conversation: Any = None
    ) -> None:
        bg = self._tasks.get(task_id)
        if bg is None:
            return

        try:
            if fork_conversation is not None:
                result = await bg.agent.run_to_completion("", fork_conversation)
            else:
                result = await bg.agent.run_to_completion(bg.task)
            bg.result = result
            bg.status = "completed"

            if bg.agent.team_name and bg.agent._team_manager:
                mailbox = bg.agent._team_manager.get_mailbox(bg.agent.team_name)
                if mailbox:
                    from codetrail.teams.mailbox import create_message
                    msg = create_message(
                        from_agent=bg.name,
                        text=f"[idle] {bg.name} (reason: available)",
                    )
                    mailbox.write("lead", msg)

                    for _ in range(60):
                        await asyncio.sleep(1)
                        msgs = mailbox.consume(bg.agent.agent_id)
                        if not msgs:
                            continue
                        prompt = "\n\n".join(
                            f"[Message from {m.from_agent}] {m.text}" for m in msgs
                        )
                        result = await bg.agent.run_to_completion(prompt)
                        bg.result = result
                        msg = create_message(
                            from_agent=bg.name,
                            text=f"[idle] {bg.name} (reason: available)",
                        )
                        mailbox.write("lead", msg)

        except asyncio.CancelledError:
            bg.status = "cancelled"
            bg.result = "Task was cancelled"
        except Exception as e:
            log.error("Background task %s failed: %s", task_id, e)
            bg.status = "failed"
            bg.result = f"Error: {e}"
        finally:
            bg.end_time = time.monotonic()
            bg.progress.input_tokens = bg.agent.total_input_tokens
            bg.progress.output_tokens = bg.agent.total_output_tokens
            self._async_tasks.pop(task_id, None)
            await self._notify_queue.put(task_id)


    def adopt_running(
        self,
        agent: Agent,
        task_description: str,
        partial_result: str = "",
        name: str = "",
    ) -> str:
        task_id = uuid.uuid4().hex[:8]
        bg = BackgroundTask(
            id=task_id,
            name=name or task_id,
            agent=agent,
            task=task_description,
            result=partial_result,
        )
        self._tasks[task_id] = bg

        async_task = asyncio.create_task(self._continue_background(task_id))
        self._async_tasks[task_id] = async_task
        bg.cancel = async_task.cancel
        return task_id


    async def _continue_background(self, task_id: str) -> None:
        bg = self._tasks.get(task_id)
        if bg is None:
            return

        try:
            result = await bg.agent.run_to_completion(bg.task)
            bg.result = (bg.result + "\n" + result).strip() if bg.result else result
            bg.status = "completed"
        except asyncio.CancelledError:
            bg.status = "cancelled"
        except Exception as e:
            log.error("Background task %s failed: %s", task_id, e)
            bg.status = "failed"
            bg.result = f"Error: {e}"
        finally:
            bg.end_time = time.monotonic()
            bg.progress.input_tokens = bg.agent.total_input_tokens
            bg.progress.output_tokens = bg.agent.total_output_tokens
            self._async_tasks.pop(task_id, None)
            await self._notify_queue.put(task_id)

    def get(self, task_id: str) -> BackgroundTask | None:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[BackgroundTask]:
        return list(self._tasks.values())

    def cancel(self, task_id: str) -> bool:
        bg = self._tasks.get(task_id)
        if bg is None or bg.status != "running":
            return False
        async_task = self._async_tasks.get(task_id)
        if async_task and not async_task.done():
            async_task.cancel()
            return True
        return False

    def poll_completed(self) -> list[BackgroundTask]:
        completed: list[BackgroundTask] = []
        while not self._notify_queue.empty():
            try:
                task_id = self._notify_queue.get_nowait()
                bg = self._tasks.get(task_id)
                if bg is not None:
                    completed.append(bg)
            except asyncio.QueueEmpty:
                break
        return completed
