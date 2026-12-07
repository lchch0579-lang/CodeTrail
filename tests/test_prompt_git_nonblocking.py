"""系统提示词里的 git 探测不阻塞事件循环，且按 TTL 缓存；提示词内容不变。"""
from __future__ import annotations

import asyncio
import subprocess
import time

import pytest
from test_agent import MockLLMClient

import codetrail.prompts as prompts
from codetrail.agent import Agent
from codetrail.conversation import ConversationManager
from codetrail.tools import ToolRegistry
from codetrail.tools.base import StreamEnd, TextDelta


@pytest.fixture(autouse=True)
def _fresh_cache():
    prompts.clear_git_info_cache()
    yield
    prompts.clear_git_info_cache()


def _git(*args: str, cwd) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_environment_section_matches_direct_git(tmp_path):
    _git("init", "-q", "-b", "feature-x", cwd=tmp_path)
    _git("-c", "user.email=a@b", "-c", "user.name=t", "commit", "-q",
         "--allow-empty", "-m", "init", cwd=tmp_path)
    section = prompts.environment_section(str(tmp_path)).content
    assert " - Is Git repo: True" in section
    assert " - Git branch: feature-x" in section

    sub = tmp_path / "sub"
    sub.mkdir()
    # 子目录是另一个缓存键，结果仍与直接调用 git 一致
    assert prompts.get_git_info(str(sub)) == (True, "feature-x")


def test_git_info_is_cached_within_ttl(monkeypatch, tmp_path):
    calls: list[list[str]] = []

    class _Out:
        returncode = 0

        def __init__(self, stdout: str) -> None:
            self.stdout = stdout

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return _Out("true\n" if "--is-inside-work-tree" in cmd else "main\n")

    monkeypatch.setattr(prompts.subprocess, "run", fake_run)

    first = prompts.detect_environment(str(tmp_path))
    second = prompts.detect_environment(str(tmp_path))
    assert (first.is_git_repo, first.git_branch) == (True, "main")
    assert (second.is_git_repo, second.git_branch) == (True, "main")
    assert len(calls) == 2  # 两次构建只跑了一轮 git（两条命令）

    assert prompts.get_git_info(str(tmp_path), ttl=0) == (True, "main")
    assert len(calls) == 4  # TTL 过期后重新探测


@pytest.mark.asyncio
async def test_agent_prompt_build_does_not_block_event_loop(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def slow_probe(work_dir: str):
        time.sleep(0.4)  # 模拟很慢的 git（大仓库 / 网络盘）
        return True, "main"

    monkeypatch.setattr(prompts, "_probe_git", slow_probe)

    client = MockLLMClient([[TextDelta("hi"), StreamEnd("end_turn", 1, 1)]])
    agent = Agent(client, ToolRegistry(), "anthropic", work_dir=str(tmp_path))
    conv = ConversationManager()
    conv.add_user_message("hello")

    ticks: list[float] = []
    stop = asyncio.Event()

    async def ticker():
        while not stop.is_set():
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    tick_task = asyncio.create_task(ticker())
    events = [e async for e in agent.run(conv)]
    stop.set()
    await tick_task

    assert any(getattr(e, "text", "") == "hi" for e in events)
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    # 阻塞实现会让 ticker 卡住约 0.4s；放到线程后事件循环保持流转
    assert len(ticks) > 10
    assert max(gaps) < 0.2
