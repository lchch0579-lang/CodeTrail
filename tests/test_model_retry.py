"""模型调用重试：退避 + 抖动、retry-after、次数上限、流开始后不重试、SDK 不叠加重试。"""
from __future__ import annotations

import asyncio
import email.utils
import time
from typing import Any, AsyncIterator

import httpx
import openai
import pytest

from codetrail.agent import Agent, RetryEvent, StreamText, ToolUseEvent
from codetrail.client import (
    AnthropicClient,
    AuthenticationError,
    LLMClient,
    LLMError,
    NetworkError,
    OpenAICompatClient,
    RateLimitError,
)
from codetrail.config import ModelRetryConfig, ProviderConfig
from codetrail.conversation import ConversationManager
from codetrail.retry import RetryPolicy, is_retryable, parse_retry_after
from codetrail.tools import ToolRegistry
from codetrail.tools.base import StreamEnd, StreamEvent, TextDelta, ToolCallComplete


class _Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def _policy(sleeps: _Sleeps, **kw: Any) -> RetryPolicy:
    return RetryPolicy(sleep=sleeps, rng=lambda: 0.5, **kw)


class ScriptedFailClient(LLMClient):
    """每次 stream 调用按脚本执行：异常对象 = 开流即失败；列表 = 依次产出事件
    （列表里的异常对象表示流到一半失败）。"""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls = 0

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        for item in step:
            await asyncio.sleep(0)
            if isinstance(item, BaseException):
                raise item
            yield item


def _ok_turn(text: str = "hello") -> list:
    return [TextDelta(text), StreamEnd("end_turn", 1, 1)]


async def _run(agent: Agent) -> list:
    conv = ConversationManager()
    conv.add_user_message("hi")
    return [e async for e in agent.run(conv)]


@pytest.fixture(autouse=True)
def _chdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.asyncio
async def test_retry_then_success():
    sleeps = _Sleeps()
    client = ScriptedFailClient([NetworkError("reset"), LLMError("bad gw", status_code=502), _ok_turn()])
    agent = Agent(client, ToolRegistry(), "anthropic", retry_policy=_policy(sleeps))
    events = await _run(agent)

    assert client.calls == 3
    retries = [e for e in events if isinstance(e, RetryEvent)]
    assert len(retries) == 2
    assert "retry 1/3" in retries[0].reason and "retry 2/3" in retries[1].reason
    # equal jitter, rng=0.5：第 1 次 cap=1 → 0.75，第 2 次 cap=2 → 1.5
    assert sleeps.calls == [0.75, 1.5]
    assert [r.wait for r in retries] == sleeps.calls
    assert "".join(e.text for e in events if isinstance(e, StreamText)) == "hello"


@pytest.mark.asyncio
async def test_retry_after_is_honoured():
    sleeps = _Sleeps()
    client = ScriptedFailClient([RateLimitError("slow down", retry_after=7.0), _ok_turn()])
    agent = Agent(client, ToolRegistry(), "anthropic", retry_policy=_policy(sleeps, base_delay=0.1))
    events = await _run(agent)
    assert client.calls == 2
    assert len(sleeps.calls) == 1
    assert 7.0 <= sleeps.calls[0] <= 7.0 + 0.7
    assert [e.wait for e in events if isinstance(e, RetryEvent)] == sleeps.calls


@pytest.mark.asyncio
async def test_retry_after_beyond_cap_is_not_waited():
    sleeps = _Sleeps()
    client = ScriptedFailClient([RateLimitError("later", retry_after=600.0), _ok_turn()])
    agent = Agent(client, ToolRegistry(), "anthropic", retry_policy=_policy(sleeps))
    with pytest.raises(RateLimitError):
        await _run(agent)
    assert client.calls == 1 and sleeps.calls == []


@pytest.mark.asyncio
async def test_gives_up_after_cap():
    sleeps = _Sleeps()
    client = ScriptedFailClient([NetworkError(f"down {i}") for i in range(10)])
    agent = Agent(client, ToolRegistry(), "anthropic", retry_policy=_policy(sleeps, max_retries=2))
    with pytest.raises(NetworkError, match="down 2"):
        await _run(agent)
    assert client.calls == 3  # 首次 + 2 次重试
    assert len(sleeps.calls) == 2


@pytest.mark.asyncio
async def test_no_retry_after_partial_stream():
    """已经吐出文字和工具调用后断流：原样抛错，不重发请求，不重复输出。"""
    sleeps = _Sleeps()
    client = ScriptedFailClient([
        [TextDelta("partial "), ToolCallComplete("t1", "Glob", {"pattern": "*"}), NetworkError("mid-stream")],
        _ok_turn("SHOULD NOT APPEAR"),
    ])
    agent = Agent(client, ToolRegistry(), "anthropic", retry_policy=_policy(sleeps))
    events: list = []
    with pytest.raises(NetworkError, match="mid-stream"):
        conv = ConversationManager()
        conv.add_user_message("hi")
        async for e in agent.run(conv):
            events.append(e)
    assert client.calls == 1
    assert sleeps.calls == []
    assert not any(isinstance(e, RetryEvent) for e in events)
    assert [e.text for e in events if isinstance(e, StreamText)] == ["partial "]
    assert len([e for e in events if isinstance(e, ToolUseEvent)]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [
    AuthenticationError("bad key"),
    LLMError("bad request", status_code=400),
    ValueError("bug in client"),
])
async def test_non_retryable_errors_surface_immediately(exc):
    sleeps = _Sleeps()
    client = ScriptedFailClient([exc, _ok_turn()])
    agent = Agent(client, ToolRegistry(), "anthropic", retry_policy=_policy(sleeps))
    with pytest.raises(type(exc)):
        await _run(agent)
    assert client.calls == 1 and sleeps.calls == []


@pytest.mark.asyncio
async def test_max_retries_zero_disables_retry():
    sleeps = _Sleeps()
    client = ScriptedFailClient([NetworkError("x"), _ok_turn()])
    agent = Agent(client, ToolRegistry(), "anthropic", retry_policy=_policy(sleeps, max_retries=0))
    with pytest.raises(NetworkError):
        await _run(agent)
    assert client.calls == 1


def test_backoff_is_exponential_capped_and_jittered():
    lo = RetryPolicy(base_delay=1, max_delay=8, rng=lambda: 0.0)
    hi = RetryPolicy(base_delay=1, max_delay=8, rng=lambda: 1.0)
    assert [lo.backoff(n) for n in range(1, 6)] == [0.5, 1, 2, 4, 4]
    assert [hi.backoff(n) for n in range(1, 6)] == [1, 2, 4, 8, 8]


@pytest.mark.parametrize("code,expected", [
    (408, True), (429, True), (500, True), (503, True), (529, True),
    (400, False), (401, False), (404, False), (422, False),
])
def test_status_classification(code, expected):
    assert is_retryable(LLMError("x", status_code=code)) is expected


def test_builtin_timeouts_are_retryable():
    assert is_retryable(TimeoutError()) and is_retryable(ConnectionResetError())
    assert is_retryable(httpx.ConnectTimeout("t"))
    assert not is_retryable(RuntimeError("x"))


def test_parse_retry_after_variants():
    assert parse_retry_after({"retry-after": "3"}) == 3.0
    assert parse_retry_after({"retry-after-ms": "1500", "retry-after": "9"}) == 1.5
    assert parse_retry_after({"retry-after": "soon"}) is None
    assert parse_retry_after({}) is None and parse_retry_after(None) is None
    future = email.utils.formatdate(time.time() + 30, usegmt=True)
    assert 25 <= parse_retry_after({"retry-after": future}) <= 31


def _provider(protocol: str) -> ProviderConfig:
    return ProviderConfig(
        name="t", protocol=protocol, base_url="http://127.0.0.1:9", model="m", api_key="k"
    )


def test_sdk_retries_are_disabled_so_layers_do_not_multiply():
    assert AnthropicClient(_provider("anthropic"))._client.max_retries == 0
    assert OpenAICompatClient(_provider("openai-compat"))._client.max_retries == 0


@pytest.mark.asyncio
async def test_openai_compat_maps_5xx_with_retry_after():
    client = OpenAICompatClient(_provider("openai-compat"))
    request = httpx.Request("POST", "http://127.0.0.1:9/chat/completions")
    response = httpx.Response(503, request=request, headers={"retry-after": "4"})

    class _Completions:
        async def create(self, **kw):
            raise openai.InternalServerError("overloaded", response=response, body=None)

    class _Chat:
        completions = _Completions()

    class _Fake:
        chat = _Chat()

    client._client = _Fake()  # type: ignore[assignment]
    with pytest.raises(LLMError) as exc:
        async for _ in client.stream(ConversationManager()):
            pass
    assert exc.value.status_code == 503
    assert exc.value.retry_after == 4.0
    assert is_retryable(exc.value)


def test_model_retry_config_parsing(tmp_path):
    from codetrail.config import ConfigError, load_config

    base = (
        "providers:\n  - name: t\n    protocol: openai\n    base_url: http://x\n    model: m\n"
    )
    p = tmp_path / "c.yaml"
    p.write_text(base, encoding="utf-8")
    assert load_config(p).model_retry == ModelRetryConfig()

    p.write_text(base + "model_retry:\n  max_retries: 5\n  base_delay: 0.5\n", encoding="utf-8")
    cfg = load_config(p).model_retry
    assert (cfg.max_retries, cfg.base_delay, cfg.max_delay) == (5, 0.5, 30.0)
    policy = cfg.to_policy()
    assert policy.max_retries == 5 and policy.base_delay == 0.5

    p.write_text(base + "model_retry:\n  max_retries: -1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)
    p.write_text(base + "model_retry:\n  bogus: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)
