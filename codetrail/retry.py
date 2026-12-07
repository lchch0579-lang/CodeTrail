"""模型调用重试：指数退避 + 抖动，尊重 retry-after，只在流还没吐出任何内容时重试。

重试只在这一层做。SDK 自带的重试在 client.py 里被关掉（max_retries=0），
否则两层叠加，一次失败最多会变成 (SDK 次数 + 1) × (本层次数 + 1) 次请求。

为什么流开始后不重试：模型已经吐出的文字已经推给了 UI，已经完整的工具调用
可能已经提交执行（并发安全工具在流式期间就会启动）。这时重发请求会得到另一份
回复，文字重复、工具调用重复。所以一旦收到第一个流事件，错误原样抛出。
"""
from __future__ import annotations

import asyncio
import email.utils
import random
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping

# 408 请求超时、409 冲突（Anthropic 偶发）、425、429 限流、5xx、529 Anthropic 过载
RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


@dataclass(frozen=True)
class RetryPolicy:
    """max_retries 是失败后的重试次数（不含首次请求）；0 表示不重试。"""

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0
    # 服务端要求等待超过这个秒数就不再重试，直接把错误交给用户
    max_retry_after: float = 60.0
    sleep: Callable[[float], Awaitable[Any]] = field(
        default=asyncio.sleep, compare=False, repr=False
    )
    rng: Callable[[], float] = field(default=random.random, compare=False, repr=False)

    def backoff(self, retry_number: int) -> float:
        """第 retry_number 次重试（从 1 开始）的退避时间，equal jitter：[cap/2, cap]。"""
        cap = min(self.max_delay, self.base_delay * (2 ** max(retry_number - 1, 0)))
        return cap / 2 + self.rng() * cap / 2

    def delay_for(self, exc: BaseException, retry_number: int) -> float | None:
        """下一次重试前要等多少秒；None 表示不重试。"""
        if retry_number > self.max_retries or not is_retryable(exc):
            return None
        retry_after = retry_after_of(exc)
        if retry_after is not None:
            if retry_after > self.max_retry_after:
                return None
            # 至少等够服务端要求的时间，再加一点抖动避免多个客户端同一时刻回来
            return retry_after + self.rng() * min(1.0, 0.1 * retry_after)
        return self.backoff(retry_number)


@dataclass
class RetryNotice:
    """stream_with_retry 在重试前插入流里的通知，不是模型事件。"""

    retry_number: int
    max_retries: int
    wait: float
    error: str


def status_code_of(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def retry_after_of(exc: BaseException) -> float | None:
    value = getattr(exc, "retry_after", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return float(value)
    return None


def is_retryable(exc: BaseException) -> bool:
    from codetrail.client import AuthenticationError, NetworkError, RateLimitError

    if isinstance(exc, AuthenticationError):
        return False
    if isinstance(exc, (RateLimitError, NetworkError)):
        return True
    code = status_code_of(exc)
    if code is not None:
        return code in RETRYABLE_STATUS_CODES or code >= 500
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    try:
        import httpx

        if isinstance(exc, httpx.TransportError):
            return True
    except ImportError:  # pragma: no cover
        pass
    # 未经 client.py 包装的 SDK 连接/超时异常
    return type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """解析 retry-after-ms / retry-after（秒数或 HTTP 日期），无法解析返回 None。"""
    if not headers:
        return None
    try:
        ms = headers.get("retry-after-ms")
        if ms is not None:
            value = float(ms) / 1000.0
            return value if value >= 0 else None
    except (TypeError, ValueError):
        pass
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
        return value if value >= 0 else None
    except (TypeError, ValueError):
        pass
    try:
        when = email.utils.parsedate_to_datetime(str(raw))
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(when.timestamp() - time.time(), 0.0)


def describe_error(exc: BaseException) -> str:
    code = status_code_of(exc)
    text = str(exc) or type(exc).__name__
    if len(text) > 200:
        text = text[:200] + "…"
    return f"{type(exc).__name__}({code}): {text}" if code else f"{type(exc).__name__}: {text}"


async def stream_with_retry(
    make_stream: Callable[[], AsyncIterator[Any]],
    policy: RetryPolicy,
) -> AsyncIterator[Any]:
    """包装一次流式模型调用。首个事件到达前失败且可重试时，按策略等待后重新发起；
    每次重试前先产出一个 RetryNotice。首个事件之后的失败原样抛出。"""
    retry_number = 0
    while True:
        stream = make_stream()
        started = False
        failure: Exception | None = None
        try:
            async for event in stream:
                started = True
                yield event
            return
        except Exception as exc:
            if started:
                raise
            failure = exc
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass

        retry_number += 1
        delay = policy.delay_for(failure, retry_number)
        if delay is None:
            raise failure
        yield RetryNotice(
            retry_number=retry_number,
            max_retries=policy.max_retries,
            wait=delay,
            error=describe_error(failure),
        )
        await policy.sleep(delay)
