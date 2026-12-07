"""重复工具调用检测（loop guard）。

在 Agent 主循环里逐个观察工具调用及其结果。签名 = 工具名 + 规范化参数 +
规范化结果（含 is_error）。同一签名在最近 window 次调用里反复出现，说明模型在
用同样的方式得到同样的结果，没有拿到新信息：

- 第 warn_after 次（失败调用第 fail_warn_after 次）起，在这次调用的 tool_result
  末尾追加一段纠偏提示。只改已有 tool_result 的内容，不新增消息，
  tool_use / tool_result 配对不受影响。
- 第 stop_after 次时给出 stop，主循环在这一批结果入历史后终止本轮并给出原因。

结果参与签名：同一条测试命令在改代码前后输出不同，是正常的「改-测」循环，
不算重复；只有参数和结果都不变才算原地打转。
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

_HEX_ADDR = re.compile(r"\b0x[0-9a-fA-F]{6,}\b")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?")
_DURATION = re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|s|sec|secs|seconds)\b")


@dataclass(frozen=True)
class LoopGuardConfig:
    enabled: bool = True
    # 只在最近这么多次工具调用里计数，很久以前的同一调用不算
    window: int = 20
    # 相同调用 + 相同结果第 N 次出现时追加软提示
    warn_after: int = 3
    # 失败的调用原样重试（参数、报错都没变）第 N 次时就提示
    fail_warn_after: int = 2
    # 第 N 次时终止本轮；0 表示只提示不终止
    stop_after: int = 5


@dataclass(frozen=True)
class LoopVerdict:
    action: Literal["ok", "warn", "stop"]
    count: int = 1
    note: str = ""


_OK = LoopVerdict("ok")


def _normalize_args(value: Any) -> Any:
    # 只消除键顺序和显式 None 的差异；字符串逐字比较（缩进、空白都可能是真实改动）
    if isinstance(value, dict):
        return {
            str(k): _normalize_args(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            if v is not None
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_args(v) for v in value]
    return value


def call_signature(tool_name: str, arguments: Any) -> str:
    payload = json.dumps(
        [tool_name, _normalize_args(arguments if arguments is not None else {})],
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_output(output: str) -> str:
    """去掉每次运行都会变的噪声（耗时、时间戳、内存地址），其余逐字保留。"""
    text = (output or "").strip()
    text = _TIMESTAMP.sub("<ts>", text)
    text = _HEX_ADDR.sub("0xADDR", text)
    text = _DURATION.sub("<dur>", text)
    return text


def result_signature(output: str, is_error: bool) -> str:
    digest = hashlib.sha256(normalize_output(output).encode("utf-8")).hexdigest()
    return f"{'E' if is_error else 'O'}:{digest}"


class LoopDetector:
    """一次 Agent.run 一个实例；不跨用户消息累计。"""

    def __init__(self, config: LoopGuardConfig | None = None) -> None:
        self.config = config or LoopGuardConfig()
        self._recent: deque[tuple[str, str]] = deque(maxlen=max(self.config.window, 1))
        self.warned_calls = 0
        self.stopped = False

    def observe(
        self, tool_name: str, arguments: Any, output: str, is_error: bool
    ) -> LoopVerdict:
        cfg = self.config
        if not cfg.enabled:
            return _OK
        sig = (call_signature(tool_name, arguments), result_signature(output, is_error))
        self._recent.append(sig)
        count = sum(1 for s in self._recent if s == sig)

        if cfg.stop_after > 0 and count >= cfg.stop_after:
            self.stopped = True
            return LoopVerdict("stop", count, self._stop_note(tool_name, count))
        if count >= cfg.warn_after or (
            is_error and cfg.fail_warn_after > 0 and count >= cfg.fail_warn_after
        ):
            self.warned_calls += 1
            return LoopVerdict("warn", count, self._warn_note(tool_name, count, is_error))
        return _OK

    def _remaining(self, count: int) -> str:
        if self.config.stop_after <= 0:
            return ""
        left = self.config.stop_after - count
        return f"再原样重复 {left} 次，本轮会被自动终止。"

    def _warn_note(self, tool_name: str, count: int, is_error: bool) -> str:
        if is_error:
            body = (
                f"这个失败的 {tool_name} 调用已经第 {count} 次原样重试，参数和报错都没变。"
                "先读报错，改参数、换工具或换思路；如果确实卡住，直接说明卡在哪里。"
            )
        else:
            body = (
                f"你已经第 {count} 次用相同参数调用 {tool_name} 且结果相同，没有拿到新信息。"
                "换一种方法，或说明卡住的原因。"
            )
        return f"[loop-guard] {body}{self._remaining(count)}"

    def _stop_note(self, tool_name: str, count: int) -> str:
        return (
            f"[loop-guard] 第 {count} 次用相同参数调用 {tool_name} 且结果相同，"
            "本轮已被自动终止。请向用户说明卡住的原因和已尝试的方法。"
        )


def stop_message(tool_name: str, count: int) -> str:
    return (
        f"Agent stopped by loop guard: {tool_name} was called {count} times with "
        "identical arguments and identical results. Send a new message to continue "
        "with a different approach, or tune agent_loop.loop_stop_after in config."
    )
