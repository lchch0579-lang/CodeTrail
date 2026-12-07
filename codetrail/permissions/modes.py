
from __future__ import annotations

from enum import Enum
from typing import Literal

from codetrail.tools.base import ToolCategory

DecisionEffect = Literal["allow", "deny", "ask"]


class PermissionMode(str, Enum):
    DEFAULT = "default"
    ACCEPT_EDITS = "acceptEdits"
    PLAN = "plan"
    BYPASS = "bypassPermissions"


_MODE_MATRIX: dict[PermissionMode, dict[ToolCategory, DecisionEffect]] = {
    PermissionMode.DEFAULT: {"read": "allow", "write": "ask", "command": "ask"},
    PermissionMode.ACCEPT_EDITS: {"read": "allow", "write": "allow", "command": "ask"},
    PermissionMode.PLAN: {"read": "allow", "write": "ask", "command": "ask"},
    PermissionMode.BYPASS: {"read": "allow", "write": "allow", "command": "allow"},
}


def mode_decide(mode: PermissionMode, category: ToolCategory) -> DecisionEffect:
    return _MODE_MATRIX[mode][category]


# 宽松程度排序：plan < default < acceptEdits < bypassPermissions。
#
# plan 和 default 在 _MODE_MATRIX 里同一行，但 plan 只在 Layer 0 额外放行
# 计划文件写入和少数调度工具，语义上是“只读调研”，所以排在 default 下面。
# 子 Agent 的模式永远取 min(自己请求的, 父 Agent 当前的)，见 most_restrictive。
_MODE_RANK: dict[PermissionMode, int] = {
    PermissionMode.PLAN: 0,
    PermissionMode.DEFAULT: 1,
    PermissionMode.ACCEPT_EDITS: 2,
    PermissionMode.BYPASS: 3,
}


def mode_rank(mode: PermissionMode) -> int:
    return _MODE_RANK[mode]


def most_restrictive(*modes: PermissionMode) -> PermissionMode:
    """Return the least permissive of the given modes."""
    return min(modes, key=mode_rank)
