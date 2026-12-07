from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from codetrail.permissions.dangerous import DangerousCommandDetector, is_safe_command
from codetrail.permissions.modes import (
    DecisionEffect,
    PermissionMode,
    mode_decide,
    most_restrictive,
)
from codetrail.permissions.rules import (
    InheritedRuleEngine,
    RuleEngine,
    extract_content,
    split_shell_command,
)
from codetrail.permissions.sandbox import PathSandbox
from codetrail.secret_guard import get_policy, is_secret_path, secret_paths_in_command
from codetrail.tools.base import Tool

_PLAN_MODE_ALLOWED_TOOLS = frozenset({"Agent", "ToolSearch", "AskUserQuestion", "ExitPlanMode"})


@dataclass
class Decision:
    effect: DecisionEffect
    reason: str
    # hard=True 的 ask 来自显式 ask 规则或高风险命令：非交互循环（子 Agent、
    # bypass 模式下的 run_to_completion）不得自动批准，只能拒绝。
    hard: bool = False


class PermissionChecker:


    def __init__(
        self,
        detector: DangerousCommandDetector,
        sandbox: PathSandbox,
        rule_engine: RuleEngine,
        mode: PermissionMode = PermissionMode.DEFAULT,
        sandbox_enabled: bool = False,
        parent: PermissionChecker | None = None,
    ) -> None:
        self.detector = detector
        self.sandbox = sandbox
        self.rule_engine = rule_engine
        # 子 Agent 的检查器挂在父检查器下面：有效模式实时取
        # min(自己的, 父的)，父 Agent 降级（如退出 YOLO）立刻传导到子 Agent。
        self._parent = parent
        self._mode = mode
        self.plan_file_path: str = ""
        # OS 级沙箱是否启用（开启后命令类工具可自动放行，因为内核会兜底）
        self.sandbox_enabled = sandbox_enabled
        # Layer 4b: 会话级 allow-always 集合（内存中，不持久化）
        # 存放格式为 "ToolName:pattern"，用户选择 "don't ask again" 时记录
        self._session_allowed: set[str] = set()

    @property
    def mode(self) -> PermissionMode:
        """Effective mode: never more permissive than the parent's current mode."""
        if self._parent is None:
            return self._mode
        return most_restrictive(self._mode, self._parent.mode)

    @mode.setter
    def mode(self, value: PermissionMode) -> None:
        self._mode = value

    @property
    def parent(self) -> PermissionChecker | None:
        return self._parent

    def derive_child(
        self,
        mode: PermissionMode,
        sandbox_root: str,
    ) -> PermissionChecker:
        """Build a sub-agent's checker bounded by this one.

        * mode is capped by this checker's (live) mode;
        * this checker's deny/ask rules apply (allow rules do not);
        * the same dangerous-command detector (incl. custom patterns) is used;
        * session "always allow" grants are not inherited.
        """
        return PermissionChecker(
            detector=self.detector,
            sandbox=PathSandbox(sandbox_root),
            rule_engine=InheritedRuleEngine(self.rule_engine),
            mode=most_restrictive(mode, self.mode),
            sandbox_enabled=False,
            parent=self,
        )


    def add_session_allow(self, tool_name: str, content: str) -> None:
        """将工具+内容模式加入会话级放行集合（Layer 4b）。

        比持久化规则引擎优先级更高，但不写入磁盘——会话结束即消失。
        """
        key = f"{tool_name}:{content}"
        self._session_allowed.add(key)

    def _check_session_allowed(self, tool_name: str, content: str) -> bool:
        """检查是否匹配会话级放行记录。"""
        if not self._session_allowed:
            return False
        key = f"{tool_name}:{content}"
        # 精确相等：用户批准的正是这一整串，复合命令也安全
        if key in self._session_allowed:
            return True
        # 前缀匹配只用于单条简单命令，否则 "pytest x*" 会放行 "pytest x && rm ..."
        if tool_name == "Bash" and not split_shell_command(content).is_simple:
            return False
        for allowed in self._session_allowed:
            if allowed.endswith("*") and key.startswith(allowed[:-1]):
                return True
        return False

    @staticmethod
    def describe_tool_action(tool_name: str, arguments: dict[str, Any]) -> str:
        """为 HITL 确认生成人类可读的操作描述。"""
        content = extract_content(tool_name, arguments)
        if content:
            return content
        # 无法从标准字段提取时，拼接参数摘要
        parts = []
        for k, v in arguments.items():
            sv = str(v)
            if len(sv) > 80:
                sv = sv[:77] + "..."
            parts.append(f"{k}={sv}")
        return ", ".join(parts) if parts else tool_name


    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        content = extract_content(tool.name, arguments)

        # Layer 0: Plan 模式例外放行
        if self.mode == PermissionMode.PLAN:
            if tool.name in _PLAN_MODE_ALLOWED_TOOLS:
                return Decision(effect="allow", reason="Plan mode: allowed tool")
            if tool.name in ("WriteFile", "EditFile") and content:
                if self._is_plan_file(content):
                    return Decision(effect="allow", reason="Plan mode: plan file write")

        # Layer 0b: 疑似密钥文件（.env、私钥、credentials*.json ...）的读取
        # 一律硬询问：只读快速通道、路径沙箱、模式兜底、前缀 allow 规则都不放行，
        # 只有 deny 规则、会话内对这一条的“总是允许”或关闭 secrets.ask_for_secret_files
        # 能改变结果。非交互循环里硬询问等于拒绝。命令类工具先过危险命令检查
        # （见 Layer 1b 之后），免得 deny 被降级成 ask。
        secret = self._secret_target(tool, arguments, content)
        if secret and tool.category != "command":
            return self._secret_decision(tool, content, secret)

        # Layer 1: 安全的只读命令（自动放行）
        if tool.category == "command" and is_safe_command(content or ""):
            return Decision(effect="allow", reason="Safe read-only command")

        # Layer 1b: 危险命令黑名单（仅 Bash）
        if tool.category == "command":
            hit, reason = self.detector.detect(content)
            if hit:
                return Decision(effect="deny", reason=f"危险命令拦截: {reason}")
            # 高风险但常见的命令（rm -rf ./src、git push --force …）：不硬拒，
            # 但必须由人确认——bypass 模式、OS 沙箱、前缀 allow 规则都不能放行。
            risky, why = self.detector.detect_risky(content)
            if risky:
                if self._evaluate_rules(tool, content) == "deny":
                    return Decision(effect="deny", reason="权限规则拒绝")
                return Decision(effect="ask", reason=f"高风险命令需确认: {why}", hard=True)
            if secret:
                return self._secret_decision(tool, content, secret)

        # Layer 1c: OS 沙箱自动放行
        # 沙箱开启时，命令类工具通过了危险命令检查后直接放行——
        # 内核级隔离会阻止越权写入，无需再弹确认。
        # 复合命令按子命令逐条检查（evaluate_command），
        # deny 规则和 ask 规则不受沙箱影响。
        if self.sandbox_enabled and tool.category == "command":
            rule_result = self._evaluate_rules(tool, content)
            if rule_result == "deny":
                return Decision(effect="deny", reason="权限规则拒绝")
            if rule_result == "ask":
                return Decision(effect="ask", reason="权限规则要求确认", hard=True)
            return Decision(effect="allow", reason="OS 沙箱自动放行")

        # Layer 2: 路径沙箱（仅文件类工具）
        if tool.category in ("read", "write") and content:
            ok, reason = self.sandbox.check(content)
            if not ok and self.mode != PermissionMode.BYPASS:
                return Decision(effect="ask", reason=f"路径沙箱拦截: {reason}")

        # Layer 3: 规则引擎匹配
        # ask 规则在任何模式下都生效（以前只在模式本来就会询问时才“碰巧”生效，
        # 读类工具、acceptEdits 写入、bypass 下的 ask 规则都被模式兜底放行了）。
        rule_result = self._evaluate_rules(tool, content)
        if rule_result == "allow":
            return Decision(effect="allow", reason="权限规则放行")
        if rule_result == "deny":
            return Decision(effect="deny", reason="权限规则拒绝")
        if rule_result == "ask":
            return Decision(effect="ask", reason="权限规则要求确认", hard=True)

        # Layer 4b: 会话级放行（内存中，优先于模式兜底）
        if self._check_session_allowed(tool.name, content or ""):
            return Decision(effect="allow", reason="会话级放行（session allow-always）")

        # Layer 4: 权限模式兜底判定
        effect = mode_decide(self.mode, tool.category)
        if effect == "allow":
            return Decision(effect="allow", reason=f"权限模式 {self.mode.value} 放行")
        if effect == "deny":
            return Decision(effect="deny", reason=f"权限模式 {self.mode.value} 拒绝")

        # Layer 5: 触发人工确认（HITL）
        return Decision(effect="ask", reason="需要用户确认")


    def _secret_decision(self, tool: Tool, content: str, secret: str) -> Decision:
        if self._evaluate_rules(tool, content) == "deny":
            return Decision(effect="deny", reason="权限规则拒绝")
        if self._check_session_allowed(tool.name, content or ""):
            return Decision(effect="allow", reason="会话级放行（session allow-always）")
        return Decision(effect="ask", reason=f"读取疑似密钥文件需确认: {secret}", hard=True)

    @staticmethod
    def _secret_target(tool: Tool, arguments: dict[str, Any], content: str) -> str:
        """读类工具或命令要碰的疑似密钥文件；没有则返回空串。"""
        if not get_policy().ask_for_secret_files:
            return ""
        if tool.name == "ReadFile":
            path = str(arguments.get("file_path", "") or "")
            return path if is_secret_path(path) else ""
        if tool.name == "Grep":
            # Grep 的规则内容字段是 pattern，被读的文件在 path 里
            path = str(arguments.get("path", "") or "")
            return path if is_secret_path(path) else ""
        if tool.name == "Bash" and content:
            hits = secret_paths_in_command(content)
            return hits[0] if hits else ""
        return ""

    def _evaluate_rules(self, tool: Tool, content: str) -> str | None:
        if tool.category == "command":
            return self.rule_engine.evaluate_command(tool.name, content or "")
        return self.rule_engine.evaluate(tool.name, content)

    def _is_plan_file(self, target_path: str) -> bool:
        if not self.plan_file_path or not target_path:
            return ".codetrail/plans/" in target_path
        try:
            abs_target = os.path.abspath(target_path)
            abs_plan = os.path.abspath(self.plan_file_path)
            if abs_target == abs_plan:
                return True
        except Exception:
            pass
        if os.path.basename(target_path) == os.path.basename(self.plan_file_path):
            return True
        return ".codetrail/plans/" in target_path
