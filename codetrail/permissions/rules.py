from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Literal

import yaml

from codetrail.io_utils import atomic_write_text

log = logging.getLogger(__name__)

Effect = Literal["allow", "deny", "ask"]

_RULE_RE = re.compile(r"^(\w+)\((.+)\)$")

_CONTENT_FIELDS: dict[str, str] = {
    "Bash": "command",
    "ReadFile": "file_path",
    "WriteFile": "file_path",
    "EditFile": "file_path",
    "Glob": "pattern",
    "Grep": "pattern",
}


@dataclass(frozen=True)
class Rule:
    tool_name: str
    pattern: str
    effect: Effect


    def matches(self, tool_name: str, content: str) -> bool:
        if self.tool_name != tool_name:
            return False
        return fnmatch(content, self.pattern)


def parse_rule(raw: str, effect: Effect) -> Rule:
    m = _RULE_RE.match(raw.strip())
    if not m:
        raise ValueError(f"无效的规则语法: {raw}")
    return Rule(tool_name=m.group(1), pattern=m.group(2), effect=effect)


def extract_content(tool_name: str, arguments: dict[str, Any]) -> str:
    field = _CONTENT_FIELDS.get(tool_name)
    if field is None:
        return ""
    return str(arguments.get(field, ""))


# ---------------------------------------------------------------------------
# 复合命令拆分
#
# 规则模式是对整条命令做 fnmatch 的，``Bash(pytest x*)`` 会顺带匹配
# ``pytest x && rm -rf ~``。所以命令类工具不能再拿整串去匹配 allow：
# 先按 shell 控制符拆成子命令，每一段都被 allow 才放行；任何一段命中
# deny/ask 就整条 deny/ask。命令替换、进程替换、写文件重定向这类无法
# 静态拆开的结构，一律不允许被前缀规则自动放行（落回模式兜底，即询问）。
# ---------------------------------------------------------------------------

_HARMLESS_REDIRECT_TARGETS = {"/dev/null", "nul", "$null"}


@dataclass
class ShellSplit:
    subcommands: list[str] = field(default_factory=list)
    has_substitution: bool = False  # `...`  $(...)  <(...)  >(...)
    has_redirect: bool = False      # 写/读文件的重定向（fd 复制和 /dev/null 除外）
    balanced: bool = True           # 引号是否闭合

    @property
    def auto_allowable(self) -> bool:
        return self.balanced and not self.has_substitution and not self.has_redirect

    @property
    def is_simple(self) -> bool:
        """单条命令、无替换、无重定向：沿用整串匹配的旧语义。"""
        return self.auto_allowable and len(self.subcommands) <= 1


def split_shell_command(command: str) -> ShellSplit:
    """Quote-aware split of a shell command line on ``&& || ; | & newline``.

    Separators inside single/double quotes are literal.  ``$(``/backticks are
    flagged even inside double quotes (the shell still executes them there).
    """
    out = ShellSplit()
    buf: list[str] = []
    quote: str | None = None
    i, n = 0, len(command)

    def flush() -> None:
        part = "".join(buf).strip()
        if part:
            out.subcommands.append(part)
        buf.clear()

    while i < n:
        c = command[i]
        if quote == "'":
            buf.append(c)
            if c == "'":
                quote = None
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            buf.append(command[i:i + 2])
            i += 2
            continue
        if quote == '"':
            if c == '"':
                quote = None
            elif c == "`" or command.startswith("$(", i):
                out.has_substitution = True
            buf.append(c)
            i += 1
            continue
        # ---- 引号外 ----
        if c in ("'", '"'):
            quote = c
            buf.append(c)
            i += 1
            continue
        if c == "`" or command.startswith(("$(", "<(", ">("), i):
            out.has_substitution = True
            buf.append(c)
            i += 1
            continue
        two = command[i:i + 2]
        if two in ("&&", "||", "|&"):
            flush()
            i += 2
            continue
        if c in ";|\n\r":
            flush()
            i += 1
            continue
        if c in "<>" or two == "&>":
            # 读出整个重定向运算符和目标，判断是否无害
            j = i
            while j < n and command[j] in "<>&|":
                j += 1
            op = command[i:j]
            k = j
            while k < n and command[k] in " \t":
                k += 1
            m = k
            while m < n and command[m] not in " \t;|&<>\n\r":
                m += 1
            target = command[k:m].strip("'\"")
            harmless = (
                (op.endswith("&") and (target.isdigit() or target == "-"))
                or target.lower() in _HARMLESS_REDIRECT_TARGETS
            )
            if not harmless:
                out.has_redirect = True
            buf.append(command[i:m])
            i = m
            continue
        if c == "&":
            flush()  # 后台运行符，本质上也是“再起一条命令”
            i += 1
            continue
        buf.append(c)
        i += 1
    if quote is not None:
        out.balanced = False
    flush()
    return out


_NAIVE_SPLIT_RE = re.compile(r"&&|\|\||[;|&\n\r`(){}]|\$\(|<\(|>\(")


def command_segments(command: str) -> list[str]:
    """All segments worth checking against deny/ask rules.

    Deliberately over-splits (ignores quotes, cuts inside substitutions): for
    deny/ask matching an extra segment only makes the check stricter.
    """
    seen: dict[str, None] = {}
    parts = [command] + split_shell_command(command).subcommands + _NAIVE_SPLIT_RE.split(command)
    for part in parts:
        part = part.strip()
        if part:
            seen.setdefault(part, None)
    return list(seen)


def glob_escape(text: str) -> str:
    """Escape fnmatch metacharacters so ``text`` only matches itself."""
    return re.sub(r"([*?\[])", r"[\1]", text)


def build_allow_always_patterns(tool_name: str, content: str) -> list[str]:
    """Rule patterns to persist when the user picks "don't ask again".

    * simple command / file path: the literal text (glob-escaped) + ``*``,
      i.e. "this command, possibly with more arguments".  No 60-char truncation.
    * compound command (all parts parseable): one *exact* rule per sub-command.
    * substitution / file redirect / unbalanced quotes: nothing is persisted;
      the approval counts for this call only.
    """
    if tool_name != "Bash":
        return [glob_escape(content) + "*"]
    split = split_shell_command(content)
    if not split.auto_allowable or not split.subcommands:
        return []
    if len(split.subcommands) == 1:
        return [glob_escape(split.subcommands[0]) + "*"]
    return [glob_escape(sub) for sub in split.subcommands]


def _load_rules_file(path: Path) -> list[Rule]:
    if not path.is_file():
        return []
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError):
        return []
    if not isinstance(raw, list):
        return []
    rules: list[Rule] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        rule_str = entry.get("rule", "")
        effect = entry.get("effect", "")
        if effect not in ("allow", "deny", "ask"):
            continue
        try:
            rules.append(parse_rule(rule_str, effect))
        except ValueError:
            continue
    return rules


class RuleEngine:


    def __init__(
        self,
        user_rules_path: Path | None = None,
        project_rules_path: Path | None = None,
        local_rules_path: Path | None = None,
    ) -> None:
        self._user_path = user_rules_path
        self._project_path = project_rules_path
        self._local_path = local_rules_path

    def _load_tiers(self) -> list[list[Rule]]:
        tiers: list[list[Rule]] = []
        for p in (self._user_path, self._project_path, self._local_path):
            tiers.append(_load_rules_file(p) if p else [])
        return tiers


    def evaluate(self, tool_name: str, content: str) -> Effect | None:
        for rules in self._load_tiers():
            for rule in reversed(rules):
                if rule.matches(tool_name, content):
                    return rule.effect
        return None


    def evaluate_command(self, tool_name: str, command: str) -> Effect | None:
        """Compound-aware evaluation for command tools (see split_shell_command).

        Simple commands keep the original first-match semantics.  For compound
        commands: any segment hitting deny -> deny; else any hitting ask -> ask;
        allow only if the line is statically splittable and *every*
        sub-command is allowed on its own.
        """
        split = split_shell_command(command)
        if split.is_simple:
            return self.evaluate(tool_name, command)
        effects = [self.evaluate(tool_name, seg) for seg in command_segments(command)]
        if "deny" in effects:
            return "deny"
        if "ask" in effects:
            return "ask"
        if split.auto_allowable and split.subcommands and all(
            self.evaluate(tool_name, sub) == "allow" for sub in split.subcommands
        ):
            return "allow"
        return None

    def append_local_rule(self, rule: Rule) -> None:
        if self._local_path is None:
            return
        self._local_path.parent.mkdir(parents=True, exist_ok=True)
        existing = _load_rules_file(self._local_path)
        existing.append(rule)
        entries = [{"rule": f"{r.tool_name}({r.pattern})", "effect": r.effect} for r in existing]
        atomic_write_text(self._local_path, yaml.dump(entries, allow_unicode=True))


class InheritedRuleEngine(RuleEngine):
    """A sub-agent's view of its parent's rules: deny and ask only.

    * Reads the parent's tiers live, so rule edits during a run apply at once.
    * Allow rules are dropped: they were granted by a human for the parent's
      interactive session; a non-interactive child does not inherit them
      (before this class existed the child had no rules at all, so nothing
      that used to be allowed for a child is lost).
    * Any matching deny wins over any matching ask.
    * Never persists anything.
    """

    def __init__(self, parent: RuleEngine) -> None:
        super().__init__()
        self._parent = parent

    def _load_tiers(self) -> list[list[Rule]]:
        return [
            [r for r in tier if r.effect != "allow"]
            for tier in self._parent._load_tiers()
        ]

    def evaluate(self, tool_name: str, content: str) -> Effect | None:
        found: Effect | None = None
        for rules in self._load_tiers():
            for rule in rules:
                if rule.matches(tool_name, content):
                    if rule.effect == "deny":
                        return "deny"
                    found = "ask"
        return found

    def append_local_rule(self, rule: Rule) -> None:
        log.debug("sub-agent rule engine ignores append_local_rule(%s)", rule)
