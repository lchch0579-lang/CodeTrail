
from __future__ import annotations

import os
import re
import shlex

_I = re.IGNORECASE

_DANGEROUS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"rm\s+-[a-z]*r[a-z]*f[a-z]*\s+/\s*$", _I), "递归强制删除根目录"),
    (
        re.compile(
            r"\brm\s+(?=-[a-z]*r)(?=-[a-z]*f)-[a-z]+\s+"
            r"(?:/\*|~|\$HOME|\$\{HOME\}|\.|\*)\s*$",
            _I,
        ),
        "递归强制删除主目录或当前目录",
    ),
    (re.compile(r"mkfs\.", _I), "格式化磁盘"),
    (re.compile(r"\b(?:format-volume|clear-disk|initialize-disk)\b", _I), "格式化或清除磁盘"),
    (re.compile(r"\bformat(?:\.com)?\s+[a-z]:", _I), "格式化磁盘卷"),
    (re.compile(r"dd\s+if=.*of=/dev/", _I), "直接写磁盘设备"),
    (re.compile(r"chmod\s+-R\s+777\s+/", _I), "递归修改根目录权限"),
    (re.compile(r":\(\)\{\s*:\|:&\s*\};:"), "fork bomb"),
    (re.compile(r"curl\s+.*\|\s*(ba)?sh", _I), "管道执行远程脚本"),
    (re.compile(r"wget\s+.*\|\s*(ba)?sh", _I), "管道执行远程脚本"),
    (re.compile(r">\s*/dev/sd", _I), "覆盖磁盘设备"),
    (
        re.compile(
            r"\b(?:rd|rmdir|del|erase)\b"
            r"(?=[^\r\n]*/s)(?=[^\r\n]*/q)[^\r\n]*"
            r"(?:[a-z]:[\\/]|\\\\)",
            _I,
        ),
        "递归强制删除 Windows 磁盘目录",
    ),
    # ---- 2026-11 加固补充（旧 13 条正则的绕过变体）----
    (
        re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        "fork bomb",
    ),
    (
        re.compile(
            r"\b(?:curl|wget|iwr|invoke-webrequest|irm|invoke-restmethod)\b[^\n]*?\|\s*"
            r"(?:sudo\s+(?:-\S+\s+)*)?(?:env\s+)?"
            r"(?:(?:ba|z|da|k|c|tc|fi)?sh|python[0-9.]*|perl|ruby|node|php|pwsh|powershell|iex|invoke-expression)\b",
            _I,
        ),
        "管道执行远程脚本",
    ),
    (
        re.compile(r"\b(?:ba|z|da|k)?sh\s+(?:-\S+\s+)*<\(\s*(?:curl|wget)\b", _I),
        "进程替换执行远程脚本",
    ),
    (
        re.compile(r"""\b(?:ba|z|da|k)?sh\s+-c\s+["']?\s*\$\(\s*(?:curl|wget)\b""", _I),
        "命令替换执行远程脚本",
    ),
    (
        re.compile(
            r"\b(?:iex|invoke-expression)\b[^\n]*\b(?:downloadstring|iwr|invoke-webrequest|irm|invoke-restmethod)\b",
            _I,
        ),
        "PowerShell 执行远程脚本",
    ),
    (
        re.compile(r"\bdd\b[^\n]*\bof=/dev/(?!null\b|zero\b|stdout\b|stderr\b)", _I),
        "直接写磁盘设备",
    ),
    (
        re.compile(r">\s*/dev/(?:sd|hd|nvme|xvd|vd|disk|mmcblk)", _I),
        "覆盖磁盘设备",
    ),
    (re.compile(r"\b(?:wipefs|shred)\b[^\n]*/dev/", _I), "擦除磁盘设备"),
    (re.compile(r"\bdiskpart\b", _I), "磁盘分区工具"),
    (re.compile(r"\bvssadmin\b[^\n]*\bdelete\s+shadows\b", _I), "删除卷影副本"),
    (re.compile(r"\bcipher\s+/w", _I), "擦除磁盘空闲空间"),
    (
        re.compile(
            r"\bremove-item\b(?=[^\r\n]*-recurse)"
            r"(?=[^\r\n]*-force)[^\r\n]*"
            r"(?:[a-z]:[\\/]|\$home\b|~(?:\s|$))",
            _I,
        ),
        "PowerShell 递归强制删除关键目录",
    ),
]


_RISKY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\bgit\b(?:\s+-\S+)*\s+push\b[^\n;&|]*?"
            r"(?:\s--force(?![-\w])|\s-[a-zA-Z]*f[a-zA-Z]*\b|\s\+\S+)",
            _I,
        ),
        "强制推送会覆盖远端历史",
    ),
    (re.compile(r"\bgit\b(?:\s+-\S+)*\s+reset\b[^\n;&|]*\s--hard\b", _I), "git reset --hard 丢弃改动"),
    (re.compile(r"\bgit\b(?:\s+-\S+)*\s+clean\b[^\n;&|]*\s-[a-zA-Z]*f", _I), "git clean 删除未跟踪文件"),
    (
        re.compile(r"\bgit\b(?:\s+-\S+)*\s+(?:checkout|restore)\b[^\n;&|]*\s(?:--\s+)?\.(?:\s|$)", _I),
        "丢弃工作区全部改动",
    ),
    (re.compile(r"\b(?:rd|rmdir)\b[^\r\n]*\s/s\b", _I), "Windows 递归删除目录"),
    (re.compile(r"\b(?:del|erase)\b[^\r\n]*\s/s\b", _I), "Windows 递归删除文件"),
    (re.compile(r"\bremove-item\b[^\r\n]*\s-r(?:ecurse)?\b", _I), "PowerShell 递归删除"),
]


# ---------------------------------------------------------------------------
# rm / find / chmod 的结构化分析
#
# 旧正则要求 ``rm -rf <目标>`` 恰好以根/家目录结尾，``rm -r -f /``、
# ``rm --recursive --force ~``、``rm -rf ~/``、``bash -c "rm -rf /"``、
# ``rm -rf ./src`` 全部漏过。这里把命令按 shell 规则切成 token 再判断：
#
# * 关键目标（根、家目录、当前/上级目录、通配全部、系统顶层目录、.git、盘符根）
#   上的递归删除 -> 硬拒绝（deny）。
# * 其它目标上的递归删除 -> 高风险，强制询问（ask），即使在 bypass 模式下。
# * 只删常见构建产物目录（build、dist、node_modules、__pycache__ 等）-> 不拦，
#   保持 ``rm -rf build`` 这类日常命令在 bypass 下零打扰。
# * 非递归的 ``rm file`` 不拦。
# ---------------------------------------------------------------------------

_ARTIFACT_DIRS = frozenset({
    "build", "dist", "out", "target", "node_modules", "coverage", "htmlcov",
    ".next", ".nuxt", ".turbo", ".parcel-cache", ".cache", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".tox", ".nox", "__pycache__", ".gradle",
    ".eggs", "tmp", ".tmp",
})
_CACHE_LEAF_DIRS = frozenset({
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules",
})
_SYSTEM_TOP_DIRS = frozenset({
    "bin", "boot", "dev", "etc", "home", "lib", "lib32", "lib64", "mnt", "media",
    "opt", "private", "proc", "root", "run", "sbin", "srv", "sys", "usr", "var",
    "users", "system", "library", "applications",
})
_WRAPPERS = frozenset({
    "sudo", "doas", "command", "builtin", "exec", "nice", "nohup", "time", "env",
    "xargs", "busybox",
})
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
_SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||[;|&\n\r`(){}]|\$\(|<\(|>\(")


def _tokens(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return [t.strip("'\"") for t in segment.split()]


def _norm_target(t: str) -> str:
    t = t.strip().replace("${HOME}", "$HOME").replace("\\", "/")
    while True:
        old = t
        for suffix in ("/*", "/.", "/"):
            if t.endswith(suffix) and len(t) > len(suffix) - 1:
                t = t[: -len(suffix)]
        if t.startswith("./") and len(t) > 2:
            t = t[2:]
        if t == old:
            break
    return t


def _is_system_target(t: str) -> bool:
    """Root, home, top-level system dirs, drive roots (dangerous for find/chmod too)."""
    n = _norm_target(t)
    low = n.lower()
    if low in ("", "/", "~", "$home", "%userprofile%", "$env:userprofile", "~root"):
        return True
    if re.fullmatch(r"[a-z]:", low):
        return True
    if re.fullmatch(r"[a-z]:/(?:windows|users|program files(?: \(x86\))?|programdata)", low):
        return True
    parts = [p for p in low.split("/") if p]
    if low.startswith("/") and len(parts) == 1 and parts[0] in _SYSTEM_TOP_DIRS:
        return True
    if low.startswith("/") and len(parts) == 2 and parts[0] in ("home", "users"):
        return True
    return False


def _rm_target_class(t: str) -> str:
    """'critical' | 'artifact' | 'other' for a recursive-delete target."""
    if _is_system_target(t):
        return "critical"
    n = _norm_target(t)
    if n in (".", "..", "*", ".*", ".git") or re.fullmatch(r"(?:\.\./?)+\.?\.?", n):
        return "critical"
    if n.startswith(("/", "~", "$")) or re.match(r"[a-zA-Z]:", n) or ".." in n.split("/"):
        return "other"
    parts = [p for p in n.split("/") if p]
    if not parts or any(ch in "".join(parts[:-1]) for ch in "*?["):
        return "other"
    leaf = parts[-1]
    if parts[0] in _ARTIFACT_DIRS or leaf in _CACHE_LEAF_DIRS or leaf.endswith(".egg-info"):
        return "artifact"
    return "other"


def _strip_wrappers(tokens: list[str]) -> list[str]:
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        base = os.path.basename(tok.lstrip("\\")).lower()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tok):
            i += 1
            continue
        if base in _WRAPPERS:
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                i += 1
            continue
        break
    return tokens[i:]


def _analyze_tokens(tokens: list[str]) -> tuple[str, str] | None:
    """('deny'|'ask', reason) for one simple command, or None."""
    tokens = _strip_wrappers(tokens)
    if not tokens:
        return None
    cmd = os.path.basename(tokens[0].lstrip("\\")).lower()
    args = tokens[1:]

    if cmd == "rm":
        recursive = False
        targets: list[str] = []
        end_of_opts = False
        for a in args:
            if not end_of_opts and a == "--":
                end_of_opts = True
            elif not end_of_opts and a.startswith("--"):
                if a == "--recursive":
                    recursive = True
            elif not end_of_opts and a.startswith("-") and len(a) > 1:
                if "r" in a[1:].lower():
                    recursive = True
            else:
                targets.append(a)
        if not recursive:
            return None
        classes = [(_rm_target_class(t), t) for t in targets]
        for cls, t in classes:
            if cls == "critical":
                return "deny", f"递归删除关键目录: {t}"
        if not targets or any(cls == "other" for cls, _ in classes):
            shown = next((t for cls, t in classes if cls == "other"), "(来自管道/参数)")
            return "ask", f"递归删除目录需确认: {shown}"
        return None

    if cmd == "find":
        starts = []
        for a in args:
            if a.startswith(("-", "(", "!")):
                break
            starts.append(a)
        destructive = "-delete" in args or any(
            a in ("-exec", "-execdir", "-ok") and i + 1 < len(args)
            and os.path.basename(args[i + 1]).lower() in ("rm", "shred", "unlink")
            for i, a in enumerate(args)
        )
        if destructive and any(_is_system_target(s) for s in starts):
            return "deny", "在根/家目录上批量删除"
        return None

    if cmd in ("chmod", "chown", "chgrp"):
        if any(a in ("-R", "--recursive") or re.fullmatch(r"-[a-zA-Z]*R[a-zA-Z]*", a) for a in args):
            if any(_is_system_target(a) for a in args if not a.startswith("-")):
                return "deny", "递归修改根/家目录权限"
        return None

    return None


def _nested_bodies(tokens: list[str]) -> list[str]:
    """Command strings run by ``sh -c``, ``eval``, ``powershell -Command``, ``cmd /c``."""
    tokens = _strip_wrappers(tokens)
    if not tokens:
        return []
    cmd = os.path.basename(tokens[0].lstrip("\\")).lower()
    if cmd.endswith(".exe"):
        cmd = cmd[:-4]
    args = tokens[1:]
    if cmd == "eval":
        return [" ".join(args)] if args else []
    if cmd in _SHELLS or cmd in ("pwsh", "powershell", "cmd"):
        for i, a in enumerate(args):
            if a.lower() in ("-c", "-command", "/c", "/k") and i + 1 < len(args):
                return [" ".join(args[i + 1:])]
    return []


def _iter_segments(command: str, depth: int = 0) -> list[str]:
    from codetrail.permissions.rules import split_shell_command

    segs: dict[str, None] = {}
    for part in [command] + split_shell_command(command).subcommands + _SEGMENT_SPLIT_RE.split(command):
        part = part.strip()
        if part:
            segs.setdefault(part, None)
    out = list(segs)
    if depth < 3:
        for seg in list(out):
            for body in _nested_bodies(_tokens(seg)):
                out.extend(_iter_segments(body, depth + 1))
    return out


def analyze_command(command: str) -> tuple[str, str] | None:
    """Strongest verdict over every segment of ``command`` ('deny' beats 'ask')."""
    if not command or not command.strip():
        return None
    verdict: tuple[str, str] | None = None
    for seg in _iter_segments(command):
        res = _analyze_tokens(_tokens(seg))
        if res is None:
            continue
        if res[0] == "deny":
            return res
        verdict = verdict or res
    return verdict


# 这里只允许“完整命令”匹配，不能再按命令名前缀放行。
#
# 旧实现把 ``awk``、``find``、``tee``、``xargs``、``npx`` 等命令当成
# 只读命令；这些工具分别可以启动子进程、删除/写入文件或下载并执行包。即使
# ``git show`` 也能通过 ``--output`` 写文件。无法证明某组参数只读时，宁可走
# PermissionChecker 的 ASK 路径，也不要在这里猜测。
_SAFE_COMMANDS = frozenset({
    "ls",
    "ls -a",
    "ls -la",
    "dir",
    "pwd",
    "whoami",
    "hostname",
    "date",
    "uptime",
    "git status",
    "git status --short",
    "git status --porcelain",
    "git diff",
    "git diff --stat",
    "git branch",
    "git branch --show-current",
    "git remote",
    "git remote -v",
    "go version",
    "node -v",
    "npm -v",
    "python --version",
    "python -V",
    "pip --version",
    "cargo --version",
    "rustc --version",
    "java -version",
    "java --version",
})


def is_safe_command(command: str) -> bool:
    # 折叠普通空白，避免同一个精确命令仅因多个空格而失配；不做 shell
    # 反引号、变量或引号展开。
    trimmed = " ".join(command.strip().split())
    if not trimmed:
        return False
    for ch in ("|", ";", "&&", ">", "<", "$(", "`", "\n", "\r"):
        if ch in trimmed:
            return False
    return trimmed in _SAFE_COMMANDS


class DangerousCommandDetector:


    def __init__(self, extra_patterns: list[tuple[str, str]] | None = None) -> None:
        self._patterns = list(_DANGEROUS_PATTERNS)
        if extra_patterns:
            for regex_str, reason in extra_patterns:
                self._patterns.append((re.compile(regex_str), reason))


    def detect(self, command: str) -> tuple[bool, str]:
        """Hard block (deny): irreversible, wide-scope commands."""
        for pattern, reason in self._patterns:
            if pattern.search(command):
                return True, reason
        verdict = analyze_command(command)
        if verdict is not None and verdict[0] == "deny":
            return True, verdict[1]
        for seg in _iter_segments(command)[1:]:
            for pattern, reason in self._patterns:
                if pattern.search(seg):
                    return True, reason
        return False, ""

    def detect_risky(self, command: str) -> tuple[bool, str]:
        """Forced confirmation (ask): destructive but common in development.

        Unlike the mode fallback, this ask cannot be auto-approved by
        bypassPermissions, the OS-sandbox shortcut or an allow rule.
        """
        verdict = analyze_command(command)
        if verdict is not None and verdict[0] == "ask":
            return True, verdict[1]
        for pattern, reason in _RISKY_PATTERNS:
            if pattern.search(command):
                return True, reason
        return False, ""
