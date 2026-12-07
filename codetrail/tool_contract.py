"""Opt-in tool contract hardening (config ``tool_contract_hardening``, default off).

Fixes three tool/environment contracts observed in the SWE-bench Lite audit:

1. Execution namespace: when Bash runs in a container whose repository root
   differs from the host checkout, a simple leading ``cd <host root>`` is mapped
   to the execution root, ambiguous host paths are rejected with actionable
   feedback, and Runtime-generated headers show the model-visible root.
2. Grep path kind: an existing regular file is searched directly instead of
   silently returning "No matches found." (see ``codetrail.tools.grep``).
3. Test runner availability: explicit "pytest not found" style diagnostics are
   annotated as TEST_RUNNER_UNAVAILABLE, with repository entry points listed as
   hints only. No command is guessed, substituted or executed.

Deterministic: no subprocesses and no model calls. Telemetry is emitted as
side-channel ``ContractEvent`` objects, never as synthetic tool results.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codetrail.tools.base import ToolResult

# Repository metadata that hints at how tests are run. Presence only; never
# treated as proof that the runner works.
_ENTRYPOINT_FILES = (
    "tests/runtests.py",
    "manage.py",
    "tox.ini",
    "pyproject.toml",
    "pytest.ini",
    "package.json",
)
# Generated status/error headers of file tools. Only these first lines are
# namespace-mapped; numbered file text, diffs and matches are never rewritten.
_RUNTIME_HEADERS = (
    "Updated ",
    "Successfully wrote to ",
    "Error: file not found:",
    "Error: path not found:",
    "Error: not a file:",
    "Error reading file:",
    "Error writing file:",
)
_FILE_TOOLS = ("ReadFile", "WriteFile", "EditFile", "Grep", "Glob")


@dataclass(frozen=True)
class ContractEvent:
    """Safe telemetry: small enums/counts/canonical roots, never command text or output."""

    event_type: str
    turn: int
    tool_name: str
    tool_use_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    original_category: str = ""
    action_taken: str = ""


@dataclass(frozen=True)
class WorkspaceNamespace:
    """Where the repository lives for the Runtime, the model and the executor."""

    internal_repo_root: str
    model_visible_repo_root: str
    execution_repo_root: str
    execution_mode: str = "local"  # "local" or "container"

    @classmethod
    def local(cls, root: str) -> WorkspaceNamespace:
        root = str(root)
        return cls(root, root, root, "local")

    @classmethod
    def container(cls, host_root: str, container_root: str) -> WorkspaceNamespace:
        return cls(str(host_root), container_root, container_root, "container")

    def prepare_bash(self, command: str) -> tuple[str, str | None]:
        """Map one simple leading ``cd <host root>[/sub]`` to the execution root.

        Never rewrites scripts, arbitrary occurrences, unknown absolute paths,
        expansions or traversal; those cases return HOST_PATH_REJECTED.
        """
        if self.execution_mode != "container":
            return command, None
        match = re.match(
            r"""^\s*cd\s+(?:--\s+)?(?P<arg>"[^"\n]*"|'[^'\n]*'|[^\s;&|<>]+)""", command
        )
        if not match:
            return command, None
        token = match["arg"]
        quoted = token[:1] in ('"', "'")
        path = token[1:-1] if quoted else token
        roots = (
            self.internal_repo_root.rstrip("/\\"),
            self.internal_repo_root.replace("\\", "/").rstrip("/"),
        )
        root = next(
            (r for r in roots if path == r or path.startswith(r + "/") or path.startswith(r + "\\")),
            None,
        )
        if root is None:
            return command, None
        suffix = path[len(root):].replace("\\", "/")
        trailing = command[match.end():]
        unsafe = (
            any(c in path for c in "$`\n\r*?[]")
            or ".." in suffix.split("/")
            or (trailing and trailing[0] not in " \t;&|")
            or ("\\" in path and not quoted)
        )
        if unsafe:
            return command, "HOST_PATH_REJECTED"
        replacement = shlex.quote(self.execution_repo_root.rstrip("/") + suffix)
        # Quote even shell-simple paths so the mapping is explicit in the transcript.
        if not replacement.startswith("'"):
            replacement = "'" + replacement + "'"
        return (
            command[: match.start("arg")] + replacement + command[match.end("arg"):],
            "HOST_PATH_CANONICALIZED",
        )

    def runtime_text(self, text: str) -> str:
        """Map the host root in Runtime-owned metadata ONLY (never user/repo content)."""
        if self.execution_mode != "container":
            return text
        return re.sub(
            re.escape(self.internal_repo_root.rstrip("/\\")) + r"(?=$|[/\\\s'\":])",
            lambda _: self.model_visible_repo_root.rstrip("/"),
            text,
        )


def grep_path_kind(
    raw: str, internal_root: str, scoped: bool = False, execution_root: str | None = None
) -> str:
    """Classify a Grep ``path`` as file/directory/missing/outside/unsupported."""
    root = Path(internal_root).resolve()
    if execution_root and (raw == execution_root or raw.startswith(execution_root.rstrip("/") + "/")):
        raw = str(root) + raw[len(execution_root):]
    path = Path(raw)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if scoped and not path.is_relative_to(root):
        return "outside"
    if not path.exists():
        return "missing"
    if path.is_file():
        return "file"
    if path.is_dir():
        return "directory"
    return "unsupported"


def runner_missing(command: str, output: str) -> str | None:
    """Correlate a test-runner invocation with an explicit "not available" diagnostic.

    Not a generic traceback classifier: a missing project module, a failing
    assertion, an expected-negative test or echoed text is not sufficient.
    """
    start = r"(?:^|&&|;|\|\|)\s*"
    module = re.search(start + r"(?:[\w/.-]*/)?python[\d.]*\s+-m\s+([\w.]+)\b", command)
    if module:
        requested = module[1]
        if requested in ("pytest", "sympy.testing.runtests"):
            # A module loader can report an unavailable parent package.
            names = [requested] + (
                ["sympy.testing"] if requested.startswith("sympy.testing.") else []
            )
            loader_error = re.search(
                r"(?m)^(?:/[^\n:]+|python[\d.]*): "
                r"(?:Error while finding module specification[^\n]*|No module named[^\n]*)",
                output,
            )
            for name in names:
                if loader_error and re.search(
                    r"No module named ['\"]?" + re.escape(name) + r"(?:['\"\s)]|$)", output
                ):
                    return "pytest module" if requested == "pytest" else requested
    if re.search(start + r"(?:[\w/.-]*/)?pytest\b", command) and re.search(
        r"(?m)^(?:.*(?:bash|sh): (?:line \d+: |\d+: )?)?(?:[^\n: ]*/)?pytest: "
        r"(?:command not found|not found)\s*$",
        output,
    ):
        return "pytest executable"
    return None


class ContractLayer:
    """Argument preparation before, and result annotation after, tool execution."""

    def __init__(self, namespace: WorkspaceNamespace, enabled: bool = True) -> None:
        self.namespace = namespace
        self.enabled = enabled

    def event(
        self, kind: str, tool: str, tool_id: str, turn: int, category: str, action: str, **metadata: Any
    ) -> ContractEvent:
        # Metadata is caller-selected small enums, counts or canonical roots;
        # never arguments, command text, credentials, environment or raw output.
        return ContractEvent(kind, turn, tool, tool_id, dict(metadata), category, action)

    def capabilities(self) -> dict[str, Any]:
        root = Path(self.namespace.internal_repo_root).resolve()
        entries = []
        for name in _ENTRYPOINT_FILES:
            path = root / name
            if path.is_file() and path.resolve().is_relative_to(root):
                entries.append({"path": name, "status": "DETECTED_ENTRYPOINT"})
        return {"pytest_executable": "UNKNOWN", "pytest_module": "UNKNOWN", "entrypoints": entries}

    def prepare(
        self, tool: str, arguments: dict[str, Any], tool_id: str, turn: int
    ) -> tuple[dict[str, Any], ToolResult | None, list[ContractEvent]]:
        """Return (arguments to execute, rejection result or None, events)."""
        args = dict(arguments)
        events: list[ContractEvent] = []
        if not self.enabled:
            return args, None, events
        if tool == "Bash" and isinstance(args.get("command"), str):
            command, action = self.namespace.prepare_bash(args["command"])
            if action:
                events.append(self.event(
                    action, tool, tool_id, turn, "host path used in container",
                    "canonicalize" if action == "HOST_PATH_CANONICALIZED" else "reject",
                    canonical_root=self.namespace.execution_repo_root,
                ))
                if action == "HOST_PATH_REJECTED":
                    return args, ToolResult(
                        "HOST_PATH_NOT_VISIBLE_IN_EXECUTION_ENV: use canonical workspace root "
                        + self.namespace.execution_repo_root
                        + " and a literal repository-relative path.",
                        True,
                    ), events
                args["command"] = command
        return args, None, events

    def finish(
        self, tool: str, args: dict[str, Any], result: ToolResult, tool_id: str, turn: int
    ) -> tuple[ToolResult, list[ContractEvent]]:
        """Annotate a result with explicit contract feedback; ``is_error`` is preserved."""
        if not self.enabled:
            return result, []
        events: list[ContractEvent] = []
        output = result.output
        ns = self.namespace
        if tool == "Bash":
            # Compound scripts are not parsed; a failed cd to the host root is
            # reported after execution instead.
            if ns.execution_mode == "container" and re.search(
                r"(?m)^(?:bash|sh): (?:line \d+: |\d+: )?cd: "
                + re.escape(ns.internal_repo_root.rstrip("/"))
                + r"(?:/[^\n:]*)?: No such file or directory\s*$",
                output,
            ):
                events.append(self.event(
                    "HOST_PATH_REJECTED", tool, tool_id, turn, "host path used in container",
                    "post-execution actionable feedback; complex shell not rewritten",
                    canonical_root=ns.execution_repo_root, phase="result",
                ))
                output += (
                    "\n[contract] HOST_PATH_NOT_VISIBLE_IN_EXECUTION_ENV: canonical workspace root = "
                    + ns.execution_repo_root
                    + ". Use repository-relative paths; complex shell code was not rewritten."
                )
            missing = runner_missing(args.get("command", ""), output)
            if missing:
                events.append(self.event(
                    "TEST_RUNNER_UNAVAILABLE", tool, tool_id, turn, "requested test runner unavailable",
                    "annotate result", runner=missing, status="UNAVAILABLE", shell_is_error=result.is_error,
                ))
                output += "\n[contract] TEST_RUNNER_UNAVAILABLE: " + missing + ". No alternative command was executed."
                entries = self.capabilities()["entrypoints"]
                if entries:
                    output += (
                        "\nDetected repository test entry points/configuration "
                        "(DETECTED_ENTRYPOINT, not proven runnable): "
                        + ", ".join(e["path"] for e in entries)
                    )
                    events.append(self.event(
                        "TEST_RUNNER_HINTED", tool, tool_id, turn, "repository metadata", "hint only",
                        entrypoints=entries,
                    ))
        elif tool in _FILE_TOOLS:
            first, sep, rest = output.partition("\n")
            if first.startswith(_RUNTIME_HEADERS):
                output = ns.runtime_text(first) + sep + rest
        return ToolResult(output, result.is_error), events
