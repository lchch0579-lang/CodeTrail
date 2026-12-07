"""Real process-tree cancellation trials for the Bash tool.

Shared by ``tests/test_process_tree_cancel_real.py`` and
``scripts/reliability_bench.py``.  Each trial runs the *real* Agent loop with a
scripted model that issues one ``Bash`` tool call.  The command starts a
python "child" that spawns a python "grandchild" sleeper; both record their
PIDs.  Once all PIDs are recorded, the frontend task is cancelled exactly the
way ``CodeTrailApp.action_cancel`` does (``task.cancel()``), which reaches
``Bash.execute`` -> ``_terminate_process_tree`` (``taskkill /T /F`` on
Windows, ``killpg`` on POSIX).  Afterwards every recorded PID is checked.

Liveness is checked through process handles opened as soon as each PID is
recorded (Windows) so a recycled PID can never be mistaken for a survivor.

``mode="escape"`` is the known limitation: the child daemonizes a grandchild
(detached / new session, std handles closed) and exits, so the grandchild is
no longer in the shell's process tree / process group.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

from codetrail.agent import Agent
from codetrail.client import LLMClient
from codetrail.conversation import ConversationManager
from codetrail.tools import ToolRegistry
from codetrail.tools.base import StreamEnd, TextDelta, ToolCallComplete, ToolCallStart
from codetrail.tools.bash import Bash

IS_WINDOWS = os.name == "nt"

SPAWNER = r'''
import os, subprocess, sys, time
pidfile, mode, level = sys.argv[1], sys.argv[2], int(sys.argv[3])
def record(role):
    with open(pidfile, "a") as f:
        f.write(f"{role} {os.getpid()} {os.getppid()}\n")
        f.flush()
        os.fsync(f.fileno())
if mode == "sleeper":
    record("sleeper")
    time.sleep(120)
elif level == 0:
    record("child")
    args = [sys.executable, __file__, pidfile, mode, "1"]
    if mode == "escape":
        kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.name == "nt":
            kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
        subprocess.Popen(args, **kw)
        sys.exit(0)  # daemonize: the grandchild loses its parent
    subprocess.Popen(args)
    time.sleep(120)
else:
    record("daemon" if mode == "escape" else "grandchild")
    time.sleep(120)
'''


def _base_python() -> str:
    # In a Windows venv sys.executable is a launcher that re-spawns the base
    # interpreter; use the base one so the tree is exactly shell->child->grandchild.
    return getattr(sys, "_base_executable", None) or sys.executable


def _q(path: str) -> str:
    return f'"{path}"'


def build_command(script: Path, pidfile: Path, mode: str) -> str:
    py = _q(_base_python())
    spawn = f"{py} {_q(str(script))} {_q(str(pidfile))} {mode} 0"
    if mode == "escape":
        # The daemonizer exits at once, so keep the shell busy with an
        # in-tree sleeper; the cancel then still hits a running command.
        sleeper = f"{py} {_q(str(script))} {_q(str(pidfile))} sleeper 0"
        sep = " & " if IS_WINDOWS else " ; "
        return spawn + sep + sleeper
    return spawn


# ---------------------------------------------------------------------------
# Process handles / liveness
# ---------------------------------------------------------------------------


class _ProcHandle:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self._h = None
        if IS_WINDOWS:
            import ctypes

            k32 = ctypes.windll.kernel32
            # PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
            self._h = k32.OpenProcess(0x1000 | 0x00100000, False, pid)

    def alive(self) -> bool:
        if IS_WINDOWS:
            import ctypes

            if not self._h:
                return False
            code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(self._h, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        try:
            stat = Path(f"/proc/{self.pid}/stat").read_text()
            return stat.rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return True

    def kill(self) -> None:
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/PID", str(self.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            try:
                os.kill(self.pid, 9)
            except OSError:
                pass

    def close(self) -> None:
        if IS_WINDOWS and self._h:
            import ctypes

            ctypes.windll.kernel32.CloseHandle(self._h)
            self._h = None


# ---------------------------------------------------------------------------
# Trial
# ---------------------------------------------------------------------------


class _BashOnceClient(LLMClient):
    def __init__(self, command: str, timeout: int) -> None:
        self.command = command
        self.timeout = timeout
        self.calls = 0

    async def stream(self, conversation, system="", tools=None):
        self.calls += 1
        if self.calls == 1:
            yield ToolCallStart("Bash", "bash-1")
            yield ToolCallComplete("bash-1", "Bash", {"command": self.command, "timeout": self.timeout})
            yield StreamEnd("tool_use", input_tokens=1, output_tokens=1)
        else:
            yield TextDelta("done")
            yield StreamEnd("end_turn", input_tokens=1, output_tokens=1)


@dataclass
class ProcTrial:
    mode: str
    trigger: str  # "cancel" | "timeout"
    recorded: dict[str, int] = field(default_factory=dict)  # role -> pid
    survivors_immediate: list[str] = field(default_factory=list)
    survivors_after_grace: list[str] = field(default_factory=list)
    cleaned_up: list[str] = field(default_factory=list)
    cancel_latency_s: float = 0.0
    error: str = ""


def _read_pids(pidfile: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    try:
        for line in pidfile.read_text().splitlines():
            parts = line.split()
            if len(parts) == 3:
                out[parts[0]] = (int(parts[1]), int(parts[2]))
    except OSError:
        pass
    return out


async def _kill_shell_only(proc) -> None:
    """Negative control: what a naive ``proc.kill()`` would do.  Not awaiting
    ``proc.wait()`` on purpose: with surviving descendants still holding the
    stdout pipe, asyncio's wait() blocks until they exit."""
    if proc.returncode is None:
        proc.kill()


async def run_proc_trial(mode: str = "tree", trigger: str = "cancel",
                         grace_s: float = 1.0, spawn_timeout_s: float = 20.0,
                         control: bool = False) -> ProcTrial:
    """mode: "tree" (normal child+grandchild) or "escape" (daemonized grandchild).
    trigger: "cancel" (Esc path: task.cancel()) or "timeout" (Bash timeout).
    control=True swaps ``_terminate_process_tree`` for a shell-only kill to show
    the harness does detect survivors."""
    res = ProcTrial(mode=mode + ("-control" if control else ""), trigger=trigger)
    work = Path(tempfile.mkdtemp(prefix="proctree-"))
    script = work / "spawner.py"
    script.write_text(SPAWNER, encoding="utf-8")
    pidfile = work / "pids.txt"
    command = build_command(script, pidfile, mode)
    registry = ToolRegistry()
    registry.register(Bash())
    timeout = 3 if trigger == "timeout" else 300
    client = _BashOnceClient(command, timeout)
    agent = Agent(client, registry, "anthropic", work_dir=str(work))
    conv = ConversationManager()
    conv.add_user_message("run it")
    handles: dict[str, _ProcHandle] = {}

    async def consume() -> None:
        async for _ in agent.run(conv):
            pass

    import contextlib

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch("codetrail.agent.build_system_prompt", lambda **_kw: "proctree"))
        if control:
            stack.enter_context(patch("codetrail.tools.bash._terminate_process_tree", _kill_shell_only))
        task = asyncio.create_task(consume())
        deadline = time.monotonic() + spawn_timeout_s
        want = {"shell", "child", "grandchild"} if mode == "tree" else {"shell", "child", "daemon", "sleeper"}
        while time.monotonic() < deadline:
            pids = _read_pids(pidfile)
            for role, (pid, ppid) in pids.items():
                if role not in handles:
                    handles[role] = _ProcHandle(pid)
                    res.recorded[role] = pid
                if role == "child" and "shell" not in handles:
                    # the child's parent is the shell started by Bash
                    handles["shell"] = _ProcHandle(ppid)
                    res.recorded["shell"] = ppid
            if want <= set(handles):
                break
            if task.done():
                break
            await asyncio.sleep(0.02)
        else:
            res.error = "timed out waiting for PIDs"
        if not want <= set(handles) and not res.error:
            res.error = f"only recorded {sorted(handles)}"

        started = time.monotonic()
        if trigger == "cancel":
            task.cancel()
        try:
            await asyncio.wait_for(task, timeout=60)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # pragma: no cover - reported, not raised
            res.error = res.error or f"{type(exc).__name__}: {exc}"
        res.cancel_latency_s = round(time.monotonic() - started, 3)

    res.survivors_immediate = sorted(r for r, h in handles.items() if h.alive())
    await asyncio.sleep(grace_s)
    res.survivors_after_grace = sorted(r for r, h in handles.items() if h.alive())
    for role in res.survivors_after_grace:
        handles[role].kill()
        res.cleaned_up.append(role)
    await asyncio.sleep(0.2)
    for role in res.cleaned_up:
        if handles[role].alive():
            res.error = (res.error + "; " if res.error else "") + f"could not clean up {role}"
    for h in handles.values():
        h.close()
    try:
        for p in work.iterdir():
            p.unlink()
        work.rmdir()
    except OSError:
        pass
    return res


async def run_proc_trials(n: int, mode: str = "tree", trigger: str = "cancel",
                          control: bool = False) -> list[ProcTrial]:
    return [await run_proc_trial(mode, trigger, control=control) for _ in range(n)]


def summarize(trials: list[ProcTrial]) -> dict:
    lat = sorted(t.cancel_latency_s for t in trials)
    roles = sorted({r for t in trials for r in t.recorded})
    return {
        "trials": len(trials),
        "mode": trials[0].mode if trials else "",
        "trigger": trials[0].trigger if trials else "",
        "pids_recorded_per_trial": {r: sum(r in t.recorded for t in trials) for r in roles},
        "trials_with_any_survivor_immediate": sum(bool(t.survivors_immediate) for t in trials),
        "trials_with_any_survivor_after_grace": sum(bool(t.survivors_after_grace) for t in trials),
        "survivors_by_role_after_grace": {
            r: sum(r in t.survivors_after_grace for t in trials) for r in roles
        },
        "total_recorded_pids": sum(len(t.recorded) for t in trials),
        "total_surviving_pids_after_grace": sum(len(t.survivors_after_grace) for t in trials),
        "cleaned_up_by_harness": sum(len(t.cleaned_up) for t in trials),
        "errors": [t.error for t in trials if t.error],
        "latency_s": {
            "median": lat[len(lat) // 2] if lat else None,
            "max": lat[-1] if lat else None,
        },
    }
