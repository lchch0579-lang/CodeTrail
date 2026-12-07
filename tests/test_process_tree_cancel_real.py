"""Real (not mocked) process-tree cancellation through the Bash tool.

Spawns shell -> python child -> python grandchild, cancels the Agent task the
way the TUI does, and checks every recorded PID is gone.  Trial count:
``CODETRAIL_PROC_TRIALS`` (default 3).  Larger runs:
``scripts/reliability_bench.py``.
"""

from __future__ import annotations

import os
import shutil
import sys

import pytest
from proctree_harness import run_proc_trial, run_proc_trials, summarize

TRIALS = int(os.environ.get("CODETRAIL_PROC_TRIALS", "3"))

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("CODETRAIL_SKIP_REAL_PROC") == "1",
        reason="real process tests disabled by CODETRAIL_SKIP_REAL_PROC=1",
    ),
    pytest.mark.skipif(
        os.name == "nt" and shutil.which("taskkill") is None,
        reason="taskkill not available",
    ),
    pytest.mark.skipif(
        os.name != "nt" and not hasattr(os, "killpg"),
        reason="no process groups on this platform",
    ),
    pytest.mark.skipif(sys.platform == "emscripten", reason="no subprocesses"),
]


@pytest.mark.timeout(300)
async def test_cancel_kills_child_and_grandchild() -> None:
    trials = await run_proc_trials(TRIALS, "tree", "cancel")
    s = summarize(trials)
    assert not s["errors"], s
    assert s["pids_recorded_per_trial"] == {"child": TRIALS, "grandchild": TRIALS, "shell": TRIALS}
    assert s["trials_with_any_survivor_immediate"] == 0, s


@pytest.mark.timeout(120)
async def test_timeout_kills_child_and_grandchild() -> None:
    t = await run_proc_trial("tree", "timeout")
    assert not t.error, t
    assert t.survivors_immediate == [], t


@pytest.mark.timeout(120)
async def test_harness_detects_survivors_with_shell_only_kill() -> None:
    """Negative control: a naive proc.kill() leaves the descendants alive."""
    t = await run_proc_trial("tree", "cancel", control=True)
    assert {"child", "grandchild"} <= set(t.survivors_after_grace), t
    assert not t.error, t  # harness cleaned them up


@pytest.mark.timeout(120)
async def test_daemonized_grandchild_is_a_known_limitation() -> None:
    """A grandchild that detaches and loses its parent escapes taskkill /T and
    killpg.  Only the in-tree processes are asserted; the escapee (if any) is
    cleaned up by the harness."""
    t = await run_proc_trial("escape", "cancel")
    assert not t.error, t
    assert not ({"shell", "sleeper"} & set(t.survivors_immediate)), t
