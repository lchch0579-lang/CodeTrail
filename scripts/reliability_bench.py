"""Produce the CodeTrail reliability numbers (no network, no API keys).

    .venv\\Scripts\\python.exe scripts\\reliability_bench.py \\
        --fuzz-trials 200 --proc-trials 50 --out tmp\\reliability.json

Experiments
  1. Random-interruption fuzz of the real Agent loop + SessionJournal/JSONL
     (TUI persistence protocol, real RemoteServer, and the pre-fix TUI
     protocol as a before/after control).  See tests/reliability_harness.py.
  2. Real process-tree cancellation through the Bash tool, plus timeout
     trials, a shell-only-kill negative control and the daemonized-grandchild
     escape case.  See tests/proctree_harness.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from proctree_harness import run_proc_trials, summarize  # noqa: E402
from reliability_harness import CHECKS, run_fuzz  # noqa: E402


def _fmt_fuzz(name: str, d: dict) -> str:
    n = d["trials"]
    cells = "  ".join(f"{c}={d['passed'][c]}/{n}" for c in CHECKS)
    return (f"[fuzz:{name}] {cells}\n"
            f"    phases={d['phases']}\n"
            f"    raw history needed repair in {d['raw_history_needed_repair']}/{n}; "
            f"fidelity failures by phase={d['fidelity_fail_by_phase']}")


def _fmt_proc(name: str, d: dict) -> str:
    return (f"[proc:{name}] trials={d['trials']} recorded={d['total_recorded_pids']} pids "
            f"{d['pids_recorded_per_trial']}\n"
            f"    trials with survivors: immediate={d['trials_with_any_survivor_immediate']} "
            f"after 1s grace={d['trials_with_any_survivor_after_grace']}; "
            f"surviving pids={d['total_surviving_pids_after_grace']} "
            f"by role={d['survivors_by_role_after_grace']}; cleaned up by harness="
            f"{d['cleaned_up_by_harness']}; errors={len(d['errors'])}; latency={d['latency_s']}")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuzz-trials", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--proc-trials", type=int, default=50)
    ap.add_argument("--timeout-trials", type=int, default=10)
    ap.add_argument("--escape-trials", type=int, default=10)
    ap.add_argument("--control-trials", type=int, default=5)
    ap.add_argument("--skip-fuzz", action="store_true")
    ap.add_argument("--skip-proc", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out: dict = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fuzz": {},
        "proc": {},
    }
    if not args.skip_fuzz:
        for name, kw in [
            ("tui_fixed", dict(frontend="tui")),
            ("remote_fixed", dict(frontend="remote")),
            ("tui_prefix", dict(frontend="tui", sync_on_exit=False, torn_tail_fix=False)),
        ]:
            t0 = time.monotonic()
            s = await run_fuzz(args.fuzz_trials, args.seed0, **kw)
            d = s.to_dict()
            d["seconds"] = round(time.monotonic() - t0, 1)
            out["fuzz"][name] = d
            print(_fmt_fuzz(name, d), flush=True)
    if not args.skip_proc:
        for name, n, mode, trig, control in [
            ("cancel_tree", args.proc_trials, "tree", "cancel", False),
            ("timeout_tree", args.timeout_trials, "tree", "timeout", False),
            ("control_shell_only_kill", args.control_trials, "tree", "cancel", True),
            ("escape_daemonized_grandchild", args.escape_trials, "escape", "cancel", False),
        ]:
            if n <= 0:
                continue
            d = summarize(await run_proc_trials(n, mode, trig, control=control))
            out["proc"][name] = d
            print(_fmt_proc(name, d), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
