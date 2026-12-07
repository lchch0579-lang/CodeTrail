"""Random-interruption fuzz over the real Agent loop + JSONL persistence.

CI-sized by default; the reported numbers come from
``scripts/reliability_bench.py``.  Trial count: ``CODETRAIL_FUZZ_TRIALS``
(default 25 per frontend).
"""

from __future__ import annotations

import os

import pytest
from reliability_harness import CHECKS, run_fuzz, validate_wire

from codetrail.conversation import Message, ToolResultBlock, ToolUseBlock

TRIALS = int(os.environ.get("CODETRAIL_FUZZ_TRIALS", "25"))


def test_validator_rejects_broken_pairing() -> None:
    """The validator must be able to fail, otherwise 100% means nothing."""
    use = Message(role="assistant", content="", tool_uses=[ToolUseBlock("t1", "X", {})])
    dangling = [Message(role="user", content="hi"), use, Message(role="user", content="next")]
    orphan = [Message(role="user", content="", tool_results=[ToolResultBlock("zz", "r")])]
    late = [use, Message(role="user", content="text"),
            Message(role="user", content="", tool_results=[ToolResultBlock("t1", "r")])]
    double = [use, Message(role="user", content="", tool_results=[
        ToolResultBlock("t1", "r"), ToolResultBlock("t1", "r")])]
    ok = [use, Message(role="user", content="", tool_results=[ToolResultBlock("t1", "r")])]
    for broken in (dangling, orphan, late, double):
        assert validate_wire(broken), broken
    assert validate_wire(ok) == []


@pytest.mark.timeout(600)
@pytest.mark.parametrize("frontend", ["tui", "remote"])
async def test_random_interruptions_keep_pairing_and_persistence(frontend: str) -> None:
    summary = await run_fuzz(TRIALS, seed0=0, frontend=frontend)
    failures = {c: summary.trials - summary.passed[c] for c in CHECKS}
    assert all(v == 0 for v in failures.values()), summary.to_dict()
    # sanity: the fuzz actually hit the interesting phases
    assert {"mid_stream", "parallel_read_tool", "sequential_tool_before_effect"} <= set(summary.phases)
    assert summary.raw_history_needed_repair > 0


@pytest.mark.timeout(600)
async def test_pre_fix_protocol_is_detected_as_data_loss() -> None:
    """Negative control: the pre-fix TUI protocol (no journal sync on cancel,
    no torn-tail close) must be caught by b_fidelity / d_append."""
    summary = await run_fuzz(TRIALS, seed0=0, frontend="tui", sync_on_exit=False,
                             torn_tail_fix=False)
    assert summary.passed["a"] == summary.trials  # pairing itself still holds
    assert summary.passed["b_fidelity"] < summary.trials
    assert summary.passed["d_append"] < summary.trials
