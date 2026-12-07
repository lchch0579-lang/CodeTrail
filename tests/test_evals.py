from __future__ import annotations

import pytest

from codetrail.evals import render_eval_report, run_builtin_evals


@pytest.mark.asyncio
async def test_builtin_offline_evals_pass() -> None:
    report = await run_builtin_evals()

    assert report.ok is True
    assert report.passed == 4
    assert report.failed == 0
    assert "4 passed, 0 failed" in render_eval_report(report)
