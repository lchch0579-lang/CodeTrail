from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from codetrail.__main__ import _select_tui_driver, main


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [([], False), (["--yes"], True)],
)
def test_prompt_mode_requires_explicit_yes_for_auto_approval(
    tmp_path, monkeypatch, extra_args: list[str], expected: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["codetrail", "-p", "test", *extra_args])
    config = SimpleNamespace(permission_mode="default", raw_hooks=[])
    run_prompt = AsyncMock()

    with (
        patch("codetrail.__main__.load_config", return_value=config),
        patch("codetrail.__main__.load_hooks", return_value=[]),
        patch("codetrail.__main__._run_prompt", run_prompt),
    ):
        main()

    assert run_prompt.await_count == 1
    assert run_prompt.await_args.kwargs["auto_approve"] is expected


def test_tui_uses_textual_native_driver_by_default() -> None:
    assert _select_tui_driver(False) is None


def test_no_alt_screen_driver_is_explicit_compatibility_mode() -> None:
    from codetrail.driver import NoAltScreenDriver

    assert _select_tui_driver(True) is NoAltScreenDriver
