from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from codetrail.io_utils import atomic_write_text


def test_atomic_write_text_replaces_content_and_preserves_mode(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("old", encoding="utf-8")
    os.chmod(path, 0o640)
    original_mode = path.stat().st_mode & 0o777

    atomic_write_text(path, "new content")

    assert path.read_text(encoding="utf-8") == "new content"
    assert path.stat().st_mode & 0o777 == original_mode
    assert list(tmp_path.glob(".state.json.*.tmp")) == []


def test_atomic_write_text_cleans_up_when_replace_fails(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("original", encoding="utf-8")

    with patch("codetrail.io_utils.os.replace", side_effect=OSError("busy")):
        with pytest.raises(OSError, match="busy"):
            atomic_write_text(path, "replacement")

    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.glob(".state.json.*.tmp")) == []
