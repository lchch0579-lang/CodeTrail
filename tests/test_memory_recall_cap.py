"""记忆召回上限在代码里生效：选择器多选时截断到 5 条、保序、忽略未知名字。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from codetrail.memory.recall import (
    MAX_RECALLED_MEMORIES,
    _select_relevant_memories,
    find_relevant_memories,
    scan_memory_files,
)


def _write_memories(mem_dir: Path, n: int) -> list[str]:
    mem_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(n):
        name = f"m{i:02d}.md"
        (mem_dir / name).write_text(
            f"---\nname: m{i}\ndescription: memory {i}\ntype: project\n---\nbody {i}\n",
            encoding="utf-8",
        )
        names.append(name)
    return names


def _selector_returning(names: list[str]):
    async def selector(system: str, user: str) -> str:
        return json.dumps({"selected_memories": names})

    return selector


@pytest.mark.asyncio
async def test_selector_overflow_is_truncated_in_order(tmp_path: Path) -> None:
    mem_dir = tmp_path / "proj"
    names = _write_memories(mem_dir, 8)
    # 选择器无视 "up to 5" 选了 8 条，夹带一个不存在的名字
    chosen = [names[7], "ghost.md", names[0], names[3], names[5], names[1], names[2], names[4]]

    picked = await _select_relevant_memories(
        "q", scan_memory_files(mem_dir, "project"), None, _selector_returning(chosen)
    )
    assert MAX_RECALLED_MEMORIES == 5
    assert picked == [names[7], names[0], names[3], names[5], names[1]]

    result = await find_relevant_memories(
        "q", None, mem_dir, None, None, _selector_returning(chosen)
    )
    assert [Path(r.path).name for r in result] == [names[7], names[0], names[3], names[5], names[1]]


@pytest.mark.asyncio
async def test_absolute_paths_from_manifest_are_accepted_and_deduped(tmp_path: Path) -> None:
    """清单里给模型看的是绝对路径；模型照抄绝对路径以前会被当成未知名字全部丢掉。"""
    mem_dir = tmp_path / "proj"
    names = _write_memories(mem_dir, 3)
    headers = {h.filename: h for h in scan_memory_files(mem_dir, "project")}
    abs0 = headers[names[0]].file_path
    abs2 = headers[names[2]].file_path

    result = await find_relevant_memories(
        "q", None, mem_dir, None, None,
        _selector_returning([abs2, names[2], abs0, "nope.md"]),
    )
    assert [r.path for r in result] == [abs2, abs0]


@pytest.mark.asyncio
async def test_bad_selector_output_returns_empty(tmp_path: Path) -> None:
    mem_dir = tmp_path / "proj"
    _write_memories(mem_dir, 2)

    async def broken(system: str, user: str) -> str:
        return "not json"

    assert await find_relevant_memories("q", None, mem_dir, None, None, broken) == []
