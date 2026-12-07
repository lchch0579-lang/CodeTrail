from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codetrail.tools.bash import Bash, Params


@pytest.mark.asyncio
async def test_nonzero_exit_code_is_an_error() -> None:
    command = f'"{sys.executable}" -c "import sys; sys.exit(7)"'
    result = await Bash().execute(Params(command=command))

    assert result.is_error is True
    assert "Exit code 7" in result.output


@pytest.mark.asyncio
async def test_cancellation_terminates_the_process_tree() -> None:
    process = MagicMock()
    process.returncode = None

    async def communicate_forever():
        await asyncio.Future()

    process.communicate = communicate_forever
    terminate = AsyncMock()

    with (
        patch(
            "codetrail.tools.bash.asyncio.create_subprocess_shell",
            AsyncMock(return_value=process),
        ),
        patch("codetrail.tools.bash._terminate_process_tree", terminate),
    ):
        task = asyncio.create_task(
            Bash().execute(Params(command="long-running"))
        )
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    terminate.assert_awaited_once_with(process)


@pytest.mark.asyncio
async def test_grep_no_match_exit_code_is_not_an_error() -> None:
    # 直接验证跨平台的退出码语义，不依赖系统是否安装 grep。
    from codetrail.tools.bash import _interpret_exit_code

    assert _interpret_exit_code("grep missing file.txt", 1) is False
    assert _interpret_exit_code("grep missing file.txt", 2) is True
