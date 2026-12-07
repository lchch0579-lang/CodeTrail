
from __future__ import annotations

import re
from contextvars import ContextVar
from pathlib import Path

from pydantic import BaseModel, Field

from codetrail.secret_guard import get_policy, is_secret_path
from codetrail.tools.base import SKIP_DIRS, Tool, ToolResult

# Opt-in (tool_contract_hardening): when set for the current call, an existing
# regular file is searched directly instead of being treated as an empty
# directory. A context variable keeps the shared registry instance unchanged,
# so an Agent with the flag off never inherits the behaviour.
GREP_ACCEPTS_FILE_PATH: ContextVar[bool] = ContextVar("grep_accepts_file_path", default=False)


class Params(BaseModel):
    pattern: str = Field(description="Regex pattern to search for")
    path: str = Field(default=".", description="Base directory to search from")
    include: str = Field(default="", description="Glob filter for filenames (e.g. '*.py')")


class Grep(Tool):
    name = "Grep"
    description = "Search file contents using a regex pattern, returning file:line:content matches."
    params_model = Params
    category = "read"
    is_concurrency_safe = True


    async def execute(self, params: Params) -> ToolResult:
        base = Path(params.path)
        if not base.exists():
            return ToolResult(output=f"Error: path not found: {params.path}", is_error=True)

        try:
            regex = re.compile(params.pattern)
        except re.error as e:
            return ToolResult(output=f"Error: invalid regex: {e}", is_error=True)

        glob_pattern = params.include if params.include else "**/*"
        if not glob_pattern.startswith("**/"):
            glob_pattern = "**/" + glob_pattern

        single_file = GREP_ACCEPTS_FILE_PATH.get() and base.is_file()
        if GREP_ACCEPTS_FILE_PATH.get() and not single_file and not base.is_dir():
            return ToolResult(
                output="PATH_KIND_MISMATCH: Grep expects a regular file or directory",
                is_error=True,
            )
        files = [base] if single_file else sorted(base.glob(glob_pattern))

        # 目录搜索不读 .env / 私钥这类文件：权限层只看得到 path 参数，
        # 拦不住“搜整个仓库顺带把 .env 的内容带出来”。显式把 path 指向
        # 这类文件时由权限层询问。
        skip_secrets = not single_file and get_policy().ask_for_secret_files
        skipped_secret = 0
        results: list[str] = []
        for file_path in files:
            if not file_path.is_file():
                continue
            if any(part in SKIP_DIRS for part in file_path.parts):
                continue
            if skip_secrets and is_secret_path(file_path.name):
                skipped_secret += 1
                continue
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except (OSError, UnicodeDecodeError):
                continue
            for line_num, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    rel = file_path.name if single_file else file_path.relative_to(base)
                    results.append(f"{rel}:{line_num}:{line}")

        note = (
            f"\n({skipped_secret} secret-looking file(s) such as .env were not searched; "
            "pass the file itself as path to request permission.)"
            if skipped_secret else ""
        )
        if not results:
            return ToolResult(output="No matches found." + note)
        return ToolResult(output="\n".join(results) + note)
