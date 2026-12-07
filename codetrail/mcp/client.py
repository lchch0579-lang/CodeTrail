from __future__ import annotations

import asyncio
import logging
import os
from contextlib import AsyncExitStack
from typing import Any

import httpx
from mcp import ClientSession, types
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from codetrail.config import MCPServerConfig, build_child_env, resolve_env_vars

logger = logging.getLogger(__name__)


class MCPToolTimeoutError(Exception):
    """单次 MCP 工具调用超时；调用已被取消，会话本身仍可继续使用。"""

    def __init__(self, server: str, tool: str, timeout: float) -> None:
        super().__init__(
            f"MCP tool '{tool}' on server '{server}' timed out after {timeout:g}s"
        )
        self.server = server
        self.tool = tool
        self.timeout = timeout


class MCPClient:
    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self.name = config.name
        self._session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None
        self._alive = False
        # 存储 MCP 服务器的 InitializeResult，用于提取 instructions 等元信息
        self._init_result: types.InitializeResult | None = None


    @property
    def is_alive(self) -> bool:
        return self._alive

    @property
    def instructions(self) -> str:
        """返回 MCP 服务器的 instructions（来自 InitializeResult）。"""
        if self._init_result is not None and self._init_result.instructions:
            return self._init_result.instructions
        return ""


    async def connect(self) -> None:
        if self._alive:
            return

        self._stack = AsyncExitStack()
        await self._stack.__aenter__()

        try:
            if self.config.is_stdio:
                read, write = await self._connect_stdio()
            else:
                read, write = await self._connect_http()

            session = await self._stack.enter_async_context(
                ClientSession(read, write)
            )
            # 保存 InitializeResult，后续可从中提取 instructions
            self._init_result = await session.initialize()
            self._session = session
            self._alive = True
            logger.info("MCP server '%s' connected", self.name)
        except Exception:
            await self._cleanup_stack()
            raise


    async def _connect_stdio(self) -> tuple[Any, Any]:
        assert self._stack is not None
        assert self.config.command is not None

        params = StdioServerParameters(
            command=self.config.command,
            args=self.config.args,
            env=build_child_env(self.config.env),
        )
        devnull = open(os.devnull, "w")
        self._stack.callback(devnull.close)
        read, write = await self._stack.enter_async_context(
            stdio_client(params, errlog=devnull)
        )
        return read, write

    async def _connect_http(self) -> tuple[Any, Any]:
        assert self._stack is not None
        assert self.config.url is not None

        resolved_headers = {
            k: resolve_env_vars(v) for k, v in self.config.headers.items()
        }
        if self.config.transport == "sse":
            result = await self._stack.enter_async_context(
                sse_client(self.config.url, headers=resolved_headers)
            )
            return result[0], result[1]

        http_client = httpx.AsyncClient(
            headers=resolved_headers,
            follow_redirects=True,
        )
        await self._stack.enter_async_context(http_client)

        result = await self._stack.enter_async_context(
            streamable_http_client(self.config.url, http_client=http_client)
        )
        read, write = result[0], result[1]
        return read, write


    async def list_tools(self) -> list[types.Tool]:
        assert self._session is not None
        result = await self._session.list_tools()
        return list(result.tools)


    @property
    def call_timeout(self) -> float:
        return float(getattr(self.config, "timeout", 0) or 0)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        timeout: float | None = None,
    ) -> types.CallToolResult:
        """调用 MCP 工具，超时（秒，None 用服务器配置，<=0 不限时）后取消请求。

        取消发生在等待响应处：SDK 在 finally 里撤掉这次请求的响应流，迟到的
        响应会被丢弃，同一会话上的后续调用不受影响。服务器端可能仍在执行。
        """
        assert self._session is not None
        limit = self.call_timeout if timeout is None else timeout
        if limit <= 0:
            return await self._session.call_tool(name, arguments)
        try:
            return await asyncio.wait_for(
                self._session.call_tool(name, arguments), timeout=limit
            )
        except asyncio.TimeoutError as e:
            raise MCPToolTimeoutError(self.name, name, limit) from e

    async def close(self) -> None:
        self._alive = False
        self._session = None
        await self._cleanup_stack()

    async def _cleanup_stack(self) -> None:
        if self._stack is not None:
            try:
                await self._stack.__aexit__(None, None, None)
            except RuntimeError as e:
                if "cancel scope" in str(e):
                    logger.debug("Cancel scope cleanup (expected during shutdown): %s", e)
                else:
                    raise
            except Exception:
                logger.debug("Error closing stack for '%s'", self.name, exc_info=True)
            self._stack = None
