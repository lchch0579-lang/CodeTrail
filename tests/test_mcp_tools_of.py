"""mcp_tools_of 按类型和服务器名找工具，不被名字前缀误导。"""
from types import SimpleNamespace

from codetrail.mcp.tool_wrapper import MCPToolWrapper, mcp_tools_of


def _wrapper(server, tool):
    w = MCPToolWrapper.__new__(MCPToolWrapper)   # 不连真实服务器
    w._server_name = server
    w._tool_def = SimpleNamespace(name=tool)
    w.name = f"mcp_{server}_{tool}"
    return w


def test_groups_by_server_not_prefix():
    a1, ab1 = _wrapper("a", "x"), _wrapper("a_b", "y")
    fake = SimpleNamespace(name="mcp_a_fake")          # 名字像 MCP，但不是
    tools = [a1, ab1, fake]
    assert mcp_tools_of(tools, "a") == [a1]
    assert mcp_tools_of(tools, "a_b") == [ab1]
    assert mcp_tools_of(tools, "c") == []
