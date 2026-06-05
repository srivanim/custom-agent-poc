"""
agent_sdk_compat.py — now just a thin re-export of the real SDK.
The official claude-agent-sdk is installed, so this is no longer needed
as a shim. Kept for import compatibility.
"""
from claude_agent_sdk import (  # noqa: F401
    ClaudeAgentOptions,
    AssistantMessage,
    ResultMessage,
    query,
    tool,
    create_sdk_mcp_server,
)

__all__ = [
    "ClaudeAgentOptions",
    "AssistantMessage",
    "ResultMessage",
    "query",
    "tool",
    "create_sdk_mcp_server",
]
