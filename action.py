"""Action layer for the cognitive agent.

Responsibilities
----------------
* Execute an MCP tool via the mcp_server.py stdio transport.
* Return the raw result text and its byte size.
* The orchestrator (agent.py) decides whether to store large results as artifacts.

Transport: stdio via the `mcp` Python library (ClientSession + stdio_client).
No tool dispatch is re-implemented here — the MCP server owns that.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import agent_log
from schemas import ActionInput, ActionOutput

_SERVER_SCRIPT = str(Path(__file__).parent / "mcp_server.py")


# ---------------------------------------------------------------------------
# Async MCP call (runs in its own event loop per call)
# ---------------------------------------------------------------------------

async def _call_tool_async(tool_name: str, tool_args: dict) -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=[_SERVER_SCRIPT],
        env=None,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, tool_args)

            parts: list[str] = []
            for content_block in result.content:
                if hasattr(content_block, "text") and content_block.text:
                    parts.append(content_block.text)
            if not parts:
                # Fallback: JSON-dump the entire result object
                try:
                    parts.append(json.dumps(result.model_dump(), ensure_ascii=False))
                except Exception:
                    parts.append(str(result))
            return "\n".join(parts)


def _run_async(coro) -> str:
    """Run an async coroutine synchronously, handling any existing event loop."""
    try:
        # No running loop — standard path
        return asyncio.run(coro)
    except RuntimeError:
        # Already inside an event loop (e.g. Jupyter / nest_asyncio situations)
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run(inp: ActionInput) -> ActionOutput:
    """Call an MCP tool and return the raw result."""
    args_preview = json.dumps(inp.tool_args, ensure_ascii=False)[:200]
    agent_log.info("action", "MCP call start", tool=inp.tool_name, args=args_preview)
    try:
        with agent_log.Timer(f"action.{inp.tool_name}") as t:
            raw = _run_async(_call_tool_async(inp.tool_name, inp.tool_args))
    except Exception as exc:
        agent_log.error(
            "action",
            f"MCP tool '{inp.tool_name}' raised",
            exc=exc,
            args=args_preview,
        )
        agent_log.bump("action.error")
        raw = f"[action error] {type(exc).__name__}: {exc}"
        size = len(raw.encode("utf-8"))
        return ActionOutput(raw=raw, size_bytes=size)
    size = len(raw.encode("utf-8"))
    agent_log.info(
        "action",
        "MCP call ok",
        tool=inp.tool_name,
        duration_ms=t.duration_ms,
        size_bytes=size,
    )
    return ActionOutput(raw=raw, size_bytes=size)
