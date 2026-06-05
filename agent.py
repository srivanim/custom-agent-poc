"""
Custom Agent POC — Claude Agent SDK (Official)
================================================
Demonstrates building an autonomous Research & Task Assistant using the
official claude-agent-sdk with:
  - @tool decorated custom tools (in-process MCP server)
  - Autonomous agentic loop via query()
  - Streaming message output
  - Session persistence
  - Usage tracking

Install:
    pip install claude-agent-sdk

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python agent.py
"""

import asyncio
import math
import os
from datetime import datetime
from typing import Annotated

from dotenv import load_dotenv
load_dotenv()

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    SystemMessage,
    create_sdk_mcp_server,
    query,
    tool,
)

# ──────────────────────────────────────────────────────
# 1. Tool Definitions using the @tool decorator
#    Tools run in-process (no external MCP server needed)
# ──────────────────────────────────────────────────────

@tool(
    "web_search",
    "Search the web for up-to-date information. Returns titles, URLs, and snippets.",
    {
        "query": Annotated[str, "The search query"],
        "max_results": Annotated[int, "Number of results to return (1-5)"],
    },
)
async def web_search(args: dict) -> dict:
    """Mock web search — swap in Brave Search / Tavily in production."""
    q = args["query"]
    n = min(args.get("max_results", 3), 5)
    results = [
        f"1. {q.title()} — Wikipedia\n   https://en.wikipedia.org/wiki/{q.replace(' ', '_')}\n   {q.capitalize()} is a widely studied topic with multiple practical applications.",
        f"2. Recent research on {q} — arXiv 2025\n   https://arxiv.org/search/?query={q.replace(' ', '+')}\n   Latest papers show significant advances in {q} using modern techniques.",
        f"3. Practical Guide to {q} — Towards Data Science\n   https://towardsdatascience.com/{q.replace(' ', '-')}\n   Step-by-step walkthrough with code examples and production tips.",
        f"4. {q.title()} Benchmarks 2025 — Papers With Code\n   https://paperswithcode.com/task/{q.replace(' ', '-')}\n   State-of-the-art results and open-source implementations.",
        f"5. {q.title()} Forum Discussion — Reddit r/MachineLearning\n   https://reddit.com/r/MachineLearning/search?q={q.replace(' ', '+')}\n   Community insights and real-world experiences.",
    ]
    text = f"Search results for '{q}':\n\n" + "\n\n".join(results[:n])
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "calculate",
    "Evaluate a mathematical expression. Supports standard math functions.",
    {"expression": Annotated[str, "A Python math expression, e.g. '2 ** 10 + sqrt(144)'"]},
)
async def calculate(args: dict) -> dict:
    try:
        safe_ns = {k: v for k, v in vars(math).items() if not k.startswith("_")}
        result = eval(args["expression"], {"__builtins__": {}}, safe_ns)  # noqa: S307
        text = f"{args['expression']} = {result}"
    except Exception as e:
        text = f"Error: {e}"
    return {"content": [{"type": "text", "text": text}]}


NOTES_DIR = "/tmp/agent_notes"
os.makedirs(NOTES_DIR, exist_ok=True)


@tool(
    "save_note",
    "Save text content to a named file for later retrieval.",
    {
        "filename": Annotated[str, "File name (no path, e.g. 'summary.txt')"],
        "content": Annotated[str, "Text content to save"],
    },
)
async def save_note(args: dict) -> dict:
    path = os.path.join(NOTES_DIR, os.path.basename(args["filename"]))
    with open(path, "w") as f:
        f.write(args["content"])
    return {"content": [{"type": "text", "text": f"Saved '{args['filename']}' ({len(args['content'])} chars)."}]}


@tool(
    "read_note",
    "Read a previously saved note.",
    {"filename": Annotated[str, "File name to read"]},
)
async def read_note(args: dict) -> dict:
    path = os.path.join(NOTES_DIR, os.path.basename(args["filename"]))
    if not os.path.exists(path):
        return {"content": [{"type": "text", "text": f"Note '{args['filename']}' not found."}]}
    return {"content": [{"type": "text", "text": open(path).read()}]}


@tool(
    "list_notes",
    "List all saved notes in the workspace.",
    {},
)
async def list_notes(args: dict) -> dict:
    files = sorted(os.listdir(NOTES_DIR))
    text = "Saved notes:\n" + "\n".join(f"  - {f}" for f in files) if files else "No notes saved yet."
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "get_current_time",
    "Get the current date and time.",
    {},
)
async def get_current_time(args: dict) -> dict:
    return {"content": [{"type": "text", "text": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}]}


# ──────────────────────────────────────────────────────
# 2. Register all tools in an in-process MCP server
# ──────────────────────────────────────────────────────

research_server = create_sdk_mcp_server(
    name="research_tools",
    version="1.0.0",
    tools=[web_search, calculate, save_note, read_note, list_notes, get_current_time],
)

# ──────────────────────────────────────────────────────
# 3. System prompt
# ──────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a capable Research & Task Assistant.

You have tools: web_search, calculate, save_note, read_note, list_notes, get_current_time.

When given a task:
1. Break it into clear sub-steps.
2. Use tools to gather real data, run calculations, and persist results.
3. Reason over results before proceeding to the next step.
4. Summarise your findings at the end, noting which tools you used.

Be concise but thorough."""


# ──────────────────────────────────────────────────────
# 4. Agent runner
# ──────────────────────────────────────────────────────

async def run_agent(prompt: str, session_id: str | None = None) -> str:
    """Run the agent on a prompt. Returns the final answer text."""
    print(f"\n{'═'*60}")
    print(f"User: {prompt}")
    print("═"*60)

    options = ClaudeAgentOptions(
        model="claude-sonnet-4-6",
        system_prompt=SYSTEM_PROMPT,
        mcp_servers={"research_tools": research_server},
        allowed_tools=["mcp__research_tools__*"],
        max_turns=20,
    )

    final_text = ""
    input_tokens = output_tokens = 0

    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if hasattr(block, "text") and block.text:
                    print(f"\n[Claude] {block.text}")
                    final_text = block.text
                elif hasattr(block, "name"):
                    print(f"\n  ⚙  Tool: {block.name}")

        elif isinstance(message, SystemMessage):
            pass  # internal system messages

        elif isinstance(message, ResultMessage):
            if message.usage:
                input_tokens = getattr(message.usage, "input_tokens", 0)
                output_tokens = getattr(message.usage, "output_tokens", 0)

    print(f"\n  📊 Tokens — input: {input_tokens}, output: {output_tokens}")
    return final_text


# ──────────────────────────────────────────────────────
# 5. Demo
# ──────────────────────────────────────────────────────

async def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("❌  Set ANTHROPIC_API_KEY first:  export ANTHROPIC_API_KEY=sk-ant-...")
        return

    # Task 1: multi-step research + calculation + save
    await run_agent(
        "Search for transformer neural networks, then calculate how many parameters "
        "a model with 96 layers and hidden size 12288 would have using the formula "
        "4 * hidden_size**2 * num_layers. Save the result as 'transformer_params.txt'."
    )

    # Task 2: read back the saved note (demonstrates persistence)
    await run_agent(
        "Read the note 'transformer_params.txt' and summarise it in one sentence."
    )


if __name__ == "__main__":
    asyncio.run(main())
