"""
============================================================
  Custom Agent POC — Claude Agent SDK (Complete Code)
============================================================
A Research & Task Assistant agent using the official
claude-agent-sdk with:
  - @tool decorator + in-process MCP server
  - Autonomous agentic loop via query()
  - 6 built-in tools (search, calculate, notes, clock)
  - Multi-agent orchestration (Planner→Generator→Evaluator)
  - Session management & usage tracking
  - Interactive CLI

Requirements:
    pip install claude-agent-sdk anthropic

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python agent_complete.py
============================================================
"""

# ─── Standard Library ────────────────────────────────────
import asyncio
import math
import os
import sys
from datetime import datetime
from typing import Annotated

# ─── Claude Agent SDK ────────────────────────────────────
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
    create_sdk_mcp_server,
    query,
    tool,
)

# ─── Anthropic SDK (for multi-agent subagents) ───────────
import anthropic


# ════════════════════════════════════════════════════════
#  SECTION 1 — CUSTOM TOOL DEFINITIONS
#  Each @tool runs in-process (no external server needed)
# ════════════════════════════════════════════════════════

@tool(
    "web_search",
    "Search the web for up-to-date information on any topic. "
    "Returns titles, URLs, and brief summaries.",
    {
        "query": Annotated[str, "The search query string"],
        "max_results": Annotated[int, "How many results to return (1–5). Default 3."],
    },
)
async def web_search(args: dict) -> dict:
    """
    Mock web search.
    ► In production replace with: Brave Search API, Tavily, or SerpAPI.
    """
    q = args["query"]
    n = min(int(args.get("max_results", 3)), 5)

    mock_results = [
        {
            "title": f"{q.title()} — Wikipedia",
            "url": f"https://en.wikipedia.org/wiki/{q.replace(' ', '_')}",
            "snippet": (
                f"{q.capitalize()} is a well-documented concept with broad applications. "
                "Wikipedia provides an encyclopaedic overview covering history, theory, and usage."
            ),
        },
        {
            "title": f"Latest {q} research (2025) — arXiv",
            "url": f"https://arxiv.org/search/?query={q.replace(' ', '+')}",
            "snippet": (
                f"Recent preprints on {q} demonstrate improvements of 15–30% over baselines. "
                "Key methods include attention mechanisms, sparse representations, and scaling laws."
            ),
        },
        {
            "title": f"Practical Guide to {q} — Towards Data Science",
            "url": f"https://towardsdatascience.com/{q.replace(' ', '-')}-guide-2025",
            "snippet": (
                f"A step-by-step tutorial on {q} with Python code examples, benchmarks, "
                "and tips for deploying in production environments."
            ),
        },
        {
            "title": f"{q.title()} Leaderboard — Papers With Code",
            "url": f"https://paperswithcode.com/task/{q.replace(' ', '-')}",
            "snippet": (
                f"State-of-the-art results for {q} across standard benchmarks. "
                "Includes open-source implementations and reproducibility notes."
            ),
        },
        {
            "title": f"r/MachineLearning: Discussion on {q}",
            "url": f"https://reddit.com/r/MachineLearning/search?q={q.replace(' ', '+')}",
            "snippet": (
                f"Community thread discussing real-world experiences with {q}. "
                "Practitioners share pitfalls, tricks, and production lessons."
            ),
        },
    ]

    results_text = f"🔍 Search results for '{q}':\n\n"
    for i, r in enumerate(mock_results[:n], 1):
        results_text += f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}\n\n"

    return {"content": [{"type": "text", "text": results_text.strip()}]}


# ─────────────────────────────────────────────────────────

@tool(
    "calculate",
    "Evaluate a mathematical expression. Supports all Python math functions "
    "(sqrt, log, sin, cos, pi, e, etc.).",
    {
        "expression": Annotated[
            str,
            "A valid Python math expression, e.g. '4 * 12288**2 * 96' or 'sqrt(2) * pi'"
        ],
    },
)
async def calculate(args: dict) -> dict:
    """Safe math evaluator using the standard math module."""
    expr = args["expression"]
    try:
        # Whitelist: only math module names + basic numeric ops
        safe_ns = {k: v for k, v in vars(math).items() if not k.startswith("_")}
        safe_ns.update({"abs": abs, "round": round, "min": min, "max": max})
        result = eval(expr, {"__builtins__": {}}, safe_ns)  # noqa: S307
        # Format large numbers with commas for readability
        if isinstance(result, (int, float)) and abs(result) >= 1000:
            formatted = f"{result:,.2f}".rstrip("0").rstrip(".")
        else:
            formatted = str(result)
        text = f"🧮 {expr} = {formatted}"
    except Exception as e:
        text = f"❌ Error evaluating '{expr}': {e}"
    return {"content": [{"type": "text", "text": text}]}


# ─────────────────────────────────────────────────────────

NOTES_DIR = "/tmp/agent_notes"
os.makedirs(NOTES_DIR, exist_ok=True)


@tool(
    "save_note",
    "Save text content to a named file. Use this to persist research findings, "
    "summaries, or intermediate results for later retrieval.",
    {
        "filename": Annotated[str, "File name, e.g. 'summary.txt' (no directory path)"],
        "content": Annotated[str, "The full text content to save"],
    },
)
async def save_note(args: dict) -> dict:
    safe_name = os.path.basename(args["filename"])
    path = os.path.join(NOTES_DIR, safe_name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(args["content"])
    return {
        "content": [{
            "type": "text",
            "text": f"✅ Saved '{safe_name}' ({len(args['content'])} chars)."
        }]
    }


@tool(
    "read_note",
    "Read the contents of a previously saved note.",
    {"filename": Annotated[str, "File name to read, e.g. 'summary.txt'"]},
)
async def read_note(args: dict) -> dict:
    safe_name = os.path.basename(args["filename"])
    path = os.path.join(NOTES_DIR, safe_name)
    if not os.path.exists(path):
        return {"content": [{"type": "text", "text": f"❌ Note '{safe_name}' not found."}]}
    content = open(path, encoding="utf-8").read()
    return {"content": [{"type": "text", "text": f"📄 '{safe_name}':\n\n{content}"}]}


@tool(
    "list_notes",
    "List all notes currently saved in the workspace.",
    {},
)
async def list_notes(args: dict) -> dict:
    files = sorted(os.listdir(NOTES_DIR))
    if not files:
        text = "📂 No notes saved yet."
    else:
        text = "📂 Saved notes:\n" + "\n".join(f"  • {f}" for f in files)
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "get_current_time",
    "Get the current date and time (local system time).",
    {},
)
async def get_current_time(args: dict) -> dict:
    now = datetime.now().strftime("%A, %B %d %Y — %H:%M:%S")
    return {"content": [{"type": "text", "text": f"🕐 Current time: {now}"}]}


# ════════════════════════════════════════════════════════
#  SECTION 2 — REGISTER TOOLS IN AN IN-PROCESS MCP SERVER
# ════════════════════════════════════════════════════════

research_server = create_sdk_mcp_server(
    name="research_tools",
    version="1.0.0",
    tools=[
        web_search,
        calculate,
        save_note,
        read_note,
        list_notes,
        get_current_time,
    ],
)


# ════════════════════════════════════════════════════════
#  SECTION 3 — SYSTEM PROMPT
# ════════════════════════════════════════════════════════

AGENT_SYSTEM_PROMPT = """You are a capable Research & Task Assistant powered by the Claude Agent SDK.

Available tools:
  • web_search      — find up-to-date information on any topic
  • calculate       — evaluate math expressions (supports sqrt, log, pi, etc.)
  • save_note       — persist text to a named file
  • read_note       — retrieve a previously saved file
  • list_notes      — see all saved notes
  • get_current_time — check the current date/time

Guidelines:
1. Break complex tasks into sub-steps and tackle them in order.
2. Always use tools when you need current data, calculations, or persistence.
3. Reason explicitly over tool results before moving to the next step.
4. At the end, write a clear summary that notes which tools were used.
5. Be concise but complete — quality over verbosity."""


# ════════════════════════════════════════════════════════
#  SECTION 4 — SINGLE AGENT RUNNER
# ════════════════════════════════════════════════════════

async def run_agent(
    prompt: str,
    session_id: str | None = None,
    verbose: bool = True,
) -> tuple[str, dict]:
    """
    Run the agent on a single prompt.

    Args:
        prompt:     The user task/question.
        session_id: Optionally resume a previous session.
        verbose:    Print intermediate steps to stdout.

    Returns:
        (final_answer_text, usage_dict)
    """
    if verbose:
        print(f"\n{'═' * 62}")
        print(f"  USER: {prompt}")
        print("═" * 62)

    options = ClaudeAgentOptions(
        model="claude-sonnet-4-6",
        system_prompt=AGENT_SYSTEM_PROMPT,
        mcp_servers=[research_server],
        max_turns=25,
        session_id=session_id,
    )

    final_text = ""
    usage: dict = {}

    async for message in query(prompt=prompt, options=options):

        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock) and block.text:
                    if verbose:
                        print(f"\n[Claude]\n{block.text}")
                    final_text = block.text  # keep the last text block
                elif isinstance(block, ToolUseBlock):
                    if verbose:
                        print(f"\n  ⚙  Tool → {block.name}  args={block.input}")

        elif isinstance(message, ResultMessage):
            usage = {
                "cost_usd": message.total_cost_usd,
                "turns": message.num_turns,
                "session_id": message.session_id,
            }
            if message.usage:
                usage["input_tokens"]  = getattr(message.usage, "input_tokens",  0)
                usage["output_tokens"] = getattr(message.usage, "output_tokens", 0)

        # SystemMessage carries internal metadata — we skip it silently

    if verbose and usage:
        print(f"\n  📊 Usage: {usage}")

    return final_text, usage


# ════════════════════════════════════════════════════════
#  SECTION 5 — MULTI-AGENT ORCHESTRATION
#  Planner → Generator → Evaluator → Synthesiser
# ════════════════════════════════════════════════════════

_anthropic_client = None

def _get_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _anthropic_client


def _subagent_call(system: str, user: str, max_tokens: int = 2048) -> str:
    """Synchronous single-turn Claude call for subagents."""
    response = _get_client().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text


PLANNER_SYSTEM = """You are a strategic planning agent.

Given a task, produce a numbered plan with 3–5 subtasks. Each line must follow:
  N. [Subtask Title]: [What to do] → Expected output: [what you'll produce]

Return ONLY the plan, no preamble."""

GENERATOR_SYSTEM = """You are an expert content generation agent.

Given a task plan and a specific subtask, produce high-quality, detailed output.
Start directly — no "Sure!" or "Here is..." preamble.
Use Markdown headings where helpful."""

EVALUATOR_SYSTEM = """You are a critical evaluation agent.

Review generated content against the task and subtask. Respond in this EXACT format:

SCORE: [1-10]
STRENGTHS:
- [point]
GAPS:
- [point]
VERDICT: PASS   ← use this if SCORE >= 7
REVISION_PROMPT: [optional specific improvement instructions if VERDICT is REVISE]

Replace PASS with REVISE if score < 7."""

SYNTHESISER_SYSTEM = """You are a synthesis agent.

Combine multiple content sections into one polished, coherent Markdown document.
Use ## headings for each major section. Eliminate redundancy. Ensure smooth transitions.
Do not add introductory meta-commentary — start with the document content directly."""


async def run_multi_agent(task: str, max_revisions: int = 1) -> str:
    """
    Three-agent pipeline:
      1. Planner   — breaks task into subtasks
      2. Generator — produces content for each subtask
      3. Evaluator — scores and optionally requests a revision
      4. Synthesiser — merges all outputs into a final document

    Args:
        task:          High-level task description.
        max_revisions: Max revision cycles per subtask (default 1).

    Returns:
        Final synthesised document as a Markdown string.
    """
    print(f"\n{'═' * 62}")
    print(f"  MULTI-AGENT TASK: {task}")
    print("═" * 62)

    # ── Step 1: Plan ─────────────────────────────────────
    print("\n[Planner] Decomposing task...")
    plan_text = _subagent_call(PLANNER_SYSTEM, f"Task: {task}")
    print(f"\n{plan_text}")

    steps = [
        line.strip()
        for line in plan_text.splitlines()
        if line.strip() and line.strip()[0].isdigit()
    ]
    print(f"\n→ {len(steps)} subtasks identified")

    # ── Step 2: Generate + Evaluate each subtask ─────────
    section_outputs: list[str] = []

    for i, step in enumerate(steps, 1):
        print(f"\n{'─' * 50}")
        print(f"[Generator] Subtask {i}/{len(steps)}: {step[:70]}...")

        current_step = step
        for rev in range(max_revisions + 1):
            gen_prompt = (
                f"Overall task: {task}\n\n"
                f"Plan:\n{plan_text}\n\n"
                f"Execute this subtask (attempt {rev + 1}):\n{current_step}"
            )
            content = _subagent_call(GENERATOR_SYSTEM, gen_prompt, max_tokens=1500)

            eval_prompt = (
                f"Original task: {task}\n\n"
                f"Subtask being evaluated:\n{step}\n\n"
                f"Generated content:\n{content}"
            )
            evaluation = _subagent_call(EVALUATOR_SYSTEM, eval_prompt, max_tokens=400)
            print(f"\n[Evaluator]\n{evaluation}")

            if "VERDICT: PASS" in evaluation or rev == max_revisions:
                section_outputs.append(f"## {step}\n\n{content}")
                break

            # Extract revision instructions and loop
            rev_lines = [
                l for l in evaluation.splitlines()
                if l.startswith("REVISION_PROMPT:")
            ]
            if rev_lines:
                instructions = rev_lines[0].replace("REVISION_PROMPT:", "").strip()
                current_step = f"{step}\n\nRevision instructions: {instructions}"

    # ── Step 3: Synthesise ───────────────────────────────
    print(f"\n{'─' * 50}")
    print("[Synthesiser] Merging all sections...")

    synth_prompt = (
        f"Original task: {task}\n\n"
        f"Sections to merge:\n\n"
        + "\n\n---\n\n".join(section_outputs)
    )
    final_doc = _subagent_call(SYNTHESISER_SYSTEM, synth_prompt, max_tokens=3000)

    print(f"\n{'═' * 62}")
    print("FINAL DOCUMENT")
    print("═" * 62)
    print(final_doc)

    return final_doc


# ════════════════════════════════════════════════════════
#  SECTION 6 — INTERACTIVE CLI
# ════════════════════════════════════════════════════════

BANNER = """
╔══════════════════════════════════════════════════════════╗
║         Claude Agent SDK — Research Assistant POC        ║
║  Commands:  /multi <task>  |  /notes  |  /quit           ║
╚══════════════════════════════════════════════════════════╝
"""


async def interactive_cli():
    """Simple read-eval-print loop for chatting with the agent."""
    print(BANNER)
    session_id: str | None = None

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            print("Goodbye!")
            break

        elif user_input.lower() == "/notes":
            files = sorted(os.listdir(NOTES_DIR))
            if files:
                print("Saved notes: " + ", ".join(files))
            else:
                print("No notes saved yet.")

        elif user_input.lower().startswith("/multi "):
            task = user_input[7:].strip()
            if task:
                await run_multi_agent(task)
            else:
                print("Usage: /multi <task description>")

        else:
            answer, usage = await run_agent(user_input, session_id=session_id)
            # Persist session_id for conversational continuity
            if usage.get("session_id"):
                session_id = usage["session_id"]


# ════════════════════════════════════════════════════════
#  SECTION 7 — DEMO MODE (runs without interactive input)
# ════════════════════════════════════════════════════════

async def run_demo():
    """Automated demo that shows the agent's capabilities."""

    print("\n" + "═" * 62)
    print("  DEMO 1 — Single agent: search + calculate + save note")
    print("═" * 62)

    await run_agent(
        "Search for transformer neural networks, then calculate how many "
        "parameters a model with 96 layers and hidden size 12288 would have "
        "using the formula: 4 * (hidden_size ** 2) * num_layers. "
        "Save the full explanation as 'transformer_params.txt'."
    )

    print("\n" + "═" * 62)
    print("  DEMO 2 — Session persistence: read the saved note")
    print("═" * 62)

    await run_agent(
        "Read the note 'transformer_params.txt' and give me a one-sentence summary."
    )

    print("\n" + "═" * 62)
    print("  DEMO 3 — Multi-agent orchestration")
    print("═" * 62)

    await run_multi_agent(
        "Explain the key differences between RAG and fine-tuning for LLMs, "
        "including when to use each approach.",
        max_revisions=1,
    )


# ════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════

if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("❌  ANTHROPIC_API_KEY is not set.")
        print("    Run:  export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    # Pass --demo to run automated demo, otherwise launch interactive CLI
    if "--demo" in sys.argv:
        asyncio.run(run_demo())
    else:
        asyncio.run(interactive_cli())
