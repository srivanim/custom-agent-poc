"""
=============================================================
  Custom Agent — Claude Agent SDK (claude-agent-sdk v0.2+)
  Complete, runnable single-file implementation
=============================================================

FEATURES
  ✅ @tool decorator with in-process MCP server
  ✅ ToolAnnotations (readOnly, destructive hints)
  ✅ 7 custom tools: weather, search, calculator,
       notes (save/read/list), datetime
  ✅ Autonomous agentic loop via query()
  ✅ AssistantMessage / ResultMessage streaming
  ✅ Session persistence across turns
  ✅ Usage + cost tracking
  ✅ Interactive CLI with /multi, /notes, /clear, /quit
  ✅ Multi-agent pipeline (Planner→Generator→Evaluator→Synthesiser)

REQUIREMENTS
  pip install claude-agent-sdk anthropic httpx

RUN
  export ANTHROPIC_API_KEY=sk-ant-...
  python custom_agent.py              # interactive chat
  python custom_agent.py --demo       # automated demo (no input needed)
=============================================================
"""

# ── stdlib ──────────────────────────────────────────────
import asyncio, math, os, sys
from datetime import datetime
from typing import Any

# ── Claude Agent SDK ────────────────────────────────────
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    ToolAnnotations,
    ToolUseBlock,
    create_sdk_mcp_server,
    query,
    tool,
)

# ── Anthropic SDK (for multi-agent subagent calls) ──────
import anthropic


# ═══════════════════════════════════════════════════════
#  PART 1 — CUSTOM TOOL DEFINITIONS
#  Every @tool runs in-process inside your Python app.
#  Tool naming convention once registered:
#    mcp__{server_name}__{tool_name}
# ═══════════════════════════════════════════════════════

# ── Tool 1: Weather (calls real Open-Meteo API, free) ───
@tool(
    "get_weather",
    "Get the current temperature and weather conditions for any location "
    "given its latitude and longitude coordinates.",
    {"latitude": float, "longitude": float},
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
)
async def get_weather(args: dict[str, Any]) -> dict[str, Any]:
    try:
        import httpx
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": args["latitude"],
                    "longitude": args["longitude"],
                    "current": "temperature_2m,weathercode,windspeed_10m",
                    "temperature_unit": "celsius",
                    "windspeed_unit": "kmh",
                },
            )
            data = resp.json()
        cur = data["current"]
        wcode = cur.get("weathercode", 0)
        desc = _weather_description(wcode)
        text = (
            f"Weather at ({args['latitude']}, {args['longitude']}):\n"
            f"  Temperature : {cur['temperature_2m']}°C\n"
            f"  Conditions  : {desc}\n"
            f"  Wind speed  : {cur['windspeed_10m']} km/h"
        )
    except Exception as e:
        text = f"Weather unavailable: {e}"
    return {"content": [{"type": "text", "text": text}]}


def _weather_description(code: int) -> str:
    table = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Foggy", 48: "Depositing rime fog",
        51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
        61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
        71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
        80: "Slight showers", 81: "Moderate showers", 82: "Violent showers",
        95: "Thunderstorm", 96: "Thunderstorm with hail",
    }
    return table.get(code, f"Code {code}")


# ── Tool 2: Web Search (mock — swap in Brave/Tavily) ────
@tool(
    "web_search",
    "Search the web for current information on any topic. "
    "Returns titles, URLs and short summaries.",
    {"query": str, "num_results": int},
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
)
async def web_search(args: dict[str, Any]) -> dict[str, Any]:
    """
    Mock implementation. Replace body with:
        import httpx
        r = await httpx.AsyncClient().get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": BRAVE_API_KEY},
            params={"q": q, "count": n},
        )
    """
    q = args["query"]
    n = min(int(args.get("num_results", 3)), 5)

    results = [
        ("Wikipedia",         f"https://en.wikipedia.org/wiki/{q.replace(' ','_')}",
         f"{q.capitalize()} is a well-documented subject covering theory and practice."),
        ("arXiv 2025",        f"https://arxiv.org/search/?query={q.replace(' ','+')}",
         f"Recent preprints on {q} show 15–30% improvements over prior baselines."),
        ("Towards Data Sci.", f"https://towardsdatascience.com/{q.replace(' ','-')}",
         f"Step-by-step guide on {q} with Python code examples and production tips."),
        ("Papers With Code",  f"https://paperswithcode.com/task/{q.replace(' ','-')}",
         f"Leaderboard and open-source implementations for {q}."),
        ("Reddit ML",         f"https://reddit.com/r/MachineLearning/search?q={q.replace(' ','+')}",
         f"Community discussion: real-world tips and pitfalls for {q}."),
    ]

    lines = [f"🔍 Search results for '{q}':\n"]
    for i, (src, url, snip) in enumerate(results[:n], 1):
        lines.append(f"{i}. [{src}]  {url}\n   {snip}")
    return {"content": [{"type": "text", "text": "\n".join(lines)}]}


# ── Tool 3: Calculator ───────────────────────────────────
@tool(
    "calculate",
    "Evaluate any Python math expression. Supports all functions from the "
    "math module: sqrt, log, sin, cos, tan, pi, e, ceil, floor, etc.",
    {"expression": str},
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
)
async def calculate(args: dict[str, Any]) -> dict[str, Any]:
    expr = args["expression"]
    try:
        ns = {k: v for k, v in vars(math).items() if not k.startswith("_")}
        ns.update({"abs": abs, "round": round, "min": min, "max": max, "sum": sum})
        result = eval(expr, {"__builtins__": {}}, ns)  # noqa: S307
        # Pretty-print large integers
        if isinstance(result, float) and result == int(result):
            result = int(result)
        fmt = f"{result:,}" if isinstance(result, int) and abs(result) > 9999 else str(result)
        text = f"🧮  {expr}  =  {fmt}"
    except Exception as exc:
        text = f"❌  Cannot evaluate '{expr}': {exc}"
        return {"content": [{"type": "text", "text": text}], "isError": True}
    return {"content": [{"type": "text", "text": text}]}


# ── Tools 4-6: Note management ───────────────────────────
NOTES_DIR = "/tmp/agent_notes"
os.makedirs(NOTES_DIR, exist_ok=True)


@tool(
    "save_note",
    "Save text to a named file in the workspace. "
    "Use this to persist research findings, summaries, or intermediate results.",
    {"filename": str, "content": str},
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
async def save_note(args: dict[str, Any]) -> dict[str, Any]:
    name = os.path.basename(args["filename"])
    path = os.path.join(NOTES_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(args["content"])
    return {"content": [{"type": "text", "text": f"✅  Saved '{name}'  ({len(args['content'])} chars)"}]}


@tool(
    "read_note",
    "Read the full contents of a previously saved note.",
    {"filename": str},
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def read_note(args: dict[str, Any]) -> dict[str, Any]:
    name = os.path.basename(args["filename"])
    path = os.path.join(NOTES_DIR, name)
    if not os.path.exists(path):
        return {"content": [{"type": "text", "text": f"❌  '{name}' not found."}], "isError": True}
    text = open(path, encoding="utf-8").read()
    return {"content": [{"type": "text", "text": f"📄  '{name}':\n\n{text}"}]}


@tool(
    "list_notes",
    "List all notes currently saved in the workspace.",
    {},
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_notes(args: dict[str, Any]) -> dict[str, Any]:
    files = sorted(os.listdir(NOTES_DIR))
    text = ("📂  Saved notes:\n" + "\n".join(f"  • {f}" for f in files)) if files else "📂  No notes yet."
    return {"content": [{"type": "text", "text": text}]}


# ── Tool 7: Date / Time ──────────────────────────────────
@tool(
    "get_datetime",
    "Return the current local date and time.",
    {},
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
)
async def get_datetime(args: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now()
    text = now.strftime("🕐  %A, %d %B %Y — %H:%M:%S")
    return {"content": [{"type": "text", "text": text}]}


# ═══════════════════════════════════════════════════════
#  PART 2 — REGISTER TOOLS IN AN IN-PROCESS MCP SERVER
#
#  Tool names become:  mcp__agent_tools__{tool_name}
#  e.g.  mcp__agent_tools__get_weather
# ═══════════════════════════════════════════════════════

agent_server = create_sdk_mcp_server(
    name="agent_tools",
    version="1.0.0",
    tools=[
        get_weather,
        web_search,
        calculate,
        save_note,
        read_note,
        list_notes,
        get_datetime,
    ],
)

# Fully-qualified tool names (server name is the key we pass to mcp_servers)
ALL_TOOL_NAMES = [
    "mcp__agent_tools__get_weather",
    "mcp__agent_tools__web_search",
    "mcp__agent_tools__calculate",
    "mcp__agent_tools__save_note",
    "mcp__agent_tools__read_note",
    "mcp__agent_tools__list_notes",
    "mcp__agent_tools__get_datetime",
]


# ═══════════════════════════════════════════════════════
#  PART 3 — SYSTEM PROMPT
# ═══════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are an intelligent Research & Task Assistant.

Available tools:
  • get_weather    — current conditions at any latitude/longitude
  • web_search     — search the internet for up-to-date information
  • calculate      — evaluate math expressions (sqrt, log, pi …)
  • save_note      — persist text to a named workspace file
  • read_note      — retrieve a previously saved file
  • list_notes     — show all saved files
  • get_datetime   — current date and time

How to work:
1. Decompose every task into clear sub-steps before acting.
2. Use tools whenever you need current data, math, or file persistence.
3. Think aloud about tool results before taking the next step.
4. Close with a concise summary that mentions which tools you used.

Be thorough but concise."""


# ═══════════════════════════════════════════════════════
#  PART 4 — SINGLE AGENT RUNNER
# ═══════════════════════════════════════════════════════

async def run_agent(
    prompt: str,
    session_id: str | None = None,
    verbose: bool = True,
) -> tuple[str, dict]:
    """
    Run one user turn through the agent loop.

    Returns (final_answer_text, usage_dict).
    Pass session_id to resume a previous conversation.
    """
    if verbose:
        print(f"\n{'═' * 64}")
        print(f"  YOU ▶  {prompt}")
        print("═" * 64)

    options = ClaudeAgentOptions(
        model="claude-sonnet-4-6",
        system_prompt=SYSTEM_PROMPT,
        mcp_servers={"agent_tools": agent_server},   # key = server_name segment
        allowed_tools=ALL_TOOL_NAMES,                # pre-approve all tools
        max_turns=30,
        session_id=session_id,
    )

    final_text = ""
    usage: dict = {}

    async for msg in query(prompt=prompt, options=options):

        if isinstance(msg, AssistantMessage):
            for block in msg.content:
                if isinstance(block, TextBlock) and block.text:
                    if verbose:
                        print(f"\n  CLAUDE ▶\n{block.text}")
                    final_text = block.text
                elif isinstance(block, ToolUseBlock) and verbose:
                    print(f"\n  ⚙  {block.name}({_fmt_args(block.input)})")

        elif isinstance(msg, ResultMessage):
            usage = {
                "cost_usd"     : msg.total_cost_usd,
                "turns"        : msg.num_turns,
                "session_id"   : msg.session_id,
                "stop_reason"  : msg.stop_reason,
            }
            if msg.usage:
                usage["input_tokens"]  = getattr(msg.usage, "input_tokens",  0)
                usage["output_tokens"] = getattr(msg.usage, "output_tokens", 0)
            if verbose:
                tokens_in  = usage.get("input_tokens",  "?")
                tokens_out = usage.get("output_tokens", "?")
                cost       = usage.get("cost_usd") or 0
                print(f"\n  📊  tokens in={tokens_in}  out={tokens_out}  "
                      f"cost=${cost:.4f}  turns={usage.get('turns')}")

    return final_text, usage


def _fmt_args(d: dict) -> str:
    """Compact one-liner for tool args."""
    parts = [f"{k}={repr(v)[:40]}" for k, v in d.items()]
    return ", ".join(parts)


# ═══════════════════════════════════════════════════════
#  PART 5 — MULTI-AGENT PIPELINE
#  Planner → Generator → Evaluator → Synthesiser
#  Uses direct anthropic.Anthropic() calls for subagents
#  so each runs in its own context window.
# ═══════════════════════════════════════════════════════

_client: anthropic.Anthropic | None = None

def _anthropic() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


def _call(system: str, user: str, max_tokens: int = 2000) -> str:
    """One-shot Claude call (synchronous)."""
    r = _anthropic().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return r.content[0].text


# ── Subagent system prompts ──────────────────────────────

_PLANNER = """You are a strategic planning agent.
Break the given task into 3-5 concrete, ordered subtasks.
Format each line exactly as:
  N. [Title]: [What to do] → Expected output: [deliverable]
Return ONLY the numbered plan."""

_GENERATOR = """You are an expert content generation agent.
Given a task plan and a specific subtask, produce high-quality output.
Use Markdown headings. No preamble ("Sure!", "Here is…")."""

_EVALUATOR = """You are a critical evaluation agent.
Review the content against the subtask. Reply in this exact format:

SCORE: [1-10]
STRENGTHS:
- [point]
GAPS:
- [point]
VERDICT: PASS
REVISION_PROMPT: [instructions — only if VERDICT is REVISE]

Use PASS when SCORE >= 7, otherwise write REVISE instead of PASS."""

_SYNTHESISER = """You are a synthesis agent.
Merge the provided sections into one polished Markdown document.
Use ## headings. Remove redundancy. Smooth transitions.
Start directly with content — no meta-commentary."""


async def run_multi_agent(task: str, max_revisions: int = 1) -> str:
    """
    Orchestrate Planner → Generator → Evaluator → Synthesiser.

    Each subagent is an independent Claude call with its own system prompt.
    The Evaluator may trigger a revision loop (up to max_revisions times).
    """
    print(f"\n{'═' * 64}")
    print(f"  MULTI-AGENT TASK ▶  {task}")
    print("═" * 64)

    # 1. Plan ────────────────────────────────────────────
    print("\n[Planner] Decomposing task…")
    plan = _call(_PLANNER, f"Task: {task}")
    print(f"\n{plan}")

    steps = [l.strip() for l in plan.splitlines() if l.strip() and l.strip()[0].isdigit()]
    print(f"\n→ {len(steps)} subtasks")

    # 2. Generate + Evaluate each step ───────────────────
    sections: list[str] = []

    for idx, step in enumerate(steps, 1):
        print(f"\n{'─' * 50}")
        print(f"[Generator] Step {idx}/{len(steps)}: {step[:70]}")

        current = step
        for rev in range(max_revisions + 1):
            content = _call(
                _GENERATOR,
                f"Task: {task}\n\nPlan:\n{plan}\n\nExecute (attempt {rev+1}):\n{current}",
                max_tokens=1500,
            )
            evaluation = _call(
                _EVALUATOR,
                f"Task: {task}\nSubtask: {step}\n\nContent:\n{content}",
                max_tokens=400,
            )
            print(f"\n[Evaluator]\n{evaluation}")

            if "VERDICT: PASS" in evaluation or rev == max_revisions:
                sections.append(f"## {step}\n\n{content}")
                break

            revline = next(
                (l for l in evaluation.splitlines() if l.startswith("REVISION_PROMPT:")), ""
            )
            if revline:
                current = step + "\n\nRevision: " + revline.replace("REVISION_PROMPT:", "").strip()

    # 3. Synthesise ──────────────────────────────────────
    print(f"\n{'─' * 50}")
    print("[Synthesiser] Merging all sections…")

    final = _call(
        _SYNTHESISER,
        f"Task: {task}\n\nSections:\n\n" + "\n\n---\n\n".join(sections),
        max_tokens=3000,
    )

    print(f"\n{'═' * 64}")
    print("FINAL DOCUMENT")
    print("═" * 64)
    print(final)
    return final


# ═══════════════════════════════════════════════════════
#  PART 6 — INTERACTIVE CLI
# ═══════════════════════════════════════════════════════

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║        Custom Agent — Claude Agent SDK POC                   ║
╠══════════════════════════════════════════════════════════════╣
║  /multi <task>  Run multi-agent pipeline                     ║
║  /notes         List saved notes                             ║
║  /clear         Start a new session (clears context)         ║
║  /tools         Show available tools                         ║
║  /quit          Exit                                         ║
╚══════════════════════════════════════════════════════════════╝
"""

TOOL_LIST = """
Available tools (all run in-process via MCP):
  🌤  get_weather   — temperature & conditions at lat/lon
  🔍  web_search    — search the web for any topic
  🧮  calculate     — evaluate math expressions
  💾  save_note     — save text to a workspace file
  📄  read_note     — read a saved file
  📂  list_notes    — list all saved files
  🕐  get_datetime  — current date and time
"""


async def interactive_cli():
    print(BANNER)
    session_id: str | None = None

    while True:
        try:
            raw = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not raw:
            continue

        cmd = raw.lower()

        if cmd in ("/quit", "/exit", "quit", "exit"):
            print("Goodbye! 👋")
            break

        elif cmd == "/notes":
            files = sorted(os.listdir(NOTES_DIR))
            print("Saved notes: " + (", ".join(files) if files else "(none)"))

        elif cmd == "/tools":
            print(TOOL_LIST)

        elif cmd == "/clear":
            session_id = None
            print("✅  Session cleared — starting fresh.")

        elif cmd.startswith("/multi "):
            task = raw[7:].strip()
            if task:
                await run_multi_agent(task)
            else:
                print("Usage: /multi <task description>")

        else:
            _, usage = await run_agent(raw, session_id=session_id)
            if usage.get("session_id"):
                session_id = usage["session_id"]  # persist for next turn


# ═══════════════════════════════════════════════════════
#  PART 7 — AUTOMATED DEMO
# ═══════════════════════════════════════════════════════

async def run_demo():
    print("\n" + "═" * 64)
    print("  DEMO 1 — Weather + calculate + save note")
    print("═" * 64)
    _, u = await run_agent(
        "What is the weather in Mumbai right now? "
        "(latitude 19.076, longitude 72.877) "
        "Also calculate the approximate distance from Mumbai to Delhi "
        "using the Haversine formula: "
        "2 * 6371 * asin(sqrt(sin((radians(28.6139 - 19.076)/2))**2 + "
        "cos(radians(19.076)) * cos(radians(28.6139)) * "
        "sin((radians(77.2090 - 72.877)/2))**2)). "
        "Save a summary as 'mumbai_weather.txt'."
    )

    print("\n" + "═" * 64)
    print("  DEMO 2 — Read back the saved note")
    print("═" * 64)
    await run_agent(
        "Read the note 'mumbai_weather.txt' and give a one-sentence summary.",
        session_id=u.get("session_id"),
    )

    print("\n" + "═" * 64)
    print("  DEMO 3 — Multi-agent orchestration")
    print("═" * 64)
    await run_multi_agent(
        "Compare RAG vs fine-tuning for LLMs: when to use each, "
        "pros and cons, and a decision framework.",
        max_revisions=1,
    )


# ═══════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("❌  ANTHROPIC_API_KEY is not set.")
        print("    Run:  export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    if "--demo" in sys.argv:
        asyncio.run(run_demo())
    else:
        asyncio.run(interactive_cli())
