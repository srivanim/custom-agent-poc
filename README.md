# Custom Agent POC — Claude Agent SDK

A production-quality proof-of-concept demonstrating how to build autonomous AI agents
using Anthropic's **Claude Agent SDK** (and the underlying `anthropic` Python SDK).

---

## Project Structure

```
agent_poc/
├── agent.py               # Single-agent with agentic loop + custom tools
├── agent_sdk_compat.py    # Drop-in shim for claude_agent_sdk.query()
├── multi_agent.py         # Multi-agent: Planner → Generator → Evaluator → Synthesiser
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
# Option A — Use the official Agent SDK (recommended for production)
pip install claude-agent-sdk          # Python 3.10+ required

# Option B — Use the anthropic SDK directly (works in any Python 3.8+ env)
pip install anthropic python-dotenv
```

### 2. Set your API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Run

```bash
# Single agent with tool use
python agent.py

# Multi-agent orchestration (optionally pass a task)
python multi_agent.py "Research quantum computing and write a summary"

# SDK compatibility shim smoke test
python agent_sdk_compat.py
```

---

## Architecture

### `agent.py` — Single Agent Loop

```
User prompt
    │
    ▼
Claude (thinks + decides tools)
    │
    ├──► Tool call 1 → execute → result
    ├──► Tool call 2 → execute → result  (parallel if Claude requests)
    │
    ▼
Claude (reasons over results)
    │
    ├──► More tools? → loop
    │
    ▼
Final answer
```

**Built-in tools:**
| Tool | Description |
|------|-------------|
| `web_search` | Searches the web (mock; swap in Brave/Tavily) |
| `calculate` | Evaluates math expressions |
| `save_note` | Persists text to `/tmp/agent_notes/` |
| `read_note` | Reads saved notes |
| `list_notes` | Lists all saved notes |
| `get_current_time` | Returns current timestamp |

---

### `multi_agent.py` — Three-Agent Architecture

Follows Anthropic's recommended pattern for long-running tasks:

```
Planner  ──► Generator ──► Evaluator
   ▲                           │
   └───── REVISE if score<7 ───┘
                │
            PASS (score≥7)
                │
           Synthesiser
                │
          Final Document
```

| Agent | Role |
|-------|------|
| **Planner** | Breaks task into ordered subtasks |
| **Generator** | Executes each subtask, produces content |
| **Evaluator** | Scores output 1-10, issues PASS or REVISE |
| **Synthesiser** | Merges all outputs into a coherent document |

---

### `agent_sdk_compat.py` — SDK Compatibility Shim

Mirrors the official `claude_agent_sdk` interface exactly:

```python
# With the official SDK
from claude_agent_sdk import query, ClaudeAgentOptions

# With this shim (zero code changes needed)
from agent_sdk_compat import query, ClaudeAgentOptions

async for message in query("Fix the bug in auth.py",
                           options=ClaudeAgentOptions(allowed_tools=["Read", "Edit"])):
    print(message)
```

---

## Upgrading to the Official Agent SDK

When you're ready for production:

```bash
pip install claude-agent-sdk
```

Then replace:
```python
from agent_sdk_compat import query, ClaudeAgentOptions
# ↓
from claude_agent_sdk import query, ClaudeAgentOptions
```

That's it — the interfaces are identical.

---

## Key Concepts

| Concept | What it means |
|---------|---------------|
| **Agent loop** | Claude iterates: think → call tool → observe result → think again |
| **Tool use** | Claude requests tools; your code executes them; results fed back |
| `stop_reason` | `"tool_use"` = keep looping; `"end_turn"` = final answer |
| **Sessions** | `AgentSession` holds conversation history across turns |
| **Subagents** | Independent Claude calls with specialised system prompts |
| **Hooks** | Pre/post tool callbacks for logging, approval, rate-limiting |

---

## References

- [Agent SDK Overview](https://platform.claude.com/docs/en/agent-sdk/overview)
- [Agent SDK Quickstart](https://platform.claude.com/docs/en/agent-sdk/quickstart)
- [How the Agent Loop Works](https://platform.claude.com/docs/en/agent-sdk/agent-loop)
- [Custom Tools](https://platform.claude.com/docs/en/agent-sdk/custom-tools)
- [Subagents](https://platform.claude.com/docs/en/agent-sdk/subagents)
- [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
