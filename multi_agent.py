"""
multi_agent.py
──────────────
Demonstrates the three-agent architecture recommended by Anthropic for
long-running tasks:

    Planner  →  Generator  →  Evaluator
       ↑                          │
       └──────── feedback ────────┘

Run:
    python multi_agent.py "Research AI safety and write a structured report"
"""

from __future__ import annotations

import asyncio
import os
import sys
import textwrap
from dataclasses import dataclass

import anthropic


client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
MODEL = "claude-sonnet-4-6"


# ──────────────────────────────────────────────────────
# Base subagent
# ──────────────────────────────────────────────────────

@dataclass
class SubAgent:
    name: str
    role: str
    system_prompt: str

    def run(self, prompt: str, max_tokens: int = 2048) -> str:
        print(f"\n{'─'*50}")
        print(f"[{self.name}] Thinking...")
        response = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        result = response.content[0].text
        print(f"[{self.name}] Done  ({response.usage.output_tokens} output tokens)")
        return result


# ──────────────────────────────────────────────────────
# Specialised agents
# ──────────────────────────────────────────────────────

PLANNER = SubAgent(
    name="Planner",
    role="planner",
    system_prompt=textwrap.dedent("""
        You are a strategic planning agent. Your job is to:
        1. Decompose a high-level task into 3-5 concrete, ordered subtasks.
        2. For each subtask, specify: title, objective, and expected output.
        3. Return your plan as a numbered list in this exact format:

        PLAN:
        1. [Title]: [Objective] → Expected: [output]
        2. ...

        Be precise and actionable.
    """).strip(),
)

GENERATOR = SubAgent(
    name="Generator",
    role="generator",
    system_prompt=textwrap.dedent("""
        You are an expert content generation agent. Given a task plan and a specific
        subtask to execute, produce high-quality output for that subtask.
        Be thorough, accurate, and well-structured.
        Start your output directly — no preamble like "Sure!" or "Here is...".
    """).strip(),
)

EVALUATOR = SubAgent(
    name="Evaluator",
    role="evaluator",
    system_prompt=textwrap.dedent("""
        You are a critical evaluation agent. Review the generated content against
        the original task and plan. Provide:

        SCORE: [1-10]
        STRENGTHS: bullet list
        GAPS: bullet list
        VERDICT: PASS (score ≥ 7) or REVISE (score < 7)
        REVISION_PROMPT: (only if VERDICT is REVISE) — specific instructions to improve

        Be objective and constructive.
    """).strip(),
)

SYNTHESISER = SubAgent(
    name="Synthesiser",
    role="synthesiser",
    system_prompt=textwrap.dedent("""
        You are a synthesis agent. Combine multiple pieces of research/content into
        a single, coherent, well-formatted final document. Use Markdown headings.
        Eliminate redundancy. Ensure smooth transitions between sections.
    """).strip(),
)


# ──────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────

async def orchestrate(task: str, max_revisions: int = 2) -> str:
    print(f"\n{'═'*60}")
    print(f"TASK: {task}")
    print("═"*60)

    # Step 1: Plan
    plan_text = PLANNER.run(f"Task: {task}")
    print(f"\n[Plan]\n{plan_text}")

    # Parse plan steps (simple line-based parser)
    steps = [
        line.strip()
        for line in plan_text.splitlines()
        if line.strip() and line.strip()[0].isdigit()
    ]
    print(f"\n→ {len(steps)} subtasks identified")

    # Step 2: Generate + Evaluate each subtask
    outputs: list[str] = []
    for step in steps:
        for revision in range(max_revisions + 1):
            gen_prompt = (
                f"Overall task: {task}\n"
                f"Full plan:\n{plan_text}\n\n"
                f"Execute this subtask (revision {revision}):\n{step}"
            )
            content = GENERATOR.run(gen_prompt, max_tokens=1500)

            eval_prompt = (
                f"Original task: {task}\n"
                f"Subtask: {step}\n\n"
                f"Generated content:\n{content}"
            )
            evaluation = EVALUATOR.run(eval_prompt, max_tokens=500)

            print(f"\n[Eval for '{step[:60]}...']\n{evaluation}")

            if "VERDICT: PASS" in evaluation or revision == max_revisions:
                outputs.append(f"## {step}\n\n{content}")
                break
            # else: extract revision prompt and loop
            rev_lines = [
                l for l in evaluation.splitlines()
                if l.startswith("REVISION_PROMPT:")
            ]
            if rev_lines:
                step = step + "\n\nRevision instructions: " + rev_lines[0].replace("REVISION_PROMPT:", "").strip()

    # Step 3: Synthesise all outputs into a final document
    synth_prompt = (
        f"Original task: {task}\n\n"
        f"Combine these sections into one final document:\n\n"
        + "\n\n---\n\n".join(outputs)
    )
    final = SYNTHESISER.run(synth_prompt, max_tokens=3000)

    print(f"\n{'═'*60}")
    print("FINAL OUTPUT")
    print("═"*60)
    print(final)
    return final


# ──────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────

if __name__ == "__main__":
    task = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Explain the key differences between RAG and fine-tuning for LLMs"
    )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("❌  Set ANTHROPIC_API_KEY first.")
        sys.exit(1)

    asyncio.run(orchestrate(task))
