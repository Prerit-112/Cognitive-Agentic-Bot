"""Perception layer for the cognitive agent.

Responsibilities
----------------
* Decompose the user query into atomic, unambiguous goals on the first call.
* Track goal status (open / done) based on iteration history on subsequent calls.
* Attach artifact IDs to goals that have a directly relevant artifact available.

LLM usage: strong model via auto_route="perception" (routes to Gemini / LARGE tier).
Output contract: PerceptionOutput with typed Goal list — no regex, no free-form text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import agent_log
from schemas import (
    Goal,
    IterationRecord,
    MemoryFact,
    PerceptionInput,
    PerceptionOutput,
)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

_SYSTEM = """\
You are the Perception Agent in a multi-step autonomous reasoning loop.
Your job is to decompose a user query into trackable goals on the first
iteration, and then update goal statuses on every subsequent iteration.

─────────────────────────────────────────────────────────────────────────────
STEP 1 — REASON BEFORE YOU OUTPUT (think step-by-step)
─────────────────────────────────────────────────────────────────────────────
Before writing any JSON, work through these questions:

  A. Identify the reasoning type needed:
     [DECOMPOSE] first iteration — break query into atomic sub-tasks
     [UPDATE]    subsequent iteration — mark completed goals done

  B. For [DECOMPOSE]:
     - How many distinct, independently verifiable sub-tasks does the query have?
     - A single-step query gets exactly ONE goal.
     - A multi-step query (fetch + extract, search + compare) gets 2–4 goals.
     - Each goal description must be a complete, self-contained instruction.

  C. For [UPDATE]:
     - For each existing goal: is there CLEAR EVIDENCE in the history that it
       was directly addressed (tool call returned data, or an ANSWER was given)?
     - If evidence exists → status = "done".
     - If no evidence yet → status = "open" (unchanged).
     - If an open goal has a directly relevant artifact available, set artifact_id.
     - Extraction / synthesis goals (description mentions extract, summarize,
       compile, or answer from fetched content) are ONLY "done" when history
       contains an ANSWER that addresses them — a TOOL_CALL alone is NOT enough.

  D. Self-check before outputting:
     - Is "goals" a non-empty list? (CRITICAL — empty list is INVALID)
     - Does every goal object have "id", "description", "status"?
     - Have I avoided adding goals not present in the original query?
     - Is my reasoning concise and honest about what evidence I saw?

─────────────────────────────────────────────────────────────────────────────
RULES
─────────────────────────────────────────────────────────────────────────────
  • "goals" MUST contain at least one entry. An empty list is a fatal error.
  • NEVER invent goals not found in the original query.
  • NEVER remove goals — only change status from "open" to "done".
  • Artifact IDs look like art:XXXXXXXXXXXXXXXX (16 hex chars after the colon).
  • Assign artifact_id only to the MOST RECENT artifact relevant to that goal.
  • If uncertain whether a goal is done, keep it "open" (conservative).
  • Memory facts are already known — do not create goals to re-fetch them.

─────────────────────────────────────────────────────────────────────────────
EXAMPLES
─────────────────────────────────────────────────────────────────────────────
Example 1 — single-step fetch query (iteration 1):
  Query: "Fetch https://en.wikipedia.org/wiki/Claude_Shannon and give me
          his birth date, death date, and three contributions."
  Reasoning type: [DECOMPOSE] — two sub-tasks: fetch the page, then extract facts.
  Output:
  {
    "goals": [
      {"id": "g1", "description": "Fetch the Wikipedia page for Claude Shannon from https://en.wikipedia.org/wiki/Claude_Shannon", "status": "open", "artifact_id": null},
      {"id": "g2", "description": "Extract birth date, death date, and three key contributions to information theory from the fetched content", "status": "open", "artifact_id": null}
    ],
    "reasoning": "[DECOMPOSE] Two sub-tasks: fetching is separate from extracting."
  }

Example 2 — update after fetch (iteration 2, artifact available):
  History: iter 1 fetch_url → artifact art:abc123 (150000 bytes)
  Reasoning type: [UPDATE] — g1 was fetched; attach artifact to g2 so decision can answer.
  Output:
  {
    "goals": [
      {"id": "g1", "description": "Fetch the Wikipedia page...", "status": "done", "artifact_id": null},
      {"id": "g2", "description": "Extract birth date, death date...", "status": "open", "artifact_id": "art:abc123"}
    ],
    "reasoning": "[UPDATE] g1 done: fetch_url returned artifact art:abc123. Attaching to g2."
  }

Example 3 — single-step search query (iteration 1):
  Query: "Find 3 family-friendly things to do in Tokyo this weekend."
  Reasoning type: [DECOMPOSE] — one action needed.
  Output:
  {
    "goals": [
      {"id": "g1", "description": "Search for 3 family-friendly activities in Tokyo this weekend", "status": "open", "artifact_id": null}
    ],
    "reasoning": "[DECOMPOSE] Single search task — one goal is sufficient."
  }

─────────────────────────────────────────────────────────────────────────────
OUTPUT FORMAT  (return ONLY this JSON — no markdown fences, no extra text)
─────────────────────────────────────────────────────────────────────────────
{
  "goals": [
    {"id": "g1", "description": "...", "status": "open"|"done", "artifact_id": null|"art:XXXX"},
    ...
  ],
  "reasoning": "<[type] step-by-step explanation of decomposition or status update>"
}

REMINDER: "goals" must NEVER be an empty list [].
"""


def _build_history_text(history: list[IterationRecord]) -> str:
    if not history:
        return "No previous iterations."
    lines = []
    for rec in history:
        if rec.action == "TOOL_CALL":
            args_str = json.dumps(rec.tool_args or {}, ensure_ascii=False)
            if rec.artifact_id:
                lines.append(
                    f"  iter {rec.iteration}: TOOL_CALL {rec.tool_name}({args_str})"
                    f" → artifact {rec.artifact_id} ({rec.artifact_bytes} bytes)"
                )
            else:
                preview = (rec.result_summary or "")[:300]
                lines.append(
                    f"  iter {rec.iteration}: TOOL_CALL {rec.tool_name}({args_str})"
                    f" → {preview}"
                )
        else:
            ans = (rec.answer or "")[:400]
            lines.append(f"  iter {rec.iteration}: ANSWER for goal {rec.goal_id} → {ans}")
    return "\n".join(lines)


def _build_facts_text(facts: list[MemoryFact]) -> str:
    if not facts:
        return "None."
    return "\n".join(f'  - "{f.text}" (keywords: {", ".join(f.keywords)})' for f in facts)


def _build_goals_text(goals: list[Goal]) -> str:
    if not goals:
        return "None yet (first iteration)."
    lines = []
    for g in goals:
        art = f" [artifact: {g.artifact_id}]" if g.artifact_id else ""
        lines.append(f"  {g.id} [{g.status}]: {g.description}{art}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _parse_perception_response(resp: dict, raw_text_override: str | None = None) -> PerceptionOutput:
    """Validate gateway/OpenAI JSON into PerceptionOutput."""
    raw_text = raw_text_override if raw_text_override is not None else resp.get("text", "")
    parsed = resp.get("parsed")
    if not parsed:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(raw_text[start:end])

    if not parsed or "goals" not in parsed:
        raise ValueError(f"No 'goals' key in response: {raw_text[:200]}")

    goals = [Goal(**g) for g in parsed["goals"]]
    if not goals:
        raise ValueError(
            "LLM returned an empty goals list — 'goals' must have at least "
            f"one entry. Raw: {raw_text[:200]}"
        )

    reasoning = parsed.get("reasoning", "")
    return PerceptionOutput(goals=goals, reasoning=reasoning)


def _log_perception_ok(
    *,
    label: str,
    duration_ms: int,
    goals: int,
    resp: dict,
    reasoning: str,
) -> None:
    agent_log.info(
        "perception",
        "LLM ok",
        attempt=label,
        duration_ms=duration_ms,
        goals=goals,
        provider=(resp.get("provider") or "?"),
        model=(resp.get("model") or "?"),
        tier=((resp.get("router_decision") or {}) or {}).get("tier"),
        reasoning=reasoning[:200],
    )
    if reasoning:
        print(f"[perception.reasoning] {reasoning[:300]}"
              + ("..." if len(reasoning) > 300 else ""))


def _perception_llm_kwargs(user_msg: str) -> dict:
    """Gateway kwargs — always auto_route=perception, never explicit provider."""
    return {
        "messages": [{"role": "user", "content": user_msg}],
        "system": _SYSTEM,
        "auto_route": "perception",
        "response_format": {"type": "json_object"},
        "max_tokens": 2048,
    }


def _catch_all_fallback(inp: PerceptionInput, last_exc: Exception | None) -> PerceptionOutput:
    agent_log.error("perception", "all LLM attempts failed — using fallback", exc=last_exc)
    if inp.goals:
        agent_log.warn("perception", "fallback: keeping existing goals (no progress this iter)")
        return PerceptionOutput(goals=inp.goals, reasoning=f"LLM error: {last_exc}")
    agent_log.warn("perception", "fallback: synthesised single catch-all goal from raw query")
    return PerceptionOutput(
        goals=[Goal(id="g1", description=inp.query, status="open")],
        reasoning=f"LLM error, fallback goal created: {last_exc}",
    )


def run(inp: PerceptionInput) -> PerceptionOutput:
    """Run the perception layer. Returns goals with updated statuses."""
    from llm_client import LLM, openai_configured

    history_text = _build_history_text(inp.history)
    facts_text = _build_facts_text(inp.memory_hits)
    goals_text = _build_goals_text(inp.goals)

    user_msg = (
        f"USER QUERY:\n{inp.query}\n\n"
        f"ITERATION: {inp.iteration}\n\n"
        f"PERSISTENT MEMORY FACTS:\n{facts_text}\n\n"
        f"EXISTING GOALS:\n{goals_text}\n\n"
        f"ITERATION HISTORY:\n{history_text}"
    )

    llm = LLM()
    llm_kwargs = _perception_llm_kwargs(user_msg)
    last_exc: Exception | None = None
    agent_log.info(
        "perception",
        "calling LLM",
        iteration=inp.iteration,
        existing_goals=len(inp.goals or []),
        history_len=len(inp.history),
        auto_route="perception",
    )

    # ── Attempts 1–3: LLM Gateway only (auto_route=perception) ───────────────
    for attempt in range(3):
        try:
            with agent_log.Timer(f"perception.llm.attempt{attempt + 1}") as t:
                resp = llm.gateway_chat(**llm_kwargs)
            out = _parse_perception_response(resp)
            _log_perception_ok(
                label=str(attempt + 1),
                duration_ms=t.duration_ms,
                goals=len(out.goals),
                resp=resp,
                reasoning=out.reasoning,
            )
            return out
        except Exception as exc:
            last_exc = exc
            agent_log.bump("perception.llm.attempt_fail")
            agent_log.warn(
                "perception",
                f"gateway attempt {attempt + 1}/3 failed",
                reason=f"{type(exc).__name__}: {exc}"[:200],
            )

    # ── Attempt 4: OpenAI direct fallback ────────────────────────────────────
    if openai_configured():
        agent_log.warn(
            "perception",
            "gateway exhausted — trying OpenAI fallback",
            auto_route="perception",
        )
        try:
            with agent_log.Timer("perception.llm.openai_fallback") as t:
                resp = llm.openai_chat(**llm_kwargs)
            out = _parse_perception_response(resp)
            _log_perception_ok(
                label="openai-fallback",
                duration_ms=t.duration_ms,
                goals=len(out.goals),
                resp=resp,
                reasoning=out.reasoning,
            )
            return out
        except Exception as exc:
            last_exc = exc
            agent_log.bump("perception.llm.attempt_fail")
            agent_log.warn(
                "perception",
                "OpenAI fallback failed",
                reason=f"{type(exc).__name__}: {exc}"[:200],
            )
    else:
        agent_log.warn(
            "perception",
            "OpenAI fallback skipped — OPENAI_API_KEY not set in .env",
        )

    # ── Final: synthesised catch-all goal ────────────────────────────────────
    return _catch_all_fallback(inp, last_exc)
