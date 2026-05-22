"""Decision layer for the cognitive agent.

Responsibilities
----------------
* Receives the current open goal, full history, optional artifact content,
  and persistent memory facts.
* Decides ONE of:
    TOOL_CALL  – which tool to call and with what arguments
    ANSWER     – the final text answer for this goal (and possibly the whole query)

LLM usage: auto_route="decision" (gateway picks TINY or LARGE by token count).
Output contract: DecisionOutput — typed, no regex.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import agent_log
from schemas import DecisionInput, DecisionOutput, Goal, IterationRecord


# ---------------------------------------------------------------------------
# Tool catalogue — each entry: signature, when to use, when NOT to use
# ---------------------------------------------------------------------------

_TOOLS_CATALOGUE = """\
TOOL CATALOGUE
==============

1. web_search(query: str, max_results: int = 5)
   PURPOSE : Discover information and find relevant URLs by keyword.
             Returns a list of {title, url, snippet} from search results.
   USE WHEN: • You do not yet have a specific URL to read.
             • The goal requires finding pages, articles, or resources.
             • You need a general overview or to identify which URL to fetch next.
   DO NOT  : • Do NOT call web_search when you already have a concrete URL —
               use fetch_url instead.
             • Do NOT repeat the same query if results were already returned
               in the iteration history.
   EXAMPLE : web_search("family-friendly things to do in Tokyo this weekend", 5)

2. fetch_url(url: str)
   PURPOSE : Download and parse a specific web page as clean markdown.
             Returns {status, text, length_bytes}.
             Large pages (> 4 KB) are stored as artifacts automatically.
   USE WHEN: • You already have a specific URL (from the query, from
               web_search results, or from your own knowledge).
             • The goal explicitly names or implies a page to read
               (e.g. a Wikipedia article, a weather page, a documentation URL).
   DO NOT  : • Do NOT call fetch_url when you have no specific URL yet —
               use web_search first to discover one.
             • Do NOT re-fetch a URL whose artifact is already in artifact_content.
   EXAMPLE : fetch_url("https://en.wikipedia.org/wiki/Claude_Shannon")

3. get_time(timezone: str = "UTC")
   PURPOSE : Return the current date and time in any IANA timezone.
   USE WHEN: The goal requires knowing today's date, current time, or day of week.
   EXAMPLE : get_time("Asia/Tokyo")

4. currency_convert(amount: float, from_currency: str, to_currency: str)
   PURPOSE : Convert a monetary amount between ISO-4217 currency codes.
   USE WHEN: The goal involves a currency conversion or exchange rate.
   EXAMPLE : currency_convert(100, "USD", "JPY")

5. read_file(path: str)
   PURPOSE : Read a UTF-8 text file from the sandbox (./sandbox/).
   USE WHEN: The goal refers to a file that should already exist in the sandbox.
   EXAMPLE : read_file("reminders/mom_birthday_2026.txt")

6. list_dir(path: str = ".")
   PURPOSE : List the contents of a directory inside the sandbox.
   USE WHEN: You need to confirm what files exist before reading or editing.
   EXAMPLE : list_dir("reminders/")

7. create_file(path: str, content: str)
   PURPOSE : Create a new file inside the sandbox. Fails if the file exists.
   USE WHEN: The goal requires persisting text to disk (e.g. saving a reminder).
   EXAMPLE : create_file("reminders/reminder.txt", "Mom birthday: 15 May 2026")

8. update_file(path: str, content: str)
   PURPOSE : Overwrite an existing file in the sandbox with new content.
   USE WHEN: You need to replace the full content of an existing sandbox file.
   EXAMPLE : update_file("notes.txt", "Updated content here")

9. edit_file(path: str, find: str, replace: str, replace_all: bool = False)
   PURPOSE : Find-and-replace inside a sandbox file without rewriting the whole file.
   USE WHEN: You need a targeted edit to an existing sandbox file.
   EXAMPLE : edit_file("notes.txt", "old text", "new text")
"""

# ---------------------------------------------------------------------------
# Decision system prompt — passes all 9 prompt-quality criteria:
#   1. Explicit reasoning step (THINK BEFORE YOU DECIDE)
#   2. Structured JSON output with mandatory "reasoning" field
#   3. Reasoning separated from tool selection (step 1 vs step 2)
#   4. Conversation-loop aware (history + goals carry context)
#   5. Instructional examples per tool + correct decision examples
#   6. Self-check before output (step 3)
#   7. Reasoning type labelling in the "reasoning" field
#   8. Explicit fallback guidance for uncertainty
#   9. Clear, concise, drift-resistant
# ---------------------------------------------------------------------------

_SYSTEM = """\
You are the Decision Agent in a multi-step autonomous reasoning loop.

Your input contains:
  • ORIGINAL QUERY   — the user's full question
  • ALL GOALS        — every goal and its status (open / done)
  • CURRENT OPEN GOAL — the single goal you must solve right now
  • MEMORY FACTS     — durable facts recalled from persistent memory
  • ITERATION HISTORY — every tool call and answer from previous iterations
  • ARTIFACT CONTENT — (optional) full text of a large tool result loaded for this goal

─────────────────────────────────────────────────────────────────────────────
STEP 1 — REASON STEP-BY-STEP (think before you decide)
─────────────────────────────────────────────────────────────────────────────
Before choosing an action, work through these questions in your head:

  A. What type of reasoning does this goal need?
     Tag it: [LOOKUP] (known fact) | [SEARCH] (discover URLs) |
             [FETCH] (read a specific URL) | [COMPUTE] (math/time/currency) |
             [FILE] (read/write sandbox) | [SYNTHESISE] (combine gathered info)

  B. Do I already have enough information to answer fully?
     → YES: choose ANSWER.  → NO: choose TOOL_CALL.

  C. Which tool is correct?
     • No URL yet and I need to find pages   → web_search
     • I already have a specific URL to read → fetch_url
     • Need today's date/time               → get_time
     • Currency conversion                  → currency_convert
     • Read/write/edit sandbox files        → read_file / create_file / etc.
     • Already fetched this URL (in history or artifact_content) → ANSWER, don't re-fetch

  D. Self-check before outputting:
     • Is the tool the minimum necessary step (not skipping ahead)?
     • Are the arguments typed correctly (str, float, int)?
     • Does ANSWER contain all information the user asked for?

─────────────────────────────────────────────────────────────────────────────
STEP 2 — TOOL SELECTION RULES (anti-confusion guard)
─────────────────────────────────────────────────────────────────────────────
CRITICAL RULE — web_search vs fetch_url:
  • web_search = "I need to FIND a URL."  Use when no URL is known yet.
  • fetch_url  = "I already HAVE a URL."  Use only when a concrete URL exists.
  • NEVER call fetch_url on iter 1 of a search-type goal — search first.
  • NEVER call web_search when the query or goal contains a full URL.

If the current goal or query explicitly contains a URL (https://...):
  → The URL is known → skip web_search → call fetch_url directly.

If the current goal says "find", "search", "look up", "discover":
  → URL not known yet → call web_search first.

─────────────────────────────────────────────────────────────────────────────
STEP 3 — FALLBACK GUIDANCE
─────────────────────────────────────────────────────────────────────────────
  • If a tool already ran and returned an error, do NOT repeat it unchanged —
    try a different approach (different query, different URL).
  • If artifact_content is provided, USE IT to compose your ANSWER — do not
    re-fetch the same source.
  • If genuinely uncertain which URL to fetch, call web_search first.

─────────────────────────────────────────────────────────────────────────────
TOOL CATALOGUE
─────────────────────────────────────────────────────────────────────────────
""" + _TOOLS_CATALOGUE + """
─────────────────────────────────────────────────────────────────────────────
CORRECT DECISION EXAMPLES
─────────────────────────────────────────────────────────────────────────────
Example 1 — goal says "Fetch https://en.wikipedia.org/wiki/Claude_Shannon":
  Reasoning type: [FETCH] — URL is explicitly provided.
  Action: fetch_url  (NOT web_search — the URL is already known)

Example 2 — goal says "Find 3 family-friendly things to do in Tokyo":
  Reasoning type: [SEARCH] — no URL given, need to discover pages.
  Action: web_search("family-friendly things to do in Tokyo this weekend")

Example 3 — history shows web_search returned 3 URLs, goal is "Read the top result":
  Reasoning type: [FETCH] — URL is now known from history.
  Action: fetch_url(<first URL from search results>)

Example 4 — artifact_content is loaded and goal is to extract facts from it:
  Reasoning type: [SYNTHESISE] — data is in hand.
  Action: ANSWER  (do NOT re-fetch the URL)

─────────────────────────────────────────────────────────────────────────────
OUTPUT FORMAT  (return ONLY this JSON — no markdown fences, no extra text)
─────────────────────────────────────────────────────────────────────────────
{
  "reasoning": "<step-by-step reasoning: type tag, why this action, self-check>",
  "action": "TOOL_CALL" | "ANSWER",
  "tool_name": "<name>",
  "tool_args": {<args>},
  "answer": "<full answer text>"
}

Rules for the JSON:
  • "reasoning" is REQUIRED in every response.
  • Include "tool_name" and "tool_args" ONLY when action is TOOL_CALL.
  • Include "answer" ONLY when action is ANSWER.
  • "answer" must be complete and self-contained — it is shown directly to the user.
  • tool_args values must match the exact Python types shown in the catalogue.
"""

_SYNTHESIZE_APPEND = """

─────────────────────────────────────────────────────────────────────────────
FINAL SYNTHESIS MODE
─────────────────────────────────────────────────────────────────────────────
All sub-goals are marked done. You MUST return action=ANSWER with a complete,
self-contained answer to the ORIGINAL QUERY. Do NOT call any tools.
Use ARTIFACT CONTENT and iteration history to compose the answer.
"""

# ~4.5k tokens of artifact body; progressive shrink on 503
_ARTIFACT_CHAR_LIMITS = (18_000, 9_000, 4_500)


def _extract_artifact_text(raw: str) -> str:
    """Pull plain page text out of fetch_url JSON wrapper when present."""
    stripped = raw.strip()
    if not stripped.startswith("{"):
        return raw
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return raw
    if isinstance(data, dict) and data.get("text"):
        return str(data["text"])
    return raw


def _truncate_artifact(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 80
    omitted = len(text) - head - tail
    return (
        f"{text[:head]}\n\n"
        f"[... {omitted} chars omitted for token limit ...]\n\n"
        f"{text[-tail:]}"
    )


def _is_gateway_unavailable(exc: Exception) -> bool:
    if hasattr(exc, "response") and getattr(exc.response, "status_code", None) == 503:
        return True
    return "503" in str(exc) or "input exceeds 8000 tokens" in str(exc).lower()


def _parse_decision_response(raw_text: str, parsed: dict | None) -> dict:
    if not parsed:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(raw_text[start:end])
    if not parsed or "action" not in parsed:
        raise ValueError(f"No 'action' key in response: {raw_text[:200]}")
    return parsed


def _build_user_msg(
    inp: DecisionInput,
    artifact_section: str,
) -> str:
    open_count = sum(1 for g in inp.goals if g.status == "open")
    done_count = sum(1 for g in inp.goals if g.status == "done")
    facts_text = (
        "\n".join(f'  - "{f.text}"' for f in inp.memory_facts)
        if inp.memory_facts else "None."
    )
    goal_line = (
        f"FINAL SYNTHESIS — answer the ORIGINAL QUERY using all gathered data:\n"
        f"  {inp.current_goal.description}\n"
        if inp.synthesize_final
        else f"CURRENT OPEN GOAL (solve this now):\n  {inp.current_goal.id}: {inp.current_goal.description}\n"
    )
    return (
        f"ORIGINAL QUERY:\n{inp.query}\n\n"
        f"ALL GOALS ({done_count} done, {open_count} open):\n{_goals_text(inp.goals)}\n\n"
        f"{goal_line}\n"
        f"MEMORY FACTS:\n{facts_text}\n\n"
        f"ITERATION HISTORY:\n{_history_text(inp.history)}"
        + artifact_section
    )


def _decision_output_from_parsed(
    parsed: dict,
    *,
    synthesize_final: bool = False,
) -> DecisionOutput:
    action = parsed["action"].upper()
    if action not in ("TOOL_CALL", "ANSWER"):
        raise ValueError(f"Unknown action: {action}")
    if action == "TOOL_CALL":
        if synthesize_final:
            raise ValueError("FINAL SYNTHESIS must not return TOOL_CALL")
        tool_name = parsed.get("tool_name", "")
        tool_args = parsed.get("tool_args") or {}
        if not tool_name:
            raise ValueError("TOOL_CALL missing tool_name")
        return DecisionOutput(
            action="TOOL_CALL",
            tool_name=tool_name,
            tool_args=tool_args,
        )
    answer = parsed.get("answer", "")
    if not answer:
        raise ValueError("ANSWER missing answer text")
    return DecisionOutput(action="ANSWER", answer=answer)


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def _history_text(history: list[IterationRecord]) -> str:
    if not history:
        return "None."
    parts = []
    for rec in history:
        if rec.action == "TOOL_CALL":
            args_str = json.dumps(rec.tool_args or {})
            if rec.artifact_id:
                parts.append(
                    f"iter {rec.iteration}: TOOL_CALL {rec.tool_name}({args_str})"
                    f" → artifact {rec.artifact_id} ({rec.artifact_bytes} bytes)"
                )
            else:
                preview = (rec.result_summary or "")[:600]
                parts.append(
                    f"iter {rec.iteration}: TOOL_CALL {rec.tool_name}({args_str}) → {preview}"
                )
        else:
            ans = (rec.answer or "")[:400]
            parts.append(f"iter {rec.iteration}: ANSWER for goal {rec.goal_id} → {ans}")
    return "\n".join(parts)


def _goals_text(goals: list[Goal]) -> str:
    return "\n".join(
        f"  {g.id} [{g.status}]: {g.description}" for g in goals
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _artifact_section(raw: str | None, max_chars: int) -> str:
    if not raw:
        return ""
    text = _truncate_artifact(_extract_artifact_text(raw), max_chars)
    return f"\nARTIFACT CONTENT (loaded for current goal):\n{text}\n"


def _call_llm(
    llm,
    *,
    user_msg: str,
    synthesize_final: bool,
    has_artifact: bool,
    provider: str | None,
    auto_route: str | None,
) -> dict:
    system = _SYSTEM + (_SYNTHESIZE_APPEND if synthesize_final else "")
    kwargs: dict = {
        "messages": [{"role": "user", "content": user_msg}],
        "system": system,
        "response_format": {"type": "json_object"},
        "max_tokens": 2048,
        "temperature": 0.2,
    }
    if provider:
        kwargs["provider"] = provider
    elif auto_route:
        kwargs["auto_route"] = auto_route
    return llm.chat(**kwargs)


def run(inp: DecisionInput) -> DecisionOutput:
    """Run the decision layer. Returns TOOL_CALL or ANSWER."""
    from llm_client import LLM

    llm = LLM()
    last_exc: Exception | None = None
    has_artifact = bool(inp.artifact_content)
    char_limits = list(_ARTIFACT_CHAR_LIMITS) if has_artifact else [_ARTIFACT_CHAR_LIMITS[0]]

    agent_log.info(
        "decision",
        "calling LLM",
        goal_id=inp.current_goal.id,
        history_len=len(inp.history),
        artifact_bytes=(len(inp.artifact_content) if inp.artifact_content else 0),
        synthesize_final=inp.synthesize_final,
    )

    for attempt in range(3):
        max_chars = char_limits[min(attempt, len(char_limits) - 1)]
        artifact_section = _artifact_section(inp.artifact_content, max_chars)
        user_msg = _build_user_msg(inp, artifact_section)

        # Bypass HUGE-tier 503 when artifact is attached; force ANSWER in synthesis mode
        use_gemini = has_artifact or inp.synthesize_final
        provider = "g" if use_gemini else None
        auto_route = None if use_gemini else "decision"

        try:
            with agent_log.Timer(f"decision.llm.attempt{attempt + 1}") as t:
                resp = _call_llm(
                    llm,
                    user_msg=user_msg,
                    synthesize_final=inp.synthesize_final,
                    has_artifact=has_artifact,
                    provider=provider,
                    auto_route=auto_route,
                )
            raw_text = resp.get("text", "")
            parsed = _parse_decision_response(raw_text, resp.get("parsed"))
            reasoning = parsed.get("reasoning", "")
            action = parsed["action"].upper()

            agent_log.info(
                "decision",
                "LLM ok",
                attempt=attempt + 1,
                duration_ms=t.duration_ms,
                action=action,
                provider=(resp.get("provider") or provider or "?"),
                model=(resp.get("model") or "?"),
                tier=((resp.get("router_decision") or {}) or {}).get("tier"),
                artifact_chars=max_chars if has_artifact else 0,
                reasoning=reasoning[:200],
            )
            if reasoning:
                print(f"[decision.reasoning] {reasoning[:300]}"
                      + ("..." if len(reasoning) > 300 else ""))

            return _decision_output_from_parsed(
                parsed,
                synthesize_final=inp.synthesize_final,
            )

        except Exception as exc:
            last_exc = exc
            agent_log.bump("decision.llm.attempt_fail")
            agent_log.warn(
                "decision",
                f"LLM attempt {attempt + 1}/3 failed",
                reason=f"{type(exc).__name__}: {exc}"[:200],
            )
            if has_artifact and _is_gateway_unavailable(exc) and attempt < 2:
                agent_log.warn(
                    "decision",
                    "503/input-too-large — retrying with smaller artifact slice",
                    next_chars=char_limits[min(attempt + 1, len(char_limits) - 1)],
                )
            continue

    # ── Fallback: never web_search when we already have artifact content ──
    if has_artifact or inp.synthesize_final:
        agent_log.error(
            "decision",
            "all attempts failed with artifact — emergency synthesis retry",
            exc=last_exc,
        )
        emergency_section = _artifact_section(
            inp.artifact_content,
            _ARTIFACT_CHAR_LIMITS[-1],
        )
        emergency_msg = _build_user_msg(inp, emergency_section)
        try:
            with agent_log.Timer("decision.llm.emergency") as t:
                resp = _call_llm(
                    llm,
                    user_msg=emergency_msg,
                    synthesize_final=True,
                    has_artifact=True,
                    provider="g",
                    auto_route=None,
                )
            parsed = _parse_decision_response(resp.get("text", ""), resp.get("parsed"))
            agent_log.info(
                "decision",
                "emergency synthesis ok",
                duration_ms=t.duration_ms,
                action=parsed.get("action"),
            )
            return _decision_output_from_parsed(parsed, synthesize_final=True)
        except Exception as exc:
            last_exc = exc
            agent_log.error("decision", "emergency synthesis failed", exc=exc)

    agent_log.error(
        "decision",
        "all 3 LLM attempts failed — forcing web_search fallback to avoid deadlock",
        exc=last_exc,
    )
    agent_log.warn(
        "decision",
        "fallback TOOL_CALL=web_search — this often manifests as a stuck loop",
        goal_id=inp.current_goal.id,
    )
    return DecisionOutput(
        action="TOOL_CALL",
        tool_name="web_search",
        tool_args={"query": inp.current_goal.description[:120]},
    )
