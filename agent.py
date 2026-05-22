"""Cognitive-layer orchestration loop.

Architecture
------------
  memory → perception → decision → action
             ↑___________________________↓  (loop)

Four cognitive roles, strict Pydantic v2 contracts at every boundary.
LLM Gateway V3 is the substrate for every LLM call.
MCP server (stdio) handles all tool dispatch.

Usage
-----
  uv run agent.py "your query here"
  uv run agent.py --clean          # wipe state/ between runs
  uv run agent.py --clean-artifacts  # clear only per-run artifacts

Durable-memory example (two runs):
  Run 1:  uv run agent.py "My mom's birthday is 15 May 2026. Remember that ..."
  Run 2:  uv run agent.py "When is mom's birthday?"
"""
from __future__ import annotations

import json
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

# Make local modules importable even when invoked with `uv run`
sys.path.insert(0, str(Path(__file__).parent))

import action
import agent_log
import decision
import memory
import perception
from schemas import (
    ActionInput,
    DecisionInput,
    Goal,
    IterationRecord,
    MemoryReadInput,
    MemoryRememberInput,
    PerceptionInput,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_ITER = 12               # hard ceiling — query D needs ~5, allow double
ARTIFACT_THRESHOLD = 4096   # bytes — results larger than this become artifacts


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _hr(n: int) -> None:
    print(f"\n─── iter {n} ───")


def _print_goals(goals) -> None:
    for g in goals:
        tag = "[done]" if g.status == "done" else "[open]"
        art = f"\n                  attach={g.artifact_id}" if (g.artifact_id and g.status == "open") else ""
        print(f"[perception]    {tag} {g.description}{art}")


def _wrap(text: str, width: int = 80, indent: str = "                ") -> str:
    return textwrap.fill(text, width=width, subsequent_indent=indent)


# ---------------------------------------------------------------------------
# Gateway health check
# ---------------------------------------------------------------------------

def _check_gateway() -> None:
    import httpx

    from llm_client import openai_configured

    url = "http://localhost:8101/v1/capabilities"
    try:
        r = httpx.get(url, timeout=5)
        r.raise_for_status()
        agent_log.info("gateway", "health ok", url=url, status=r.status_code)
    except Exception as exc:
        agent_log.error("gateway", "health check failed", exc=exc, url=url)
        if openai_configured():
            agent_log.warn(
                "gateway",
                "unreachable but OPENAI_API_KEY set — agent will use OpenAI fallback",
            )
            print(
                f"\n[warn] LLM Gateway V3 is not reachable at {url}\n"
                f"       OPENAI_API_KEY is set — cognitive layers will fall back to OpenAI.\n"
                f"       Detail: {exc}\n"
            )
            return
        print(
            f"\n[ERROR] LLM Gateway V3 is not reachable at {url}\n"
            f"        Start it first:  cd llm_gateway/llm_gatewayV3 && uv run main.py\n"
            f"        Or set OPENAI_API_KEY in .env for direct OpenAI fallback.\n"
            f"        Detail: {exc}\n",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Stall detection
# ---------------------------------------------------------------------------

def _tool_signature(rec: IterationRecord) -> str:
    """Stable string fingerprint of a TOOL_CALL for repetition detection."""
    return f"{rec.tool_name}|{json.dumps(rec.tool_args or {}, sort_keys=True, ensure_ascii=False)}"


def _best_artifact_from_history(history: list[IterationRecord]) -> str | None:
    """Prefer the largest artifact — usually the primary fetched page, not search snippets."""
    best: tuple[int, str] | None = None
    for rec in history:
        if not rec.artifact_id:
            continue
        content = memory.get_artifact(rec.artifact_id)
        if not content:
            continue
        size = rec.artifact_bytes or len(content.encode("utf-8"))
        if best is None or size > best[0]:
            best = (size, content)
    return best[1] if best else None


def _run_final_synthesis(
    *,
    query: str,
    goals: list[Goal],
    history: list[IterationRecord],
    memory_hits,
    iteration: int,
) -> tuple[str, list[IterationRecord]]:
    """One last decision pass when all goals are done but no ANSWER exists."""
    artifact_content = _best_artifact_from_history(history)
    if artifact_content:
        size = len(artifact_content.encode("utf-8"))
        print(f"[attach]        (synthesis) largest recent artifact ({size} bytes)")

    synth_goal = Goal(
        id="final",
        description="Synthesize a complete final answer to the ORIGINAL QUERY",
        status="open",
    )
    agent_log.info("loop", "final synthesis — all goals done, no ANSWER yet")

    with agent_log.Timer("decision.run") as t_dec:
        d_out = decision.run(
            DecisionInput(
                query=query,
                goals=goals,
                current_goal=synth_goal,
                history=history,
                artifact_content=artifact_content,
                memory_facts=memory_hits,
                synthesize_final=True,
            )
        )
    print(f"[diag] decision (synthesis): {t_dec.duration_ms} ms, action={d_out.action}")

    if d_out.action != "ANSWER" or not d_out.answer:
        agent_log.warn(
            "loop",
            "final synthesis did not produce ANSWER",
            action=d_out.action,
        )
        return "", history

    answer = d_out.answer
    preview = answer[:120]
    print(f"[decision]      ANSWER: {preview}" + ("..." if len(answer) > 120 else ""))
    history = history + [
        IterationRecord(
            iteration=iteration,
            goal_id="final",
            action="ANSWER",
            answer=answer,
        )
    ]
    return answer, history


def _detect_stall(history: list[IterationRecord]) -> str | None:
    """Return a human-readable stall reason, or None if the loop is healthy.

    Two stall patterns we care about:
      1. The last 3 TOOL_CALLs are identical (same tool + same args).
      2. The last 5 iterations are all TOOL_CALLs with no ANSWER.
    """
    tool_recs = [r for r in history if r.action == "TOOL_CALL"]
    if len(tool_recs) >= 3:
        sigs = [_tool_signature(r) for r in tool_recs[-3:]]
        if sigs[0] == sigs[1] == sigs[2]:
            return f"identical TOOL_CALL repeated 3× in a row: {sigs[0][:120]}"
    if len(history) >= 5 and all(r.action == "TOOL_CALL" for r in history[-5:]):
        return "5 consecutive TOOL_CALLs without any ANSWER"
    return None


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------

def run(query: str) -> str:
    """Run the agent on the given query. Returns the final answer string."""

    agent_log.reset_counters()
    agent_log.banner(f"RUN START  {datetime.now().isoformat(timespec='seconds')}  query={query!r}")
    print(f"[diag] log file: {agent_log.log_path()}")

    _check_gateway()

    run_t0 = time.time()
    stall_reason: str | None = None
    stop_reason = "iter_limit"

    # ── Pre-loop: extract and store any persistent fact from the query ──────
    rem_out = memory.remember(MemoryRememberInput(text=query))
    if rem_out.classified and rem_out.fact:
        f = rem_out.fact
        print(
            f"[memory.remember]  classified \"{f.text}\" as fact\n"
            f"                   keywords: {f.keywords}"
        )

    # ── Also clear per-run artifacts so stale IDs don't pollute ─────────────
    memory.clear_artifacts()

    goals = None
    history: list[IterationRecord] = []
    final_answer = ""
    iteration = 0

    for iteration in range(1, MAX_ITER + 1):
        _hr(iteration)
        iter_t0 = time.time()
        agent_log.info("loop", "iteration start", iteration=iteration)

        # ── 1. Memory read ─────────────────────────────────────────────────
        mem_out = memory.read(MemoryReadInput(query=query))
        if mem_out.hits:
            print(f"[memory.read]   {len(mem_out.hits)} hits")
            for hit in mem_out.hits:
                print(f'                fact: "{hit.text}"')

        # ── 2. Perception ──────────────────────────────────────────────────
        with agent_log.Timer("perception.run") as t_perc:
            p_out = perception.run(
                PerceptionInput(
                    query=query,
                    memory_hits=mem_out.hits,
                    iteration=iteration,
                    history=history,
                    goals=goals,
                )
            )
        goals = p_out.goals
        _print_goals(goals)
        print(f"[diag] perception: {t_perc.duration_ms} ms, {len(goals)} goals "
              f"({sum(1 for g in goals if g.status == 'done')} done / "
              f"{sum(1 for g in goals if g.status == 'open')} open)")

        # ── 3. Termination check ───────────────────────────────────────────
        if all(g.status == "done" for g in goals):
            has_answer = bool(final_answer) or any(r.action == "ANSWER" for r in history)
            if has_answer:
                print(f"\n[done] all {len(goals)} goal{'s' if len(goals) != 1 else ''} satisfied")
                stop_reason = "all_goals_done"
                break
            print("\n[loop] all goals done but no ANSWER — running final synthesis")
            final_answer, history = _run_final_synthesis(
                query=query,
                goals=goals,
                history=history,
                memory_hits=mem_out.hits,
                iteration=iteration,
            )
            stop_reason = "all_goals_done"
            break

        # ── 4. Pick first open goal ────────────────────────────────────────
        open_goal = next((g for g in goals if g.status == "open"), None)
        if open_goal is None:
            stop_reason = "no_open_goal"
            break

        # ── 5. Load artifact if perception attached one ────────────────────
        artifact_content: str | None = None
        if open_goal.artifact_id:
            artifact_content = memory.get_artifact(open_goal.artifact_id)
            size = len(artifact_content.encode("utf-8"))
            print(f"[attach]        {open_goal.artifact_id} ({size} bytes)")
            if size == 0:
                agent_log.warn(
                    "loop",
                    "attached artifact is empty / missing on disk",
                    artifact_id=open_goal.artifact_id,
                )

        # ── 6. Decision ────────────────────────────────────────────────────
        with agent_log.Timer("decision.run") as t_dec:
            d_out = decision.run(
                DecisionInput(
                    query=query,
                    goals=goals,
                    current_goal=open_goal,
                    history=history,
                    artifact_content=artifact_content,
                    memory_facts=mem_out.hits,
                )
            )
        print(f"[diag] decision: {t_dec.duration_ms} ms, action={d_out.action}")

        if d_out.action == "ANSWER":
            answer_preview = (d_out.answer or "")[:120]
            print(f"[decision]      ANSWER: {answer_preview}" +
                  ("..." if len(d_out.answer or "") > 120 else ""))
            final_answer = d_out.answer or ""
            history.append(
                IterationRecord(
                    iteration=iteration,
                    goal_id=open_goal.id,
                    action="ANSWER",
                    answer=final_answer,
                )
            )

        else:
            args_display = str(d_out.tool_args)[:120]
            print(f"[decision]      TOOL_CALL: {d_out.tool_name}({args_display})")

            # ── 7. Action ─────────────────────────────────────────────────
            with agent_log.Timer("action.run") as t_act:
                a_out = action.run(
                    ActionInput(
                        tool_name=d_out.tool_name or "",
                        tool_args=d_out.tool_args or {},
                    )
                )
            print(f"[diag] action: {t_act.duration_ms} ms, {a_out.size_bytes} bytes")

            art_id: str | None = None
            if a_out.size_bytes > ARTIFACT_THRESHOLD:
                art_id = memory.store_artifact(a_out.raw)
                result_summary = f"[artifact {art_id}, {a_out.size_bytes} bytes] preview: {a_out.raw[:200]}..."
                print(f"[action]        → [artifact {art_id}, {a_out.size_bytes} bytes]"
                      f" preview: {a_out.raw[:80]}...")
            else:
                result_summary = a_out.raw
                preview = a_out.raw[:200].replace("\n", " ")
                print(f"[action]        → {preview}")

            history.append(
                IterationRecord(
                    iteration=iteration,
                    goal_id=open_goal.id,
                    action="TOOL_CALL",
                    tool_name=d_out.tool_name,
                    tool_args=d_out.tool_args,
                    result_summary=result_summary,
                    artifact_id=art_id,
                    artifact_bytes=a_out.size_bytes if art_id else None,
                )
            )

        agent_log.info(
            "loop",
            "iteration end",
            iteration=iteration,
            iter_ms=int((time.time() - iter_t0) * 1000),
            history_len=len(history),
        )

        # ── 8. Stall detection ────────────────────────────────────────────
        stall_reason = _detect_stall(history)
        if stall_reason is not None:
            agent_log.warn("loop", "STALL detected — breaking", reason=stall_reason)
            stop_reason = "stall_detected"
            break

    else:
        agent_log.warn("loop", f"hit MAX_ITER={MAX_ITER} without all goals done")
        stop_reason = "iter_limit"

    # ── Collect final answer ───────────────────────────────────────────────
    if not final_answer:
        for rec in reversed(history):
            if rec.answer:
                final_answer = rec.answer
                break

    total_ms = int((time.time() - run_t0) * 1000)
    if final_answer:
        print(f"\nFINAL: {_wrap(final_answer)}")
    else:
        print("\n[warn] No ANSWER produced within iteration limit.")

    _print_run_summary(
        query=query,
        iterations=iteration,
        history=history,
        goals=goals or [],
        stop_reason=stop_reason,
        stall_reason=stall_reason,
        total_ms=total_ms,
        produced_answer=bool(final_answer),
    )

    return final_answer


def _print_run_summary(
    *,
    query: str,
    iterations: int,
    history: list[IterationRecord],
    goals: list,
    stop_reason: str,
    stall_reason: str | None,
    total_ms: int,
    produced_answer: bool,
) -> None:
    """Final terminal summary — what happened and why."""
    tool_calls = sum(1 for r in history if r.action == "TOOL_CALL")
    answers = sum(1 for r in history if r.action == "ANSWER")
    open_goals = sum(1 for g in goals if g.status == "open")
    done_goals = sum(1 for g in goals if g.status == "done")
    counters = agent_log.counters()
    last_errors = agent_log.last_errors()

    print("\n─── run summary ───")
    print(f"  query           : {query[:100]}{'...' if len(query) > 100 else ''}")
    print(f"  iterations      : {iterations}/{MAX_ITER}")
    print(f"  total time      : {total_ms} ms")
    print(f"  stop reason     : {stop_reason}")
    if stall_reason:
        print(f"  stall           : {stall_reason}")
    print(f"  goals           : {done_goals} done, {open_goals} open")
    print(f"  tool calls      : {tool_calls}")
    print(f"  answers         : {answers}")
    print(f"  produced answer : {produced_answer}")

    err_counts = {k: v for k, v in counters.items() if k.startswith("errors.")
                  or k.endswith(".attempt_fail")
                  or k == "action.error"}
    if err_counts:
        print("  error counters  :")
        for k in sorted(err_counts):
            print(f"      {k}: {err_counts[k]}")
    if last_errors:
        print("  last error per stage:")
        for tag, reason in last_errors.items():
            print(f"      {tag}: {reason[:160]}")

    if tool_calls > 0:
        print("  tool-call ledger:")
        for r in history:
            if r.action != "TOOL_CALL":
                continue
            args_str = json.dumps(r.tool_args or {}, ensure_ascii=False)[:80]
            tail = (
                f"artifact={r.artifact_id} ({r.artifact_bytes}B)"
                if r.artifact_id else
                f"{(r.result_summary or '')[:60].replace(chr(10), ' ')}"
            )
            print(f"      iter {r.iteration}: {r.tool_name}({args_str}) → {tail}")

    print(f"  log file        : {agent_log.log_path()}")
    print("─── end summary ───")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = sys.argv[1:]

    if not args:
        print(
            "Usage:\n"
            "  uv run agent.py \"your query\"\n"
            "  uv run agent.py --clean\n"
            "  uv run agent.py --clean-artifacts\n"
        )
        sys.exit(0)

    if "--clean" in args:
        memory.clear_all()
        print("[clean] state/ directory wiped (facts + artifacts).")
        remaining = [a for a in args if a != "--clean"]
        if not remaining:
            return
        args = remaining

    if "--clean-artifacts" in args:
        memory.clear_artifacts()
        print("[clean] session artifacts cleared.")
        remaining = [a for a in args if a != "--clean-artifacts"]
        if not remaining:
            return
        args = remaining

    query = " ".join(args)
    run(query)


if __name__ == "__main__":
    main()
