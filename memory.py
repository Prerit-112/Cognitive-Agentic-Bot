"""Memory layer for the cognitive agent.

Responsibilities
----------------
* Persistent facts  – stored in state/memory.json, survive across runs.
* Session artifacts – large tool results stored in state/artifacts/ for this run.
* remember(text)    – LLM classifies whether text contains a fact worth storing.
* read(query)       – pure keyword search, no LLM; returns matching facts.
* store_artifact    – saves content, returns opaque art:XXXX id.
* get_artifact      – retrieves stored artifact content.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import agent_log
from schemas import MemoryFact, MemoryReadInput, MemoryReadOutput, MemoryRememberInput, MemoryRememberOutput

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_BASE = Path(__file__).parent / "state"
_FACTS_PATH = _BASE / "memory.json"
_ART_DIR = _BASE / "artifacts"

_BASE.mkdir(exist_ok=True)
_ART_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Personal-fact pre-screen (avoids LLM cost on factual/research queries)
# ---------------------------------------------------------------------------

# These tokens strongly suggest the query contains a personal fact worth storing.
_PERSONAL_SIGNALS = frozenset([
    "my", "mom", "dad", "mother", "father", "sister", "brother", "wife",
    "husband", "son", "daughter", "birthday", "anniversary", "remember",
    "remind", "prefer", "favourite", "favorite", "live", "work", "name",
    "age", "address", "phone", "email", "allergic", "vegetarian", "vegan",
    "i am", "i'm", "i have", "i like", "i hate", "i love", "i work",
])


def _has_personal_signal(text: str) -> bool:
    """Return True if the text is likely to contain a personal fact worth storing.

    This is a cheap O(n) keyword check done before any LLM call.
    False negatives are acceptable — the cost is missing a fact.
    False positives result in an unnecessary (but cheap) LLM call.
    """
    lower = text.lower()
    return any(signal in lower for signal in _PERSONAL_SIGNALS)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_facts() -> list[MemoryFact]:
    if not _FACTS_PATH.exists():
        return []
    try:
        raw = json.loads(_FACTS_PATH.read_text(encoding="utf-8"))
        return [MemoryFact(**r) for r in raw]
    except Exception:
        return []


def _save_facts(facts: list[MemoryFact]) -> None:
    _FACTS_PATH.write_text(
        json.dumps([f.model_dump() for f in facts], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _llm_classify(text: str) -> dict:
    """Ask a small LLM to extract a persistent fact from text."""
    from llm_client import LLM

    llm = LLM()
    system = (
        "You are a memory classifier. Given user text, extract any personal fact "
        "worth remembering persistently (names, dates, preferences, personal info). "
        "Return ONLY valid JSON with keys 'fact' (string or null) and 'keywords' "
        "(array of lowercase strings). Example: "
        '{"fact": "Mom\'s birthday is 15 May 2026", "keywords": ["mom", "birthday", "may", "2026"]}'
    )
    prompt = f"Extract a persistent fact from this text (or null if none):\n{text}"
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            with agent_log.Timer(f"memory.llm.attempt{attempt + 1}") as t:
                resp = llm.chat(
                    prompt=prompt,
                    system=system,
                    auto_route="memory",
                    response_format={"type": "json_object"},
                    max_tokens=256,
                    temperature=0.0,
                )
            raw_text = resp.get("text", "")
            parsed = resp.get("parsed")
            if not parsed:
                start = raw_text.find("{")
                end = raw_text.rfind("}") + 1
                if start >= 0 and end > start:
                    parsed = json.loads(raw_text[start:end])
            if parsed:
                agent_log.info(
                    "memory.remember",
                    "LLM ok",
                    attempt=attempt + 1,
                    duration_ms=t.duration_ms,
                    provider=(resp.get("provider") or "?"),
                    tier=((resp.get("router_decision") or {}) or {}).get("tier"),
                )
                return parsed
        except Exception as exc:
            last_exc = exc
            agent_log.bump("memory.llm.attempt_fail")
            agent_log.warn(
                "memory.remember",
                f"LLM attempt {attempt + 1}/3 failed",
                reason=f"{type(exc).__name__}: {exc}"[:200],
            )
            continue
    if last_exc is not None:
        agent_log.error(
            "memory.remember",
            "all 3 LLM attempts failed — treating input as fact-free",
            exc=last_exc,
        )
    return {"fact": None, "keywords": []}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def remember(inp: MemoryRememberInput) -> MemoryRememberOutput:
    """Try to extract a persistent fact from the given text and store it.

    Skips the LLM call entirely when the text contains no personal-fact signals —
    saves ~5 s of gateway latency on every research/factual query.
    """
    if not _has_personal_signal(inp.text):
        agent_log.info(
            "memory.remember",
            "skipped LLM — no personal-fact signal in query",
            preview=inp.text[:80],
        )
        return MemoryRememberOutput(fact=None, classified=False)

    result = _llm_classify(inp.text)
    fact_text = result.get("fact")
    keywords = result.get("keywords", [])

    if not fact_text:
        return MemoryRememberOutput(fact=None, classified=False)

    fact = MemoryFact(
        text=fact_text,
        keywords=[str(k).lower() for k in keywords],
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    facts = _load_facts()
    # Deduplicate by text
    if not any(f.text.strip().lower() == fact.text.strip().lower() for f in facts):
        facts.append(fact)
        _save_facts(facts)

    return MemoryRememberOutput(fact=fact, classified=True)


def read(inp: MemoryReadInput) -> MemoryReadOutput:
    """Keyword search over persistent facts. No LLM call."""
    facts = _load_facts()
    query_lower = inp.query.lower()
    query_tokens = set(query_lower.split())

    hits: list[MemoryFact] = []
    for fact in facts:
        kws = [k.lower() for k in fact.keywords]
        if any(kw in query_lower for kw in kws) or any(kw in query_tokens for kw in kws):
            hits.append(fact)

    return MemoryReadOutput(hits=hits)


def store_artifact(content: str) -> str:
    """Store large content as an artifact. Returns opaque art:XXXX id."""
    digest = hashlib.sha1(content.encode("utf-8")).hexdigest()[:16]
    art_id = f"art:{digest}"
    path = _ART_DIR / f"{digest}.txt"
    path.write_text(content, encoding="utf-8")
    return art_id


def get_artifact(art_id: str) -> str:
    """Retrieve artifact content by id (art:XXXX). Returns empty string if missing."""
    digest = art_id.removeprefix("art:")
    path = _ART_DIR / f"{digest}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def clear_artifacts() -> None:
    """Delete all session artifacts. Call at the start of a fresh run."""
    for p in _ART_DIR.glob("*.txt"):
        p.unlink(missing_ok=True)


def list_artifact_ids() -> list[str]:
    return [f"art:{p.stem}" for p in sorted(_ART_DIR.glob("*.txt"))]


def clear_all() -> None:
    """Wipe both facts and artifacts. Used when starting fresh."""
    if _FACTS_PATH.exists():
        _FACTS_PATH.unlink()
    clear_artifacts()
