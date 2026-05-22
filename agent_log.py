"""Lightweight diagnostic logger for the cognitive agent.

Writes a detailed timestamped record of every meaningful event to
`state/agent.log` (rotated each run), and mirrors important events
to the terminal so the user can see what is happening without
having to tail the log file.

Designed to answer the question: "why is the loop stuck?" by exposing:
  * Every LLM call attempt + its failure reason (full traceback in file).
  * Every MCP tool call + its latency.
  * Every fallback path (perception fallback, decision web_search fallback).
  * Loop-stall patterns detected by the orchestrator.
  * A final per-run summary with counts.

The terminal stays uncluttered — only [diag], [warn], [error] lines appear
on stdout in addition to the existing tagged output from agent.py.
"""
from __future__ import annotations

import logging
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_BASE = Path(__file__).parent / "state"
_BASE.mkdir(exist_ok=True)
_LOG_PATH = _BASE / "agent.log"

# Counters surfaced in the end-of-run summary
_counters: Counter[str] = Counter()

# Most recent error reasons per stage — surfaced in the final summary
_last_errors: dict[str, str] = {}


# ---------------------------------------------------------------------------
# Python logging setup — file handler is verbose, no stderr handler
# ---------------------------------------------------------------------------

def _build_file_logger() -> logging.Logger:
    lg = logging.getLogger("cognitive-agent")
    if lg.handlers:
        return lg
    lg.setLevel(logging.DEBUG)
    fh = logging.FileHandler(_LOG_PATH, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        fmt="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    lg.propagate = False
    return lg


_logger = _build_file_logger()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _kv(extra: dict[str, Any]) -> str:
    if not extra:
        return ""
    return " " + " ".join(f"{k}={v!r}" for k, v in extra.items())


def banner(text: str) -> None:
    """Mark the start of a new run inside the log file."""
    bar = "=" * 78
    _logger.info(bar)
    _logger.info(text)
    _logger.info(bar)


def diag(tag: str, msg: str, **extra: Any) -> None:
    """Diagnostic info — file always, terminal as [diag]."""
    _logger.info(f"[{tag}] {msg}{_kv(extra)}")
    print(f"[diag] {tag}: {msg}{_kv(extra)}")


def info(tag: str, msg: str, **extra: Any) -> None:
    """Info — file only. Use diag() if you also want it on the terminal."""
    _logger.info(f"[{tag}] {msg}{_kv(extra)}")


def warn(tag: str, msg: str, **extra: Any) -> None:
    """Warning — file + terminal. Use this for fallbacks and stalls."""
    line = f"[warn] {tag}: {msg}{_kv(extra)}"
    _logger.warning(f"[{tag}] {msg}{_kv(extra)}")
    print(line, file=sys.stderr)


def error(tag: str, msg: str, exc: BaseException | None = None, **extra: Any) -> None:
    """Error — file (with full traceback) + terminal (one-line reason).

    Updates `_last_errors[tag]` so the end-of-run summary can show the most
    recent reason for each stage.
    """
    reason = f"{type(exc).__name__}: {exc}" if exc is not None else msg
    _last_errors[tag] = reason
    _counters[f"errors.{tag}"] += 1
    if exc is not None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        _logger.error(f"[{tag}] {msg}{_kv(extra)}\n{tb}")
    else:
        _logger.error(f"[{tag}] {msg}{_kv(extra)}")
    print(f"[error] {tag}: {msg} — {reason}{_kv(extra)}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Counters API — used to build the end-of-run summary
# ---------------------------------------------------------------------------

def bump(key: str, n: int = 1) -> None:
    _counters[key] += n


def counters() -> dict[str, int]:
    return dict(_counters)


def last_errors() -> dict[str, str]:
    return dict(_last_errors)


def reset_counters() -> None:
    _counters.clear()
    _last_errors.clear()


# ---------------------------------------------------------------------------
# Timing helper — context-managed phase timer
# ---------------------------------------------------------------------------

class Timer:
    """Context manager that logs duration of a phase to the file logger.

    Example:
        with Timer("perception.run") as t:
            ...
        # logs: "phase=perception.run duration_ms=412"
    """

    def __init__(self, label: str):
        self.label = label
        self.t0 = 0.0
        self.duration_ms = 0

    def __enter__(self) -> "Timer":
        self.t0 = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.duration_ms = int((time.time() - self.t0) * 1000)
        _logger.info(f"[timer] phase={self.label} duration_ms={self.duration_ms}")


# ---------------------------------------------------------------------------
# Log file path (so the orchestrator can mention it on the terminal)
# ---------------------------------------------------------------------------

def log_path() -> Path:
    return _LOG_PATH
