"""Pydantic v2 contracts for every boundary between cognitive layers.

No free-form dicts cross module boundaries — all inter-layer communication
uses these typed models.
"""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

class MemoryFact(BaseModel):
    """A persistent fact extracted from user input or agent observations."""
    text: str
    keywords: list[str] = Field(default_factory=list)
    timestamp: str = ""


class Goal(BaseModel):
    """A single atomic objective derived from the user query."""
    id: str                                          # e.g. "g1", "g2"
    description: str
    status: Literal["open", "done"] = "open"
    artifact_id: Optional[str] = None               # art:XXXX if relevant artifact exists


class IterationRecord(BaseModel):
    """Full record of what happened in one agent iteration."""
    iteration: int
    goal_id: Optional[str] = None
    action: Literal["TOOL_CALL", "ANSWER"]
    tool_name: Optional[str] = None
    tool_args: Optional[dict[str, Any]] = None
    result_summary: Optional[str] = None            # small result text or preview
    artifact_id: Optional[str] = None               # set when result was stored as artifact
    artifact_bytes: Optional[int] = None
    answer: Optional[str] = None                    # set when action == "ANSWER"


# ---------------------------------------------------------------------------
# Memory layer
# ---------------------------------------------------------------------------

class MemoryRememberInput(BaseModel):
    text: str                                        # raw query or observation


class MemoryRememberOutput(BaseModel):
    fact: Optional[MemoryFact] = None               # None if nothing worth storing
    classified: bool = False


class MemoryReadInput(BaseModel):
    query: str


class MemoryReadOutput(BaseModel):
    hits: list[MemoryFact] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Perception layer
# ---------------------------------------------------------------------------

class PerceptionInput(BaseModel):
    query: str
    memory_hits: list[MemoryFact] = Field(default_factory=list)
    iteration: int = 1
    history: list[IterationRecord] = Field(default_factory=list)
    goals: Optional[list[Goal]] = None              # carry goals across iterations


class PerceptionOutput(BaseModel):
    goals: list[Goal]
    reasoning: str = ""


# ---------------------------------------------------------------------------
# Decision layer
# ---------------------------------------------------------------------------

class DecisionInput(BaseModel):
    query: str
    goals: list[Goal]
    current_goal: Goal
    history: list[IterationRecord] = Field(default_factory=list)
    artifact_content: Optional[str] = None         # loaded content when artifact_id set
    memory_facts: list[MemoryFact] = Field(default_factory=list)
    synthesize_final: bool = False                 # all goals done — produce user-facing ANSWER


class DecisionOutput(BaseModel):
    action: Literal["TOOL_CALL", "ANSWER"]
    tool_name: Optional[str] = None
    tool_args: Optional[dict[str, Any]] = None
    answer: Optional[str] = None


# ---------------------------------------------------------------------------
# Action layer
# ---------------------------------------------------------------------------

class ActionInput(BaseModel):
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)


class ActionOutput(BaseModel):
    raw: str                                        # full tool result text
    size_bytes: int = 0
