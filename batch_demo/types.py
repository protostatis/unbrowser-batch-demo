"""Shared data model for the batched-discovery agent.

The core idea: a *single* planning inference emits a batch of independent
discovery objectives (tool calls). The client then fans them out concurrently
and aggregates every result into one message. This keeps the number of LLM
inference turns fixed (≈2: plan + synthesize) regardless of how many
objectives run, so tool-call latency never multiplies inference time
("no resistance in tool call").
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Status(str, Enum):
    PENDING = "pending"
    # queued, not yet scheduled
    RUNNING = "running"    # executing in the concurrent pool
    DONE = "done"          # finished successfully
    FAILED = "failed"      # finished with an error


class ObjectiveKind(str, Enum):
    SEARCH = "search"        # free-text discovery query (Brave/search)
    NAVIGATE = "navigate"    # fetch + auto-discover a specific URL


@dataclass
class Objective:
    """One unit of parallel work = one tool call emitted by the planner."""

    id: str = field(default_factory=lambda: f"obj_{uuid.uuid4().hex[:8]}")
    kind: ObjectiveKind = ObjectiveKind.SEARCH
    query: str = ""           # for SEARCH
    url: str = ""             # for NAVIGATE
    goal: str = ""            # what to extract / why it matters
    status: Status = Status.PENDING
    result: Any | None = None
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None

    @property
    def label(self) -> str:
        target = self.url or self.query
        return f"{self.kind.value}:{target}"

    def duration(self) -> float | None:
        if self.started_at and self.finished_at:
            return round(self.finished_at - self.started_at, 3)
        return None


@dataclass
class Plan:
    """The batch of tool calls emitted by one planning inference."""

    task: str
    objectives: list[Objective]
    planner: str = "mock"
    planned_at: float = field(default_factory=time.time)

    @property
    def n(self) -> int:
        return len(self.objectives)


@dataclass
class Result:
    """Outcome of executing a single Objective."""

    objective_id: str
    ok: bool
    data: Any | None = None
    error: str | None = None
    latency: float = 0.0

    def to_tool_message(self) -> dict:
        """Shape the result for the batched message back to the LLM."""
        return {
            "objective_id": self.objective_id,
            "ok": self.ok,
            "latency": round(self.latency, 3),
            "error": self.error,
            "data": self.data,
        }
