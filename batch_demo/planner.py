"""Planners: the component that emits the batch of tool calls.

* MockPlanner  — keyless, deterministic decomposition. Stands in for the LLM so
  the concurrency architecture can be proven end-to-end without an API key.
* MultiObjectivePlanner — a fixed, genuinely multi-objective decomposition used
  by the `--multi` demo.
* LLMClient (in `llm.py`) — the real driver: it calls the `discover` tool with
  *parallel tool calls* so the model emits up to N objectives in ONE response;
  it also synthesizes the final answer from the batched results.

Either way, planning returns exactly one Plan containing N objectives — i.e. one
inference turn produces the whole batch, which is the crux of the idea.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from .types import Objective, ObjectiveKind, Plan

# Facets used by MockPlanner to expand a task into parallel angles. Swapping the
# task for 5 different discovery objectives is exactly what a real planner would
# do: split one question into independent sub-questions.
_DEFAULT_FACETS = [
    "overview / general background",
    "pros and cons",
    "recent news and developments",
    "comparisons and alternatives",
    "practical how-to / getting started",
]


class Planner(ABC):
    @abstractmethod
    def plan(self, task: str, n: int = 5) -> Plan:
        ...

    # Simulated per-call planning latency. Lets the benchmark model the cost of
    # re-prompting the LLM once per objective (naive loop) vs once total (batch).
    simulated_latency: float = 0.0


class MockPlanner(Planner):
    """Deterministic stand-in for an LLM planner.

    Produces N parallel SEARCH objectives derived from the task + facets. With
    ``simulated_latency`` > 0 it also sleeps, so the benchmark can show that the
    batched path pays the planning cost ONCE while the naive path pays it N times.
    """

    def __init__(self, simulated_latency: float = 0.3):
        self.simulated_latency = simulated_latency

    def plan(self, task: str, n: int = 5) -> Plan:
        if self.simulated_latency:
            time.sleep(self.simulated_latency)
        facets = (_DEFAULT_FACETS * ((n // len(_DEFAULT_FACETS)) + 1))[:n]
        objectives = [
            Objective(
                kind=ObjectiveKind.SEARCH,
                query=f"{task} — {facet}",
                goal=facet,
            )
            for facet in facets
        ]
        return Plan(task=task, objectives=objectives, planner="mock")


# A coherent, genuinely multi-objective decomposition of one higher-level task.
# This is what an LLM *should* emit: distinct targets, mixed kinds (search +
# navigate), different goals — not five facets of the same query. It stands in
# for the LLM's decomposition so the multi-objective behaviour is demonstrable
# without an API key.
MULTI_OBJECTIVE_TASK = "Should I buy the Sony WH-1000XM5 noise-cancelling headphones?"

_MULTI_OBJECTIVE_SPEC = [
    {"kind": "search", "query": "Sony WH-1000XM5 review 2026",
     "goal": "expert verdict + measured performance"},
    {"kind": "navigate",
     "url": "https://www.rtings.com/headphones/reviews/sony/wh-1000xm5-wireless",
     "goal": "extract measured specs and verdict"},
    {"kind": "search", "query": "Sony WH-1000XM5 vs Bose QuietComfort Ultra comparison",
     "goal": "head-to-head differences"},
    {"kind": "navigate", "url": "https://en.wikipedia.org/wiki/Noise-cancelling_headphone",
     "goal": "how ANC works + brief history"},
    {"kind": "search", "query": "Sony WH-1000XM5 common problems reddit",
     "goal": "real-world complaints / reliability"},
]


class MultiObjectivePlanner(Planner):
    """Emits a fixed, diverse batch of objectives for one motivating task.

    Used by the `--multi` demo. Each objective has a different target and kind,
    so the concurrent execution visibly spans multiple independent discoveries.
    """

    def __init__(self, simulated_latency: float = 0.3):
        self.simulated_latency = simulated_latency

    def plan(self, task: str | None = None, n: int = 5) -> Plan:
        if self.simulated_latency:
            time.sleep(self.simulated_latency)
        specs = (_MULTI_OBJECTIVE_SPEC * ((n // len(_MULTI_OBJECTIVE_SPEC)) + 1))[:n]
        objectives = [
            Objective(
                kind=ObjectiveKind(s["kind"]),
                query=s.get("query", ""),
                url=s.get("url", ""),
                goal=s["goal"],
            )
            for s in specs
        ]
        return Plan(task=task or MULTI_OBJECTIVE_TASK, objectives=objectives,
                    planner="multi-objective")


# Curated multi-ROUND scenario. Round 1 broadens the product; round 2 goes DEEPER on
# the SAME topic — verify a specific claim, fetch the official specs, and surface a
# contradiction — so the multi-batch loop is a deepening dive, not a topic pivot.
_MULTI_ROUND_SPECS: list[list[dict]] = [
    [  # round 1 — broad decomposition of the product (5 distinct angles)
        {"kind": "search", "query": "Sony WH-1000XM5 review 2026",
         "goal": "expert verdict + measured performance"},
        {"kind": "navigate",
         "url": "https://www.rtings.com/headphones/reviews/sony/wh-1000xm5-wireless",
         "goal": "extract measured specs and verdict"},
        {"kind": "search", "query": "Sony WH-1000XM5 vs Bose QuietComfort Ultra comparison",
         "goal": "head-to-head differences"},
        {"kind": "search", "query": "Sony WH-1000XM5 price and best place to buy 2026",
         "goal": "current price + value proposition"},
        {"kind": "search", "query": "Sony WH-1000XM5 comfort and long-term ownership reviews",
         "goal": "comfort / durability over time"},
    ],
    [  # round 2 — DEEPER DIVE on the SAME topic: verify claim, official specs, contradictions
        {"kind": "navigate",
         "url": "https://electronics.sony.com/headphones/headband/p/wh1000xm5",
         "goal": "official Sony specs: ANC, battery, weight, codec support (verify marketing claims)"},
        {"kind": "search", "query": "Sony WH-1000XM5 battery life real world test vs advertised 30 hours",
         "goal": "VERIFY the 30-hour battery claim against independent measurements"},
        {"kind": "search", "query": "Sony WH-1000XM5 criticism contradictions review vs rtings",
         "goal": "surface contradictions / disagreements between reviewers on the same product"},
        {"kind": "navigate",
         "url": "https://www.rtings.com/headphones/reviews/sony/wh-1000xm5-wireless/measurements",
         "goal": "pull precise measured numbers (frequency response, isolation dB) to substantiate claims"},
        {"kind": "search", "query": "Sony WH-1000XM5 firmware update issues or bugs",
         "goal": "deeper reliability / software concerns from owners"},
    ],
]


class MultiRoundPlanner(Planner):
    """Keyless stand-in for a multi-round batched LLM agent.

    Returns one curated BATCH of objectives per round. Rounds explore different
    topics so the loop is clearly multi-batch and multi-subject.
    """

    def __init__(self, total_rounds: int = 2, simulated_latency: float = 0.3):
        self.total_rounds = total_rounds
        self.simulated_latency = simulated_latency

    def plan_round(self, round_idx: int, task: str | None = None, n: int = 5) -> Plan:
        if self.simulated_latency:
            time.sleep(self.simulated_latency)
        specs = _MULTI_ROUND_SPECS[(round_idx - 1) % len(_MULTI_ROUND_SPECS)]
        specs = (specs * ((n // len(specs)) + 1))[:n]
        objectives = [
            Objective(
                kind=ObjectiveKind(s["kind"]),
                query=s.get("query", ""),
                url=s.get("url", ""),
                goal=s["goal"],
            )
            for s in specs
        ]
        return Plan(
            task=task or MULTI_OBJECTIVE_TASK,
            objectives=objectives,
            planner=f"multi-round:{round_idx}/{self.total_rounds}",
        )

    # single-batch interface (used when rounds == 1)
    def plan(self, task: str | None = None, n: int = 5) -> Plan:
        return self.plan_round(1, task=task, n=n)
