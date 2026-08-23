"""Benchmark: naive sequential loop vs batched concurrent execution.

The naive agent loop re-engages the LLM for every single tool call: N planning
inferences + N serial tool calls  -> wall ~= N*(plan_lat + tool_lat).
The batched agent plans ONCE and fans the calls out            -> wall ~= plan_lat + max(tool_lat).

This makes the speedup concrete and measurable.
"""

from __future__ import annotations

import asyncio
import time

from .planner import MockPlanner
from .tools import DiscoveryTool, MockDiscoveryTool
from .types import Objective
from .visualize import Span, trace_from_objectives


def _build_objectives(planner: MockPlanner, task: str, n: int) -> list[Objective]:
    # latency-free decomposition (we model the planning cost explicitly below)
    cheap = MockPlanner(simulated_latency=0.0)
    return cheap.plan(task, n=n).objectives


async def sequential_mode(
    tool: DiscoveryTool, objectives: list[Objective], plan_lat: float
) -> dict:
    t0 = time.time()
    results = []
    spans: list[Span] = []
    for obj in objectives:
        p0 = time.time() - t0
        if plan_lat:
            time.sleep(plan_lat)  # one planning inference PER objective (naive)
        p1 = time.time() - t0
        spans.append(Span(f"plan · {obj.label}", start=round(p0, 3), end=round(p1, 3), kind="plan"))
        t0_run = time.time() - t0
        results.append(await asyncio.to_thread(tool.run, obj))
        t1_run = time.time() - t0
        spans.append(Span(obj.label, start=round(t0_run, 3), end=round(t1_run, 3), kind="tool"))
    wall = time.time() - t0
    return {
        "mode": "sequential",
        "llm_turns": len(objectives),
        "wall_s": round(wall, 3),
        "plan_lat": plan_lat,
        "tool_lat_approx": round(wall - plan_lat * len(objectives), 3),
        "n": len(objectives),
        "ok": sum(1 for r in results if not isinstance(r, dict) or "error" not in r or not r.get("error")),
        "spans": spans,
    }


async def batched_mode(
    tool: DiscoveryTool, objectives: list[Objective], plan_lat: float, max_concurrency: int = 5
) -> dict:
    from .executor import ConcurrentExecutor

    t0 = time.time()
    spans: list[Span] = []
    if plan_lat:
        time.sleep(plan_lat)  # ONE planning inference total
    spans.append(Span("planning inference (1 turn)", start=0.0, end=round(plan_lat, 3), kind="plan"))
    ex = ConcurrentExecutor(tool, max_concurrency=max_concurrency)
    results = await ex.run_all(objectives)
    wall = time.time() - t0
    spans += trace_from_objectives(objectives, base_t=t0)
    return {
        "mode": "batched",
        "llm_turns": 1,
        "wall_s": round(wall, 3),
        "plan_lat": plan_lat,
        "tool_lat_approx": round(wall - plan_lat, 3),
        "n": len(objectives),
        "max_concurrency": max_concurrency,
        "ok": sum(1 for r in results if r.ok),
        "spans": spans,
    }


async def run_benchmark(
    task: str,
    n: int = 5,
    tool: DiscoveryTool | None = None,
    plan_lat: float = 0.3,
    tool_lat: float = 1.2,
    max_concurrency: int = 5,
) -> dict:
    tool = tool or MockDiscoveryTool(latency=tool_lat)
    objs = _build_objectives(MockPlanner(), task, n)

    seq = await sequential_mode(tool, objs, plan_lat)
    batch = await batched_mode(tool, objs, plan_lat, max_concurrency)

    speedup = round(seq["wall_s"] / batch["wall_s"], 2) if batch["wall_s"] else float("inf")
    return {
        "task": task,
        "n": n,
        "speedup_x": speedup,
        "sequential": seq,
        "batched": batch,
        "seq_spans": seq["spans"],
        "batch_spans": batch["spans"],
    }
