"""BatchAgent: orchestrates the whole idea in one place.

Pipeline:
  1. planner.plan(task)            -> ONE inference, N objectives (the batch)
  2. executor.run_all(objectives)  -> all N tool calls run CONCURRENTLY
  3. aggregate(results)            -> ONE batched message back to the LLM
  4. synthesize(batched)           -> ONE final inference (or cheap local summary)

The number of LLM inferences is fixed at ~2 regardless of N. Tool-call latency
collapses from sum(latency) to max(latency). That is the efficiency win.
"""

from __future__ import annotations

import time

from .executor import ConcurrentExecutor
from .planner import Planner
from .tools import DiscoveryTool
from .types import Plan, Result

# Optional real-LLM driver; imported lazily in __init__ so keyless paths
# (mock / multi / benchmark) never require the `openai` package to be present.
try:
    from .llm import LLMClient  # type: ignore
except Exception:  # pragma: no cover
    LLMClient = None  # type: ignore


def aggregate(results: list[Result]) -> dict:
    """Pack all results into a single batched payload for the LLM."""
    return {
        "kind": "batched_tool_results",
        "count": len(results),
        "ok": sum(1 for r in results if r.ok),
        "results": [r.to_tool_message() for r in results],
    }


def summarize(plan: Plan, batched: dict) -> str:
    """Cheap, keyless synthesis. In production this is the final LLM turn."""
    lines = [f"Task: {plan.task}", f"Objectives run: {batched['count']} "
             f"({batched['ok']} ok, {batched['count'] - batched['ok']} failed)", ""]
    for i, r in enumerate(batched["results"], 1):
        if not r["ok"]:
            lines.append(f"{i}. FAILED: {r['error']}")
            continue
        data = r.get("data") or {}
        hits = data.get("hits") or []
        lead = hits[0] if hits else {}
        lines.append(f"{i}. {data.get('target', r['objective_id'])} -> "
                     f"{len(hits)} hits; top: {lead.get('title', 'n/a')}")
    return "\n".join(lines)


class BatchAgent:
    def __init__(
        self,
        planner: Planner | None,
        tool: DiscoveryTool,
        max_concurrency: int = 5,
        synthesize: bool = True,
        llm: "LLMClient | None" = None,
    ):
        self.planner = planner
        self.executor = ConcurrentExecutor(tool, max_concurrency=max_concurrency)
        self.do_synthesize = synthesize
        self.llm = llm

    # --- phases (exposed so the CLI can render live between them) ---

    async def plan(self, task: str, n: int = 5) -> Plan:
        """TURN 1: the whole batch of tool calls in ONE inference."""
        if self.llm is not None:
            return self.llm.plan_objectives(task, n=n)
        if self.planner is not None:
            return self.planner.plan(task, n=n)
        raise RuntimeError("BatchAgent needs either `llm` or `planner`.")

    async def plan_round(
        self, task: str, prior_batched: dict | None, n: int, round_idx: int, total_rounds: int
    ) -> Plan:
        """One BATCH of parallel discover() calls for round `round_idx`.

        Round 1 decomposes the task; later rounds deepen the same topic using the
        prior batched results as context. Each call is still a single parallel batch.
        """
        if self.llm is not None:
            return self.llm.plan_batch(
                task, prior_batched, n=n, round=round_idx, total_rounds=total_rounds
            )
        if self.planner is not None and hasattr(self.planner, "plan_round"):
            return self.planner.plan_round(round_idx, task, n)
        if self.planner is not None:
            return self.planner.plan(task, n=n)
        raise RuntimeError("BatchAgent needs either `llm` or `planner`.")

    async def execute(self, plan: Plan) -> tuple[list, dict]:
        """EXEC: run all objectives concurrently; return (results, batched)."""
        results = await self.executor.run_all(plan.objectives)
        return results, aggregate(results)

    async def synthesize(self, task: str, batched: dict) -> str | None:
        """TURN 2: one synthesis over the single batched message."""
        if self.llm is not None and self.synthesize:
            return self.llm.synthesize(task, batched)
        return None  # CLI falls back to the cheap local summary

    async def run(self, task: str, n: int = 5) -> dict:
        t0 = time.time()
        plan = await self.plan(task, n=n)
        plan_infer_s = time.time() - t0
        exec_t0 = time.time()
        results, batched = await self.execute(plan)
        exec_s = time.time() - exec_t0
        if self.llm is not None and self.do_synthesize:
            final = await self.synthesize(task, batched)
        elif self.do_synthesize:
            final = summarize(plan, batched)
        else:
            final = None
        return {
            "task": task,
            "planner": plan.planner,
            "n_objectives": plan.n,
            "plan_infer_s": round(plan_infer_s, 3),
            "exec_s": round(exec_s, 3),
            "wall_s": round(time.time() - t0, 3),
            "t0": t0,
            "batched": batched,
            "summary": final,
            "objectives": plan.objectives,
        }
