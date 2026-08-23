"""Real LLM driver: the model calls the demo's discovery as a tool.

This is the part the user asked for — "real LLM to call the demo as tools".

Pipeline (two inference turns, fixed regardless of N):

  1. PLAN  — the model gets a `discover` function tool and is told to emit up to
     N independent calls in ONE response (`parallel_tool_calls=True`). We parse
     `message.tool_calls` (an array) into Objectives. One inference -> the batch.
  2. EXEC  — the agent runs those objectives concurrently (see executor.py),
     overlapping tool latency instead of serializing behind inference.
  3. SYNTH — the batched results are fed back in a single message and the model
     writes the final answer. One more inference -> done.

The `discover` tool IS the demo: each call becomes one Objective that the
smart-client executor fulfils (search or navigate via unbrowser).
"""

from __future__ import annotations

import json
import os
from typing import Any

from .types import Objective, ObjectiveKind, Plan

# The single tool the LLM is allowed to call. Each call = one discovery
# objective = one parallel unit of work executed by the smart-client pool.
DISCOVER_TOOL = {
    "type": "function",
    "function": {
        "name": "discover",
        "description": (
            "One independent web-discovery objective. Emit up to N of these IN THE "
            "SAME RESPONSE (parallel tool calls) to cover the task from different "
            "angles. Use kind='search' for a query, kind='navigate' for a specific URL."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["search", "navigate"]},
                "query": {"type": "string", "description": "Search query (for kind=search)."},
                "url": {"type": "string", "description": "URL to fetch + auto-discover (for kind=navigate)."},
                "goal": {"type": "string", "description": "What this objective should surface / why it matters."},
            },
            "required": ["kind", "goal"],
        },
    },
}


class LLMClient:
    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None, base_url: str | None = None):
        from openai import OpenAI  # imported here so keyless paths don't require it

        # Auto-pick a key: explicit > OPENAI_API_KEY > OPENROUTER_API_KEY (from .env).
        api_key = (api_key or os.environ.get("OPENAI_API_KEY")
                   or os.environ.get("OPENROUTER_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError(
                "LLMClient needs an API key: set OPENAI_API_KEY or OPENROUTER_API_KEY "
                "(e.g. in a .env file), or pass --api-key"
            )
        # OpenRouter is OpenAI-compatible: if the resolved key is the OpenRouter
        # one (and no explicit base URL was given), point at OpenRouter's endpoint.
        # OPENROUTER_MODEL only applies when the caller did NOT pass --model.
        is_openrouter = api_key == os.environ.get("OPENROUTER_API_KEY")
        if base_url is None and is_openrouter:
            base_url = os.environ.get("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"
        if is_openrouter and model is None:
            model = os.environ.get("OPENROUTER_MODEL") or "openai/gpt-4o-mini"
        if model is None:
            model = "gpt-4o-mini"
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    # ---- planning: one BATCH of parallel discover() calls per round --------

    @staticmethod
    def _objectives_from_message(msg, n, task) -> list[Objective]:
        objectives: list[Objective] = []
        for tc in (msg.tool_calls or [])[:n]:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            objectives.append(
                Objective(
                    kind=ObjectiveKind(args.get("kind", "search")),
                    query=args.get("query", ""),
                    url=args.get("url", ""),
                    goal=args.get("goal", ""),
                )
            )
        if not objectives:  # model declined to call tools -> degrade to one search
            objectives = [Objective(kind=ObjectiveKind.SEARCH, query=task, goal="overview")]
        return objectives

    def _plan(self, system_prompt: str, user_content: str, n: int, task: str) -> Plan:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=[DISCOVER_TOOL],
            tool_choice="auto",
            parallel_tool_calls=True,
        )
        msg = resp.choices[0].message
        return Plan(
            task=task,
            objectives=self._objectives_from_message(msg, n, task),
            planner=f"openai:{self.model}",
        )

    def plan_objectives(self, task: str, n: int = 5) -> Plan:
        """Round 1: decompose the task into one parallel batch of discover() calls."""
        system = (
            f"You are a research planner. Decompose the user's task into up to {n} "
            "independent discovery objectives and emit each as a `discover` tool call "
            "IN THE SAME RESPONSE (parallel tool calls). Vary the angle AND the kind: "
            "use 'search' for open questions/comparisons and 'navigate' for specific "
            "high-value URLs you already know. Keep each goal specific."
        )
        return self._plan(system, task, n, task)

    def plan_batch(
        self,
        task: str,
        prior_batched: dict | None = None,
        n: int = 5,
        round: int = 1,
        total_rounds: int = 1,
    ) -> Plan:
        """Round R>1: emit the NEXT parallel batch, given prior discoveries.

        The model is free to pivot to DIFFERENT topics here (verify a claim, fill a
        gap, or explore a new subject) — each call is still one parallel batch.
        """
        if round <= 1:
            return self.plan_objectives(task, n=n)
        prior = self._compact(prior_batched) if prior_batched else []
        system = (
            f"You are on round {round} of {total_rounds} of a multi-round research agent. "
            f"Stay on the SAME topic as the original task and go DEEPER. Prior discoveries "
            f"(from earlier parallel batches) are summarized below. Emit the NEXT BATCH of up "
            f"to {n} independent `discover` tool calls IN THE SAME RESPONSE (parallel tool "
            f"calls) that VERIFY specific claims, fetch primary sources, extract precise "
            f"specs/numbers, or surface contradictions — not new unrelated subjects. "
            f"Keep each goal specific."
        )
        user = json.dumps({"original_task": task, "prior_discoveries": prior}, indent=2)
        return self._plan(system, user, n, task)

    # ---- turn 2: synthesize from batched results --------------------------

    @staticmethod
    def _compact(batched: dict) -> list[dict]:
        """Shrink the batched payload so we don't blow the context on raw HTML."""
        out = []
        for r in batched.get("results", []):
            data = r.get("data") or {}
            hits = data.get("hits") or []
            compact_hits = [
                {"title": h.get("title"), "url": h.get("url"), "snippet": h.get("snippet")}
                for h in hits[:3]
            ]
            out.append({
                "objective_id": r.get("objective_id"),
                "ok": r.get("ok"),
                "target": data.get("target"),
                "hits": compact_hits,
            })
        return out

    def synthesize(self, task: str, batched: dict) -> str:
        payload = self._compact(batched)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a senior research analyst. Given the original task and the "
                    "batched discovery results (already retrieved in parallel), write a "
                    "concise synthesis. Cite sources by URL where useful. Do not invent "
                    "facts beyond the results."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({"task": task, "results": payload}, indent=2),
            },
        ]
        resp = self._client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.2
        )
        return resp.choices[0].message.content or ""

    @staticmethod
    def check_key(model: str = "openai/gpt-4o-mini", api_key: str | None = None,
                  base_url: str | None = None) -> tuple[str, str | None]:
        """Validate the configured key with a tiny chat call. Returns ('OK', None)
        or ('FAIL', message). Lets the user confirm .env without a full run."""
        from openai import OpenAI

        api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            return ("FAIL", "no key found (set OPENROUTER_API_KEY in .env)")
        is_openrouter = api_key == os.environ.get("OPENROUTER_API_KEY")
        base = base_url or (
            os.environ.get("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"
        ) if is_openrouter else None
        try:
            client = OpenAI(api_key=api_key.strip(), base_url=base)
            client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": "reply with OK"}],
                max_tokens=3, timeout=20,
            )
            return ("OK", None)
        except Exception as e:  # noqa: BLE001
            return ("FAIL", f"{type(e).__name__}: {str(e)[:200]}")
