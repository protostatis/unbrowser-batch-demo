"""CLI entry point.

Run the batched concurrent discovery demo and (optionally) the speed benchmark.
The headline mode is `--planner llm`: a *real* LLM decomposes the task by calling
the demo's `discover` tool with parallel tool calls, the agent executes them
concurrently, and the batched results are fed back so the LLM synthesizes.

The demo runs in multiple BATCHED ROUNDS (--rounds, default 2 for --multi): each
round emits one parallel batch of `discover` calls in a single response, the calls
run concurrently, and later rounds DEEPEN the same topic using prior results.
Final synthesis runs once over the aggregated message.

Run with uv (this project is uv-managed): `uv run python -m batch_demo.cli ...`

Examples
--------
# Keyless multi-objective, multi-round demo (proves the architecture immediately):
uv run python -m batch_demo.cli --multi
uv run python -m batch_demo.cli --multi --rounds 3

# REAL LLM calling the demo as tools (OpenRouter key auto-loaded from .env):
uv run python -m batch_demo.cli --planner llm --task "best NC headphones 2026" --n 5
uv run python -m batch_demo.cli --planner llm --real --task "best NC headphones 2026"
uv run python -m batch_demo.cli --planner llm --multi --real --rounds 2

# override model/provider via .env (OPENROUTER_MODEL) or flags:
uv run python -m batch_demo.cli --planner llm --model openai/gpt-4o-mini --task "..."

# Speed benchmark (sequential naive vs batched concurrent):
uv run python -m batch_demo.cli --benchmark --n 5 --plan-lat 0.3 --tool-lat 1.2

# Visualize the batches as a timeline Gantt (on by default); PNG needs matplotlib:
uv run python -m batch_demo.cli --multi --viz
uv run python -m batch_demo.cli --multi --png compare.png
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time

try:
    from dotenv import load_dotenv
    load_dotenv()  # pull OPENROUTER_API_KEY / OPENAI_API_KEY from .env
except Exception:  # python-dotenv is required; this should not fail after `uv sync`
    pass

from .agent import BatchAgent, summarize, aggregate
from .benchmark import run_benchmark
from .planner import (
    MockPlanner,
    MultiObjectivePlanner,
    MultiRoundPlanner,
    MULTI_OBJECTIVE_TASK,
)
from .tools import MockDiscoveryTool, UnbrowserDiscoveryTool
from .llm import LLMClient
from .types import Plan
from .visualize import Span, ascii_gantt, render_comparison, save_png, split_brain_tree, trace_from_objectives


def effective_rounds(args) -> int:
    if args.rounds:
        return max(1, args.rounds)
    return 2 if args.multi else 1


def _build_planner(args):
    if args.multi and (args.rounds or 0) > 1:
        return MultiRoundPlanner(total_rounds=args.rounds, simulated_latency=args.plan_lat)
    if args.multi:
        return MultiObjectivePlanner(simulated_latency=args.plan_lat)
    if args.planner == "llm":
        return None  # planning is driven by the LLMClient's `discover` tool calls
    return MockPlanner(simulated_latency=args.plan_lat)


def _build_tool(args) -> MockDiscoveryTool | UnbrowserDiscoveryTool:
    if args.real:
        return UnbrowserDiscoveryTool()
    return MockDiscoveryTool(latency=args.tool_lat)


async def _run_demo(args) -> None:
    llm = None
    real_llm = False
    if args.planner == "llm":
        llm = LLMClient(model=args.model, api_key=args.api_key, base_url=args.base_url)
        real_llm = True
    planner = _build_planner(args)
    tool = _build_tool(args)
    agent = BatchAgent(planner, tool, max_concurrency=args.max_concurrency, llm=llm)
    task = MULTI_OBJECTIVE_TASK if args.multi else args.task
    requested = args.n
    rounds = effective_rounds(args)
    synth_label = "FINAL SYNTHESIS" if real_llm else "SYNTH (simulated)"

    # ---- 0. preamble: explain the multi-round batched demo BEFORE any work ----
    print("=" * 72)
    print("BATCHED DISCOVERY DEMO — MULTI-ROUND")
    print(f"  1 task -> {rounds} batched rounds, each a SINGLE parallel discover() response")
    print("         -> EXEC  : each round's calls run concurrently (latency overlaps)")
    print("         -> each round DEEPENS the SAME topic using prior results")
    print("         -> FINAL : one synthesis over ONE aggregated message")
    print("  CLAIM  : tool-call count scales; LLM turns = rounds + 1 (not N).")
    print("-" * 72)
    print(f"TASK : {task}")
    print(f"MODE : {'real LLM' if real_llm else 'simulated planner'} | "
          f"{'real browser' if args.real else 'mock browser'} | "
          f"concurrency cap={args.max_concurrency}")
    print("=" * 72)

    t0 = time.time()
    all_results = []
    all_objectives = []
    prior_batched = None
    round_records = []  # (round_idx, rel_start, plan_dur, objectives, exec_dur)
    total_plan_s = 0.0
    total_tool_calls = 0

    for r in range(1, rounds + 1):
        rplan_label = f"TURN {r}/{rounds}" if real_llm else f"ROUND {r}/{rounds} (sim)"
        dive_note = " (decompose task)" if r == 1 else " (deeper dive on same topic)"
        print(f"\n[{rplan_label}] Planning batch {r}/{rounds}{dive_note} — up to {requested} calls...")
        rplan_start = time.time()
        plan = await agent.plan_round(task, prior_batched, requested, r, rounds)
        plan_dur = time.time() - rplan_start
        actual = plan.n
        total_plan_s += plan_dur
        print(split_brain_tree(task, plan.objectives, requested))
        print(f"{rplan_label} COMPLETE  {plan_dur:.2f}s — {actual} discover() call(s) in ONE "
              f"response (batch {r}).")
        waves = math.ceil(actual / args.max_concurrency) if actual else 1
        print(f"EXECUTOR: dispatching {actual} call(s) concurrently — cap={args.max_concurrency}, "
              f"waves={waves}")

        exec_t0 = time.time()
        results, batched = await agent.execute(plan)
        exec_dur = time.time() - exec_t0
        serial_equiv = sum(o.duration() or 0 for o in plan.objectives)
        overlap = round(serial_equiv / exec_dur, 2) if exec_dur > 0 else float("inf")
        ok = sum(1 for x in results if x.ok)
        print(f"\nEXEC COMPLETE  {ok}/{actual} succeeded")
        for i, o in enumerate(plan.objectives, 1):
            print(f"  [{i}] {o.kind.value.upper():>8}  {o.duration()}s  {o.status.value}")
        print(f"\nTOOL WALL TIME     : {exec_dur:.3f}s  (overlapped)")
        print(f"SERIAL-EQUIVALENT : {serial_equiv:.3f}s")
        print(f"OVERLAP FACTOR     : {overlap}x")
        print(f"RESULT BATCH      : {actual} tool results -> 1 aggregate message (accumulated)")

        all_results += results
        all_objectives += plan.objectives
        total_tool_calls += actual
        prior_batched = aggregate(all_results)
        round_records.append((r, rplan_start - t0, plan_dur, plan.objectives, exec_dur))

    # ---- FINAL synthesis over everything ----
    full_batched = aggregate(all_results)
    print(f"\n[{synth_label}] Synthesizing over the 1 aggregate message ({total_tool_calls} results)...")
    synth_t0 = time.time()
    if real_llm:
        summary = await agent.synthesize(task, full_batched)
    else:
        summary = summarize(Plan(task=task, objectives=all_objectives), full_batched)
    synth_s = time.time() - synth_t0
    print(f"{synth_label} COMPLETE  {synth_s:.2f}s\n")
    print("SYNTHESIS")
    print(summary)

    # ---- accounting ----
    wall_s = time.time() - t0
    print("\n" + "=" * 72)
    print("RUN ACCOUNTING")
    turn_word = f"{rounds} planning + 1 synthesis" if real_llm else f"simulated {rounds}-round shape"
    print(f"  LLM inference turns : {turn_word}")
    print(f"  batches of tool calls: {rounds} (each a SINGLE parallel response)")
    print(f"  tool calls emitted  : {total_tool_calls} total, all in batched responses")
    print(f"  result messages     : 1 aggregate (over all rounds)")
    print(f"  plan {total_plan_s:.2f}s | exec(sum) {sum(r[4] for r in round_records):.2f}s | "
          f"synth {synth_s:.2f}s")
    print(f"  TOTAL WALL TIME     : {wall_s:.2f}s")

    if args.viz:
        print()
        spans = []
        for (r, rel_start, plan_dur, objs, exec_dur) in round_records:
            spans.append(Span(f"planning (round {r}/{rounds})", rel_start, rel_start + plan_dur, kind="plan"))
            exec_start = rel_start + plan_dur
            for o in objs:
                spans.append(Span(o.label, exec_start, exec_start + exec_dur, kind="tool"))
        synth_start = wall_s - synth_s
        spans.append(Span("final synthesis", synth_start, wall_s, kind="plan"))
        print(ascii_gantt(spans, f"PIPELINE TIMELINE — {rounds} batched rounds + synthesis", total=wall_s))

    if args.png:
        try:
            save_png([], spans, args.png)  # multi-round PNG: plan + tools + synthesis
            print(f"[saved png] {args.png}")
        except Exception as e:  # pragma: no cover
            print(f"[png skipped] {e}")


async def _run_bench(args) -> None:
    tool = _build_tool(args)
    res = await run_benchmark(
        task=args.task,
        n=args.n,
        tool=tool if args.real else None,
        plan_lat=args.plan_lat,
        tool_lat=args.tool_lat,
        max_concurrency=args.max_concurrency,
    )
    print("=" * 72)
    print(f"BENCHMARK  task={res['task']!r}  n={res['n']}")
    print(f"  sequential : wall={res['sequential']['wall_s']}s  "
          f"llm_turns={res['sequential']['llm_turns']}")
    print(f"  batched    : wall={res['batched']['wall_s']}s  "
          f"llm_turns={res['batched']['llm_turns']}  max_concurrency={args.max_concurrency}")
    print(f"  SPEEDUP    : {res['speedup_x']}x")
    print("=" * 72)

    if args.viz:
        print(render_comparison(res["seq_spans"], res["batch_spans"], speedup_x=res["speedup_x"]))
        print("=" * 72)

    if args.png:
        try:
            path = save_png(res["seq_spans"], res["batch_spans"], args.png, speedup_x=res["speedup_x"])
            print(f"[saved png] {path}")
        except Exception as e:  # pragma: no cover
            print(f"[png skipped] {e}")


def main() -> None:
    p = argparse.ArgumentParser(description="Batched concurrent discovery demo (pyunbrowser smart client).")
    p.add_argument("--task", default="best noise-cancelling headphones 2026")
    p.add_argument("--n", type=int, default=5, help="number of parallel discovery objectives per round")
    p.add_argument("--max-concurrency", type=int, default=5)
    p.add_argument("--planner", choices=["mock", "llm"], default="mock",
                   help="mock/multi = keyless stand-ins; llm = real LLM calls the "
                        "demo's `discover` tool (needs OPENAI_API_KEY / --api-key)")
    p.add_argument("--model", default=None,
                   help="Model slug (e.g. openai/gpt-4o-mini). Overrides OPENROUTER_MODEL in .env.")
    p.add_argument("--api-key", default=None, help="API key (else OPENAI_API_KEY env)")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (e.g. DeepSeek)")
    p.add_argument("--plan-lat", type=float, default=0.3, help="simulated per-planning-turn latency (s)")
    p.add_argument("--tool-lat", type=float, default=1.2, help="simulated per-tool-call latency (s, mock only)")
    p.add_argument("--real", action="store_true", help="use real unbrowser.SmartClient")
    p.add_argument("--check-key", action="store_true",
                   help="validate the OpenRouter/OpenAI key with a tiny call and exit")
    p.add_argument("--benchmark", action="store_true", help="run sequential-vs-batched benchmark")
    p.add_argument("--multi", action="store_true",
                   help="multi-objective demo: one task decomposed into distinct, "
                        "mixed-kind (search+navigate) parallel objectives")
    p.add_argument("--rounds", type=int, default=None,
                   help="number of batched rounds (default 2 for --multi, else 1); "
                        "later rounds deepen the same topic using prior results")
    p.add_argument("--viz", action="store_true", default=True, help="show the timeline Gantt (default on)")
    p.add_argument("--no-viz", dest="viz", action="store_false", help="hide the timeline Gantt")
    p.add_argument("--png", metavar="PATH", default=None, help="save a PNG Gantt (needs matplotlib)")
    args = p.parse_args()

    if args.check_key:
        status, msg = LLMClient.check_key(model=args.model or "openai/gpt-4o-mini",
                                         api_key=args.api_key, base_url=args.base_url)
        print(f"KEY CHECK: {status}" + (f" — {msg}" if msg else ""))
        return

    asyncio.run(_run_bench(args) if args.benchmark else _run_demo(args))

    # pyunbrowser's cookie service leaves a non-daemon background thread running,
    # so any process that touches SmartClient will not exit on its own. Once we've
    # printed results, force a clean exit in --real mode. (Mock mode never imports
    # the SmartClient, so it exits normally.) Flush first: os._exit skips Python's
    # buffered stdout, so piped output would otherwise be lost.
    if args.real:
        import os as _os
        import sys as _sys
        _sys.stdout.flush()
        _sys.stderr.flush()
        _os._exit(0)


if __name__ == "__main__":
    main()
