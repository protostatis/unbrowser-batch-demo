"""Visualization for batched concurrent discovery.

The whole idea ("no resistance in tool call") is a *timing* claim: tool-call
latency should overlap instead of stacking. The clearest way to see that is a
Gantt of when each objective actually executes.

  * ascii_gantt   — one timeline of spans (plan + tool segments)
  * render_comparison — sequential vs batched on a shared time axis
  * trace_from_objectives — build spans from recorded run timestamps
  * save_png     — optional matplotlib image (if matplotlib is installed)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .types import Objective


@dataclass
class Span:
    label: str
    start: float          # seconds, relative to the trace base
    end: float
    kind: str = "tool"    # "plan" or "tool"
    status: str = "done"  # done | failed | running | pending


def trace_from_objectives(objectives, base_t: float | None = None) -> list[Span]:
    """Build tool-execution spans from a run's recorded timestamps."""
    starts = [o.started_at for o in objectives if o.started_at]
    base = base_t if base_t is not None else (min(starts) if starts else 0.0)
    spans: list[Span] = []
    for o in objectives:
        if o.started_at is None or o.finished_at is None:
            continue
        spans.append(
            Span(
                label=o.label,
                start=round(o.started_at - base, 3),
                end=round(o.finished_at - base, 3),
                kind="tool",
                status=o.status.value,
            )
        )
    return spans


def _trunc(s: str, w: int) -> str:
    s = s.replace("\n", " ")
    return s if len(s) <= w else s[: w - 1] + "…"


def ascii_gantt(
    spans: Sequence[Span],
    title: str,
    total: float | None = None,
    width: int = 52,
    label_w: int = 30,
) -> str:
    if not spans:
        return f"{title}\n  (no spans recorded)"

    if total is None:
        total = max(s.end for s in spans) - min(s.start for s in spans)
    total = max(total, 1e-6)

    def col(t: float) -> int:
        return max(0, min(width - 1, int(round(t / total * (width - 1)))))

    def bar(kind: str, c0: int, c1: int) -> str:
        c1 = max(c1, c0 + 1)
        fill = "█" if kind == "tool" else "░"
        return " " * c0 + fill * (c1 - c0) + " " * (width - c1)

    lines = [title]
    lines.append(f"t=0{' ' * (width - 9)}t={total:.2f}s")
    lines.append("─" * (label_w + 2) + "+" + "─" * (width + 2))
    for s in spans:
        c0, c1 = col(s.start), col(s.end)
        mark = "✓" if s.status == "done" else ("✗" if s.status == "failed" else "•")
        label = _trunc(s.label, label_w)
        lines.append(f"{mark} {label:<{label_w}} |{bar(s.kind, c0, c1)}|")
    return "\n".join(lines)


def render_comparison(
    seq_spans: Sequence[Span],
    batch_spans: Sequence[Span],
    speedup_x: float | None = None,
) -> str:
    seq_total = (max((s.end for s in seq_spans), default=0)
                 - min((s.start for s in seq_spans), default=0))
    batch_total = (max((s.end for s in batch_spans), default=0)
                   - min((s.start for s in batch_spans), default=0))
    total = max(seq_total, batch_total, 1e-6)

    out = [
        ascii_gantt(seq_spans, "SEQUENTIAL  — naive loop: N LLM turns, tool calls run serially", total=total),
        "",
        ascii_gantt(batch_spans, "BATCHED     — 1 LLM turn, tool calls run concurrently", total=total),
    ]
    if speedup_x is not None:
        out.append("")
        out.append(f"Wall-clock speedup: {speedup_x}x  (bars share the same time axis)")
    return "\n".join(out)


def split_brain_tree(task: str, objectives: Sequence[Objective], requested: int | None = None) -> str:
    """Render the single task decomposing into N parallel objective "lobes".

    This is the "split-brain" visual: one task at the root, branching into N
    tool-call objectives (each with kind/target/goal), making the decomposition
    and the fact that they are ONE batched response legible.
    """
    n = len(objectives)
    lines = ["SPLIT-BRAIN / TOOL-CALL BATCH"]
    lines.append(f"  TASK: {task}")
    if requested is not None and requested != n:
        lines.append(f"  (requested up to {requested}, model emitted {n})")
    for i, o in enumerate(objectives):
        last = i == n - 1
        conn = "└─" if last else "├─"
        kind = o.kind.value.upper()
        target = o.url or o.query
        lines.append(f"  {conn} [{i + 1}] {kind}")
        lines.append(f"  │     target: {target}")
        lines.append(f"  │     goal  : {o.goal}")
        if not last:
            lines.append("  │")
    return "\n".join(lines)


def save_png(
    seq_spans: Sequence[Span] | None,
    batch_spans: Sequence[Span],
    path: str,
    speedup_x: float | None = None,
) -> str:
    """Render a shareable PNG (requires matplotlib).

    If ``seq_spans`` is None, renders a single timeline of ``batch_spans``
    (used for a one-off batched run); otherwise a 2-row sequential-vs-batched
    comparison.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:  # pragma: no cover
        raise RuntimeError("save_png needs `pip install matplotlib`")

    def total_of(spans):
        return (max((s.end for s in spans), default=0)
                - min((s.start for s in spans), default=0))

    total = max(total_of(batch_spans), total_of(seq_spans or []), 1e-6)

    def draw(ax, spans, title):
        ax.set_xlim(0, total * 1.05)
        ax.set_ylim(-0.5, max(1, len(spans)) - 0.5)
        ax.set_yticks(range(len(spans)))
        ax.set_yticklabels([_trunc(s.label, 34) for s in spans], fontsize=7)
        ax.set_xlabel("seconds", fontsize=8)
        ax.set_title(title, fontsize=10)
        for i, s in enumerate(spans):
            color = "#2a9d8f" if s.kind == "tool" else "#e9c46a"
            ax.broken_barh([(s.start, max(s.end - s.start, 0.02))], (i - 0.4, 0.8), facecolors=color)
        ax.grid(axis="x", alpha=0.3)

    if seq_spans is None:
        fig, ax = plt.subplots(figsize=(10, max(2.5, 0.5 * len(batch_spans) + 1.5)))
        draw(ax, list(batch_spans), "BATCHED RUN — plan + concurrent tool calls")
    else:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(10, max(3, 0.5 * (len(seq_spans) + len(batch_spans)) + 2)))
        draw(ax1, list(seq_spans), "SEQUENTIAL — naive loop (N LLM turns, serial tool calls)")
        draw(ax2, list(batch_spans), "BATCHED — 1 LLM turn, concurrent tool calls")

    fig.legend(handles=[Patch(color="#2a9d8f", label="tool call"),
                        Patch(color="#e9c46a", label="planning inference")],
               loc="upper right", fontsize=8)
    if speedup_x is not None:
        fig.suptitle(f"Batched concurrent discovery — wall-clock speedup {speedup_x}x", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=140)
    return path
