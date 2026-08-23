"""Batched concurrent discovery demo.

An LLM planner emits a batch of parallel discovery objectives (tool calls) in a
single inference turn; a concurrent smart-client executor fans them out so tool
latency overlaps; results are aggregated into one message. LLM inference turns
stay ~2 regardless of N — "no resistance in tool call".
"""

from __future__ import annotations

__all__ = ["agent", "benchmark", "executor", "planner", "tools", "types"]
