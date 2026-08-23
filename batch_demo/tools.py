"""Discovery tools.

A tool executes ONE Objective (one tool call). The executor runs many of these
concurrently. Tools are deliberately synchronous + blocking; the executor wraps
them in ``asyncio.to_thread`` so real browser I/O overlaps instead of serializing
behind the event loop.
"""

from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod

from .types import Objective, Result


class DiscoveryTool(ABC):
    name = "discovery"

    @abstractmethod
    def run(self, objective: Objective) -> dict:
        """Execute one objective and return a JSON-serialisable dict."""


class MockDiscoveryTool(DiscoveryTool):
    """Keyless tool that simulates discovery latency + a realistic payload.

    Used to prove the concurrency architecture without network/binary access.
    Each call sleeps ``latency`` (±jitter) to emulate a browser round-trip.
    """

    name = "mock_discovery"

    def __init__(self, latency: float = 1.2, jitter: float = 0.4):
        self.latency = latency
        self.jitter = jitter

    def run(self, objective: Objective) -> dict:
        sleep_for = max(0.05, self.latency + random.uniform(-self.jitter, self.jitter))
        time.sleep(sleep_for)
        target = objective.url or objective.query
        return {
            "target": target,
            "goal": objective.goal,
            "hits": [
                {
                    "title": f"Result {i+1} for {target}",
                    "url": f"https://example.com/{objective.id}/r{i+1}",
                    "snippet": f"Simulated discovery hit {i+1} relevant to: {objective.goal}",
                }
                for i in range(1, 4)
            ],
            "discovered_at": time.time(),
        }


class UnbrowserDiscoveryTool(DiscoveryTool):
    """Real tool backed by ``unbrowser.SmartClient``.

    SmartClient is stateful (one page/session per instance), so we spin up a
    fresh client *per objective* inside ``run``. Because objectives execute in
    worker threads (see executor), several clients run concurrently.
    """

    name = "unbrowser_smart"

    def __init__(self, binary: str | None = None, brave_api_key: str | None = None):
        self._binary = binary
        self._brave = brave_api_key

    def run(self, objective: Objective) -> dict:
        from unbrowser.smart import SmartClient

        kwargs = {}
        if self._binary:
            kwargs["binary"] = self._binary
        with SmartClient(**kwargs) as client:
            if objective.kind.value == "navigate" and objective.url:
                bundle = client.navigate_auto(objective.url, goal=objective.goal or None)
                return {
                    "target": objective.url,
                    "navigate": bundle.get("navigate"),
                    "discover": bundle.get("discover"),
                    "cards": bundle.get("cards"),
                }
            # default: search
            query = objective.query or objective.goal
            hits = client.search(query, engine="brave")
            return {"target": query, "hits": hits}
