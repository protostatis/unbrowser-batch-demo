"""Concurrent executor: runs the batch of objectives in parallel.

This is where "no resistance in tool call" lives. Rather than awaiting each
tool call serially (naive agent loop), we schedule ALL objectives at once and
bound concurrency with a semaphore. Blocking tools are dispatched to a thread
pool via ``asyncio.to_thread`` so their I/O overlaps on the wall clock.
"""

from __future__ import annotations

import asyncio
import time

from .tools import DiscoveryTool
from .types import Objective, Result, Status


class ConcurrentExecutor:
    def __init__(self, tool: DiscoveryTool, max_concurrency: int = 5):
        self.tool = tool
        self.max_concurrency = max_concurrency

    async def _execute_one(self, sem: asyncio.Semaphore, obj: Objective) -> Result:
        obj.status = Status.RUNNING
        obj.started_at = time.time()
        async with sem:
            try:
                data = await asyncio.to_thread(self.tool.run, obj)
                obj.status = Status.DONE
                obj.result = data
                return Result(objective_id=obj.id, ok=True, data=data)
            except Exception as e:  # surface failures without killing the batch
                obj.status = Status.FAILED
                obj.error = str(e)
                return Result(objective_id=obj.id, ok=False, error=str(e))
            finally:
                obj.finished_at = time.time()

    async def run_all(self, objectives: list[Objective]) -> list[Result]:
        sem = asyncio.Semaphore(self.max_concurrency)
        tasks = [self._execute_one(sem, obj) for obj in objectives]
        # asyncio.gather preserves input order -> results line up with objectives.
        return await asyncio.gather(*tasks)
