"""Which workers exist, which are healthy, and which models they serve."""

import asyncio
import logging
from collections.abc import Iterable
from dataclasses import dataclass

import aiohttp

log = logging.getLogger("gateway")

CHECK_INTERVAL_S = 1.0
CHECK_TIMEOUT = aiohttp.ClientTimeout(total=2.0)
# One slow answer from a busy worker should not take it out of service.
FAILURES_BEFORE_DOWN = 2


@dataclass(eq=False)
class Worker:
    url: str
    healthy: bool = False
    models: tuple[str, ...] = ()  # kept while down; empty if never reached
    in_flight: int = 0  # requests this gateway currently has open
    failed_checks: int = 0


class Registry:
    def __init__(self, urls: Iterable[str]):
        # dict.fromkeys drops duplicates, which would get double the traffic.
        self.workers = [Worker(u) for u in dict.fromkeys(u.rstrip("/") for u in urls)]

    def available(self, model: str) -> list[Worker]:
        return [w for w in self.workers if w.healthy and model in w.models]

    def might_serve(self, model: str) -> bool:
        """True if a worker that is down serves `model`, or could for all we know."""
        return any(model in w.models or not w.models for w in self.workers)

    def mark_down(self, worker: Worker, reason: str) -> None:
        if worker.healthy:
            log.warning("worker %s is down: %s", worker.url, reason)
        worker.healthy = False

    async def watch(self, session: aiohttp.ClientSession) -> None:
        """Check every worker forever."""

        async def watch_one(worker: Worker) -> None:
            while True:
                await self.check(worker, session)
                await asyncio.sleep(CHECK_INTERVAL_S)

        await asyncio.gather(*(watch_one(w) for w in self.workers))

    async def check(self, worker: Worker, session: aiohttp.ClientSession) -> None:
        options = {"timeout": CHECK_TIMEOUT, "raise_for_status": True}
        try:
            async with session.get(f"{worker.url}/health", **options):
                pass
            async with session.get(f"{worker.url}/v1/models", **options) as r:
                models = tuple(card["id"] for card in (await r.json())["data"])
        except Exception as e:  # whatever goes wrong, checking must continue
            worker.failed_checks += 1
            if worker.failed_checks >= FAILURES_BEFORE_DOWN:
                self.mark_down(worker, repr(e))
            return
        if not worker.healthy:
            log.info("worker %s is up, serving %s", worker.url, ", ".join(models))
        worker.failed_checks = 0
        worker.models = models
        worker.healthy = True
