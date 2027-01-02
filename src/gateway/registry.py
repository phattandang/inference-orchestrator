"""Which workers exist, which are healthy, and which models they serve."""

import asyncio
import logging
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass, field

import aiohttp

log = logging.getLogger("gateway")

CHECK_INTERVAL_S = 1.0
CHECK_TIMEOUT = aiohttp.ClientTimeout(total=2.0)
# One slow answer from a busy worker should not take it out of service.
FAILURES_BEFORE_DOWN = 2
# A worker can hang with its connections open. After this many failures its
# unfinished requests are given up, so that they can go to another worker.
FAILURES_BEFORE_LOST = 5


@dataclass(eq=False)
class Worker:
    url: str
    healthy: bool = False
    models: tuple[str, ...] = ()  # kept while down; empty if never reached
    in_flight: int = 0  # requests this gateway currently has open
    unread_tokens: int = 0  # estimated prompt tokens it still has to read for them
    failed_checks: int = 0
    failures: int = 0  # requests it failed in a row; see pausing.py
    paused_until: float | None = None  # stays set until a trial request succeeds
    trials: int = 0  # open requests that were sent to it while paused
    _waits: set[asyncio.Timeout] = field(default_factory=set, repr=False)

    @property
    def lost(self) -> bool:
        return self.failed_checks >= FAILURES_BEFORE_LOST

    @property
    def paused(self) -> bool:
        return self.paused_until is not None

    async def until_lost[T](self, reply: Awaitable[T]) -> T:
        """Wait for this worker's reply, or raise TimeoutError once it is lost."""
        async with asyncio.timeout(0 if self.lost else None) as wait:
            self._waits.add(wait)
            try:
                return await reply
            finally:
                self._waits.discard(wait)

    def check_failed(self) -> None:
        self.failed_checks += 1
        if self.lost:
            for wait in self._waits:
                wait.reschedule(0)  # already past, so it expires now


class Registry:
    """The fleet. Workers can be added and removed while requests are running."""

    def __init__(self, urls: Iterable[str]):
        self.workers: list[Worker] = []
        self._session: aiohttp.ClientSession | None = None
        self._checks: set[asyncio.Task] = set()
        for url in urls:
            self.add(url)

    def add(self, url: str) -> Worker:
        """Add a worker. It gets requests once it passes a health check."""
        url = url.rstrip("/")
        for worker in self.workers:
            if worker.url == url:  # listed twice, it would get double the traffic
                return worker
        worker = Worker(url)
        self.workers.append(worker)
        if self._session is not None:
            self._keep_checking(worker)
        return worker

    def remove(self, worker: Worker) -> None:
        """Send no more requests to a worker, but let its current ones finish."""
        self.workers.remove(worker)

    def available(self, model: str) -> list[Worker]:
        return [w for w in self.workers if w.healthy and model in w.models]

    def might_serve(self, model: str) -> bool:
        """True if a worker that is down serves `model`, or could for all we know."""
        return any(model in w.models or not w.models for w in self.workers)

    def mark_down(self, worker: Worker, reason: str) -> None:
        if worker.healthy:
            log.warning("worker %s is down: %s", worker.url, reason)
        worker.healthy = False

    def start(self, session: aiohttp.ClientSession) -> None:
        self._session = session
        for worker in self.workers:
            self._keep_checking(worker)

    async def stop(self) -> None:
        for task in self._checks:
            task.cancel()
        await asyncio.gather(*self._checks, return_exceptions=True)

    def _keep_checking(self, worker: Worker) -> None:
        async def loop() -> None:
            # A removed worker is watched until its last request is done.
            while worker in self.workers or worker.in_flight:
                await self.check(worker, self._session)
                await asyncio.sleep(CHECK_INTERVAL_S)

        task = asyncio.create_task(loop())
        self._checks.add(task)
        task.add_done_callback(self._checks.discard)

    async def check(self, worker: Worker, session: aiohttp.ClientSession) -> None:
        options = {"timeout": CHECK_TIMEOUT, "raise_for_status": True}
        try:
            async with session.get(f"{worker.url}/health", **options):
                pass
            async with session.get(f"{worker.url}/v1/models", **options) as r:
                models = tuple(card["id"] for card in (await r.json())["data"])
        except Exception as e:  # whatever goes wrong, checking must continue
            worker.check_failed()
            if worker.failed_checks >= FAILURES_BEFORE_DOWN:
                self.mark_down(worker, describe(e))
            return
        if not worker.healthy:
            log.info("worker %s is up, serving %s", worker.url, ", ".join(models))
            # It was probably restarted, so earlier failures say little about it.
            worker.failures = 0
            worker.paused_until = None
        worker.failed_checks = 0
        worker.models = models
        worker.healthy = True


def describe(e: Exception) -> str:
    """A short reason. The repr of some aiohttp errors runs to hundreds of characters."""
    if isinstance(e, aiohttp.ClientResponseError):
        return f"HTTP {e.status}"
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
