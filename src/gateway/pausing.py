"""Pauses workers that pass their health checks but keep failing requests.

Such a worker answers so quickly that it looks idle, which would attract even
more requests. Health checks handle the workers that are down.
"""

import logging
import time
from collections.abc import Callable, Sequence

from gateway.registry import Registry, Worker

log = logging.getLogger("gateway")

FAILURES_IN_A_ROW = 3
FIRST_PAUSE_S = 5.0
LATER_PAUSE_S = 10.0  # after a failed trial


def is_failure(outcome: str) -> bool:
    """Whether the outcome of an attempt speaks against the worker.

    A full worker (503) works fine, and health checks deal with unreachable ones.
    """
    return outcome in ("dropped", "interrupted") or (outcome.startswith("5") and outcome != "503")


class Pausing:
    """After a pause, a worker gets one request at a time until it completes one."""

    def __init__(self, registry: Registry, clock: Callable[[], float] = time.monotonic):
        self._registry = registry
        self._clock = clock

    def ready(self, workers: Sequence[Worker]) -> list[Worker]:
        """Those of `workers` that may get a request now."""
        now = self._clock()
        return [w for w in workers if not w.paused or (not w.trials and now >= w.paused_until)]

    def opened(self, worker: Worker) -> bool:
        """A request is sent to the worker. Returns whether it is a trial."""
        worker.trials += worker.paused
        return worker.paused

    def closed(self, worker: Worker, trial: bool, outcome: str) -> None:
        """A request ended. `trial` is what `opened` returned for it."""
        worker.trials -= trial
        if worker.paused and not trial:
            return  # sent before the pause, so it says nothing new
        if is_failure(outcome):
            worker.failures += 1
            if worker.paused:
                self._pause(worker, LATER_PAUSE_S, outcome)
            elif worker.failures >= FAILURES_IN_A_ROW and worker.healthy:
                if self._may_pause(worker):
                    self._pause(worker, FIRST_PAUSE_S, outcome)
                elif worker.failures == FAILURES_IN_A_ROW:
                    log.warning(
                        "worker %s keeps failing (%s) but stays in use, because at most half "
                        "of the workers may be paused",
                        worker.url,
                        outcome,
                    )
        elif outcome.startswith("2"):
            if worker.paused:
                log.info("worker %s answers again and is no longer paused", worker.url)
            worker.failures = 0
            worker.paused_until = None

    def _may_pause(self, worker: Worker) -> bool:
        """Many failures at once suggest that the requests are to blame, not the workers."""
        peers = [
            w for w in self._registry.workers if w.healthy and set(w.models) & set(worker.models)
        ]
        return 2 * (sum(w.paused for w in peers) + 1) <= len(peers)

    def _pause(self, worker: Worker, seconds: float, outcome: str) -> None:
        worker.paused_until = self._clock() + seconds
        log.warning(
            "worker %s is paused for %g s after %d failures in a row, the last one: %s",
            worker.url,
            seconds,
            worker.failures,
            outcome,
        )
