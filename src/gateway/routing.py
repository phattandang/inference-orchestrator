"""Policies that decide which worker gets a request."""

from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from gateway.registry import Worker


class Policy(Protocol):
    def choose(self, request: dict, workers: Sequence[Worker]) -> Worker:
        """Pick one of `workers`, which is never empty."""
        ...


class RoundRobin:
    """Take turns, ignoring load and caches. The baseline to beat."""

    def __init__(self) -> None:
        self._turn: Counter[str] = Counter()  # per model, so models don't skew each other

    def choose(self, request: dict, workers: Sequence[Worker]) -> Worker:
        model = request["model"]
        worker = workers[self._turn[model] % len(workers)]
        self._turn[model] += 1
        return worker
