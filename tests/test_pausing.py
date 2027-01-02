"""Pausing workers that keep failing requests, without a network and with a fake clock."""

import logging

import pytest

from gateway.pausing import (
    FAILURES_IN_A_ROW,
    FIRST_PAUSE_S,
    LATER_PAUSE_S,
    Pausing,
)
from gateway.registry import Registry


class Fleet:
    def __init__(self, n: int, models: tuple[str, ...] = ("sim",)):
        self.registry = Registry(f"http://w{i}" for i in range(n))
        self.workers = self.registry.workers
        for w in self.workers:
            w.healthy, w.models = True, models
        self.now = 1000.0
        self.pausing = Pausing(self.registry, lambda: self.now)

    def send(self, worker, *outcomes: str) -> None:
        """One request after the other."""
        for outcome in outcomes:
            self.pausing.closed(worker, self.pausing.opened(worker), outcome)

    def ready(self, worker) -> bool:
        return worker in self.pausing.ready(self.workers)


FAIL = ("500",) * FAILURES_IN_A_ROW


@pytest.mark.parametrize("outcome", ["500", "502", "dropped", "interrupted"])
def test_a_worker_is_paused_after_enough_failures_in_a_row(outcome, caplog):
    fleet = Fleet(4)
    w = fleet.workers[0]
    fleet.send(w, *[outcome] * (FAILURES_IN_A_ROW - 1))
    assert fleet.ready(w)
    fleet.send(w, outcome)
    assert w.paused and not fleet.ready(w)
    assert fleet.pausing.ready(fleet.workers) == fleet.workers[1:]
    (record,) = caplog.records
    assert "http://w0 is paused for 5 s" in record.getMessage()
    assert outcome in record.getMessage()


def test_a_success_in_between_starts_the_count_again():
    fleet = Fleet(4)
    fleet.send(fleet.workers[0], "500", "500", "200", "500", "500")
    assert not fleet.workers[0].paused


@pytest.mark.parametrize("outcome", ["503", "400", "404", "cancelled", "unreachable"])
def test_some_outcomes_say_nothing_about_the_worker(outcome):
    fleet = Fleet(4)
    w = fleet.workers[0]
    fleet.send(w, *[outcome] * 10)
    assert w.failures == 0
    fleet.send(w, "500", outcome, "500", outcome, "500")
    assert w.paused


def test_after_a_pause_one_request_at_a_time_decides():
    fleet = Fleet(4)
    w = fleet.workers[0]
    fleet.send(w, *FAIL)
    fleet.now += FIRST_PAUSE_S - 0.1
    assert not fleet.ready(w)
    fleet.now += 0.1
    assert fleet.ready(w)
    trial = fleet.pausing.opened(w)
    assert trial and not fleet.ready(w)
    fleet.pausing.closed(w, trial, "500")  # one failure is now enough
    fleet.now += LATER_PAUSE_S - 0.1
    assert not fleet.ready(w)
    fleet.now += 0.1
    fleet.send(w, "400")  # says nothing, so the next request is a trial too
    assert w.paused and fleet.ready(w)
    fleet.send(w, "200")
    assert not w.paused
    fleet.send(w, "500", "500")
    assert not w.paused


def test_requests_sent_before_the_pause_do_not_change_it():
    fleet = Fleet(4)
    w = fleet.workers[0]
    old = [fleet.pausing.opened(w) for _ in range(2)]
    fleet.send(w, *FAIL)
    until = w.paused_until
    fleet.now += FIRST_PAUSE_S
    assert fleet.ready(w), "open requests from before the pause must not block the trial"
    for trial, outcome in zip(old, ("200", "500"), strict=True):
        fleet.pausing.closed(w, trial, outcome)
    assert w.paused_until == until


@pytest.mark.parametrize(("workers", "most"), [(1, 0), (2, 1), (3, 1), (8, 4)])
def test_at_most_half_of_the_workers_are_paused(workers, most, caplog):
    fleet = Fleet(workers)
    for w in fleet.workers:
        fleet.send(w, *FAIL, "500")
    assert sum(w.paused for w in fleet.workers) == most
    warnings = [r for r in caplog.records if "stays in use" in r.getMessage()]
    assert len(warnings) == workers - most


def test_half_is_counted_among_healthy_workers_with_the_same_model():
    fleet = Fleet(6)
    for w in fleet.workers[2:]:
        w.models = ("other",)
    a, b = fleet.workers[:2]
    fleet.send(a, *FAIL)
    fleet.send(b, *FAIL)
    assert a.paused and not b.paused
    c, d, e, f = fleet.workers[2:]
    e.healthy = f.healthy = False
    fleet.send(c, *FAIL)
    fleet.send(d, *FAIL)
    assert c.paused and not d.paused


def test_a_worker_that_kept_failing_is_paused_once_there_is_room():
    fleet = Fleet(2)
    a, b = fleet.workers
    fleet.send(a, *FAIL)
    fleet.send(b, *FAIL)
    fleet.now += FIRST_PAUSE_S
    fleet.send(a, "200")
    fleet.send(b, "500")
    assert b.paused and not a.paused


def test_recovery_is_logged(caplog):
    fleet = Fleet(2)
    with caplog.at_level(logging.INFO):
        fleet.send(fleet.workers[0], *FAIL, "200")
    assert "no longer paused" in caplog.messages[-1]
