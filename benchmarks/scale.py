"""Simulates fleets of thousands of workers, to compare designs before building them.

Nothing runs in real time and there is no HTTP. The workers follow the same
scheduling rules and costs as `simworker`, but a cache holds whole conversations
and shared instructions instead of blocks. `tests/test_scale.py` checks that the
results agree with the real routing policy and the detailed engine, for one
gateway. Nothing checks what is simulated between gateways and front doors.

    uv run python benchmarks/scale.py                  every design, 800 workers
    uv run python benchmarks/scale.py --workers 8000   takes a few minutes

There are two kinds of design. In a *pool*, every gateway can use every worker.
In *cells*, each worker belongs to one gateway, and a front door picks the cell.
"""

import argparse
import heapq
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from numba import njit

from gateway.routing import OPEN_REQUEST_TOKENS
from loadgen.workload import SCENARIOS, Scenario
from simworker.engine import EngineConfig

BASE_WORKERS = 8  # the scenarios are written for a fleet of this size
WORKERS_PER_POOL_GATEWAY = 16
# The front door skips cells with more than this many times the average load.
MAX_CELL_LOAD = 1.25

CACHE_ENTRIES = 96

# What a gateway knows about the work that a worker has from other gateways.
NOTHING, POLLED_ONLY, POLLED, SHARED = range(4)


@dataclass(frozen=True)
class Design:
    description: str
    others: int = NOTHING
    # Seconds between updates of what a gateway or front door knows of others.
    interval_s: float = 1.0
    knows_all_caches: bool = False  # otherwise only what it sent itself
    cell_size: int = 0  # 0 means a pool
    front_doors: int = 1


# In pools without shared cache knowledge, a conversation stays with one gateway.
DESIGNS = {
    "cells": Design("each gateway owns 8 workers", cell_size=8),
    "cells-20-doors": Design("the same, behind 20 front doors", cell_size=8, front_doors=20),
    "pool-own": Design("gateways know only their own requests"),
    "pool-polled": Design("gateways only ask the workers", POLLED_ONLY, knows_all_caches=True),
    "pool-own+polled": Design("both of the above", POLLED),
    "pool-shared": Design("gateways tell each other", SHARED, 0.2, knows_all_caches=True),
}


class Traffic(NamedTuple):
    """One row per conversation; the 2-D arrays have one column per turn."""

    start_s: np.ndarray
    customer: np.ndarray  # -1 if it has no shared instructions
    turns: np.ndarray
    user_tokens: np.ndarray
    answer_tokens: np.ndarray
    pause_s: np.ndarray
    system_tokens: int
    customers: int


@dataclass(frozen=True)
class Result:
    requests: int
    ttft_p50_s: float
    ttft_p95_s: float
    cache_hit_rate: float


def make_traffic(scenario: Scenario, scale: float, duration_s: float, seed: int) -> Traffic:
    """`scale` multiplies both the traffic and the number of customers."""
    rng = np.random.default_rng(seed)
    parts = [scenario, scenario.also] if scenario.also else [scenario]
    max_turns = max(part.turns[1] for part in parts)
    columns = []
    for part in parts:
        n = rng.poisson(part.sessions_per_s * scale * duration_s)
        # One shared prompt stays one shared prompt, however large the fleet.
        customers = part.tenants if part.tenants <= 1 else round(part.tenants * scale)
        customer = np.full(n, -1)
        if customers:
            popularity = 1 / np.arange(1, customers + 1)
            customer = rng.choice(customers, n, p=popularity / popularity.sum())
        size = (n, max_turns)
        columns.append(
            (
                rng.uniform(0, duration_s, n),
                customer,
                rng.integers(part.turns[0], part.turns[1], n, endpoint=True),
                rng.integers(*part.user_tokens, size, endpoint=True),
                rng.integers(*part.output_tokens, size, endpoint=True),
                rng.exponential(max(part.think_s, 1e-9), size),
            )
        )
    start, *rest = (np.concatenate(column) for column in zip(*columns, strict=True))
    order = np.argsort(start)
    customer, turns, user, answer, pause = (column[order] for column in rest)
    with_system = [p for p in parts if p.tenants]
    if len(with_system) > 1:
        raise ValueError("only one part of a scenario can have shared instructions")
    return Traffic(
        start[order],
        customer.astype(np.int64),
        turns.astype(np.int64),
        user.astype(np.int64),
        answer.astype(np.int64),
        pause,
        with_system[0].system_tokens if with_system else 0,
        int(customer.max(initial=-1)) + 1,
    )


def simulate(
    scenario: Scenario, design: Design, workers: int, duration_s: float = 24, seed: int = 1
) -> Result:
    """Requests from the first half are not measured, because caches are still cold."""
    traffic = make_traffic(scenario, workers / BASE_WORKERS, duration_s, seed)
    if design.cell_size:
        if workers % design.cell_size:
            raise ValueError("the workers must fill a whole number of cells")
        gateways = workers // design.cell_size
    else:
        gateways = max(workers // WORKERS_PER_POOL_GATEWAY, 1)
    c = EngineConfig()
    sent, first, prompt, cached = _run(
        traffic,
        workers,
        gateways,
        design.cell_size,
        design.others,
        design.interval_s,
        design.knows_all_caches,
        design.front_doors,
        duration_s,
        seed,
        # Passed in, not read as globals: Numba keeps compiled code until this file
        # changes, so it would miss new values in other files.
        float(OPEN_REQUEST_TOKENS),
        c.max_num_seqs,
        c.max_num_batched_tokens,
        c.block_size,
        c.num_blocks * c.block_size,
        (c.step_base_s, c.prefill_s_per_token, c.decode_s_per_seq),
    )
    if (first < 0).any():
        raise RuntimeError("some requests were never answered")
    measured = sent >= duration_s / 2
    ttft = (first - sent)[measured]
    return Result(
        requests=int(measured.sum()),
        ttft_p50_s=float(np.percentile(ttft, 50)),
        ttft_p95_s=float(np.percentile(ttft, 95)),
        cache_hit_rate=float(cached[measured].sum() / prompt[measured].sum()),
    )


# Kinds of events.
SEND, STEP_DONE, UPDATE = range(3)


@njit(nogil=True, cache=True)
def _run(
    traffic, W, G, cell_size, others, interval, knows_all, doors, duration, seed,
    open_cost, max_running, max_batch, block, cache_tokens, cost,
):  # fmt: skip
    """The simulation. W and G are the numbers of workers and gateways."""
    np.random.seed(seed)
    start_s, customer, turns, user, answer, pause, system_tokens, customers = traffic
    S, T = user.shape  # conversations, most turns
    R = int(turns.sum())  # requests

    # Requests
    r_session = np.zeros(R, np.int64)
    r_turn = np.zeros(R, np.int64)
    r_gateway = np.zeros(R, np.int64)
    r_sent = np.zeros(R)
    r_first = np.full(R, -1.0)  # when the first output came
    r_prompt = np.zeros(R, np.int64)
    r_cached = np.zeros(R, np.int64)
    r_new = np.zeros(R)  # tokens the gateway expected the worker to read
    r_to_read = np.zeros(R, np.int64)
    r_to_write = np.zeros(R, np.int64)
    r_memory = np.zeros(R, np.int64)  # tokens it holds that are not from the cache
    r_output = np.zeros(R, np.bool_)  # gets a token when the current step ends
    r_next = np.full(R, -1)  # the request behind it in the queue
    sent = 0

    # Conversations: where each turn went, and through which gateway
    history = np.zeros(S, np.int64)
    s_worker = np.full((S, T), -1)
    s_gateway = np.zeros((S, T), np.int64)
    s_turn = np.zeros(S, np.int64)

    # Workers
    running = np.zeros((W, max_running), np.int64)
    num_running = np.zeros(W, np.int64)
    head = np.full(W, -1)
    tail = np.full(W, -1)
    num_waiting = np.zeros(W, np.int64)
    memory = np.zeros(W, np.int64)
    stepping = np.zeros(W, np.bool_)
    # Cache entries: a customer's instructions, or (customers + s) for the rest
    # of conversation s
    c_key = np.full((W, CACHE_ENTRIES), -1)
    c_size = np.zeros((W, CACHE_ENTRIES), np.int64)
    c_used = np.zeros((W, CACHE_ENTRIES))
    c_total = np.zeros(W, np.int64)

    # What gateways know. `has` is true for a customer whose instructions were
    # sent to a worker and not dropped since.
    has = np.zeros((max(customers, 1), W), np.bool_)
    sent_by = {np.int64(-1)}  # (gateway, customer, worker) as one number
    own_open = np.zeros((G, W), np.float32)
    own_queued = np.zeros((G, W), np.float32)  # no output yet
    own_unread = np.zeros((G, W), np.float32)
    others_load = np.zeros((G if others else 1, W), np.float32)
    all_open = np.zeros(W)
    all_unread = np.zeros(W)
    average_new = 500.0  # polled queues have lengths only, so assume this much each

    # What front doors know: the open requests of each cell
    door_load = np.zeros((doors, G))
    door_updated = -np.random.random(doors) * interval

    score = np.zeros(W)
    new = np.zeros(W)

    events = [(start_s[s], s, SEND, s) for s in range(S)]
    heapq.heapify(events)
    order = S  # breaks ties between events
    if others:
        for g in range(G):
            heapq.heappush(events, (interval * (g + 0.5) / G, order, UPDATE, g))
            order += 1

    while events:
        now, _, kind, x = heapq.heappop(events)

        if kind == UPDATE:
            for w in range(W):
                if others == SHARED:
                    others_load[x, w] = (
                        max(all_unread[w] - own_unread[x, w], 0.0)
                        + max(all_open[w] - own_open[x, w], 0.0) * open_cost
                    )
                else:
                    waiting = float(num_waiting[w])
                    opened = waiting + num_running[w]
                    if others == POLLED:
                        waiting = max(waiting - own_queued[x, w], 0.0)
                        opened = max(opened - own_open[x, w], 0.0)
                    others_load[x, w] = waiting * average_new + opened * open_cost
            if now < duration + 5:
                heapq.heappush(events, (now + interval, order, UPDATE, x))
                order += 1
            continue

        if kind == SEND:
            if now > duration:
                continue
            s = x
            i = s_turn[s]
            s_turn[s] += 1
            who = customer[s]
            system = system_tokens if who >= 0 else 0
            if i == 0:
                history[s] = system
            prompt = history[s] + user[s, i]

            # Which gateway
            lo, hi = 0, W
            if not cell_size:
                g = np.random.randint(G) if knows_all else s * 7919 % G
            elif i > 0:
                g = s_gateway[s, 0]
            elif who < 0:
                g = np.random.randint(G)
            else:
                # Start from a cell that depends on the customer, so that its
                # conversations share caches, and move on while cells are busy.
                g = (who * 2654435761 + 12345) % 4294967296 % G
                door = np.random.randint(doors)
                if now - door_updated[door] > interval:
                    door_updated[door] = now
                    for cell in range(G):
                        door_load[door, cell] = all_open[
                            cell * cell_size : (cell + 1) * cell_size
                        ].sum()
                limit = MAX_CELL_LOAD * door_load[door].mean() + 1
                for _ in range(G):
                    if door_load[door, g] < limit:
                        break
                    g = (g + 1) % G
                door_load[door, g] += 1
            if cell_size:
                lo, hi = g * cell_size, (g + 1) * cell_size

            # Which worker: the least new text plus load, as in gateway/routing.py
            for w in range(lo, hi):
                new[w] = prompt
                if who >= 0 and has[who, w]:
                    if knows_all or (g * customers + who) * W + w in sent_by:
                        new[w] = prompt - system
            read = system
            for j in range(i):
                read += user[s, j]
                w = s_worker[s, j]
                if knows_all or s_gateway[s, j] == g:
                    new[w] = min(new[w], prompt - read)
                read += answer[s, j]
            worker = lo
            ties = 0
            for w in range(lo, hi):
                score[w] = new[w]
                if others != POLLED_ONLY:
                    score[w] += own_unread[g, w] + own_open[g, w] * open_cost
                if others:
                    score[w] += others_load[g, w]
                if w == lo or score[w] < score[worker]:
                    worker = w
                    ties = 1
                elif score[w] == score[worker]:
                    ties += 1
                    if np.random.random() * ties < 1:
                        worker = w

            s_worker[s, i] = worker
            s_gateway[s, i] = g
            if who >= 0:
                has[who, worker] = True
                sent_by.add((g * customers + who) * W + worker)
            r = sent
            sent += 1
            r_session[r] = s
            r_turn[r] = i
            r_gateway[r] = g
            r_sent[r] = now
            r_prompt[r] = prompt
            r_to_write[r] = answer[s, i]
            r_new[r] = new[worker]
            average_new += 0.001 * (new[worker] - average_new)
            own_open[g, worker] += 1
            own_queued[g, worker] += 1
            own_unread[g, worker] += new[worker]
            all_open[worker] += 1
            all_unread[worker] += new[worker]
            if tail[worker] < 0:
                head[worker] = r
            else:
                r_next[tail[worker]] = r
            tail[worker] = r
            num_waiting[worker] += 1

        else:  # STEP_DONE: hand out this step's tokens
            worker = x
            stepping[worker] = False
            kept = 0
            for j in range(num_running[worker]):
                r = running[worker, j]
                if r_output[r]:
                    r_output[r] = False
                    g = r_gateway[r]
                    if r_first[r] < 0:
                        r_first[r] = now
                        own_queued[g, worker] -= 1
                        own_unread[g, worker] -= r_new[r]
                        all_unread[worker] -= r_new[r]
                    r_to_write[r] -= 1
                    r_memory[r] += 1
                    memory[worker] += 1
                    if r_to_write[r] == 0:
                        own_open[g, worker] -= 1
                        all_open[worker] -= 1
                        memory[worker] -= r_memory[r]
                        s, i = r_session[r], r_turn[r]
                        history[s] = r_prompt[r] + answer[s, i]
                        size = history[s] - (system_tokens if customer[s] >= 0 else 0)
                        for e in range(CACHE_ENTRIES):
                            if c_key[worker, e] == customers + s:
                                c_total[worker] += size - c_size[worker, e]
                                c_size[worker, e] = size
                                c_used[worker, e] = now
                        if i + 1 < turns[s]:
                            heapq.heappush(events, (now + pause[s, i + 1], order, SEND, s))
                            order += 1
                        continue
                running[worker, kept] = r
                kept += 1
            num_running[worker] = kept

        # Start the worker's next step, sharing out its tokens as simworker does:
        # running requests first, then waiting ones.
        w = worker
        if stepping[w] or (num_running[w] == 0 and head[w] < 0):
            continue
        budget = max_batch
        prefill = decode = 0
        for j in range(num_running[w]):
            if budget <= 0:
                break
            r = running[w, j]
            if r_to_read[r] > 0:
                n = min(r_to_read[r], budget)
                r_to_read[r] -= n
                prefill += n
                budget -= n
                r_output[r] = r_to_read[r] == 0
            else:
                decode += 1
                budget -= 1
                r_output[r] = True
        while head[w] >= 0 and budget > 0 and num_running[w] < max_running:
            r = head[w]
            s = r_session[r]
            who = customer[s]
            system = system_tokens if who >= 0 else 0
            system_entry = own_entry = -1
            for e in range(CACHE_ENTRIES):
                if who >= 0 and c_key[w, e] == who:
                    system_entry = e
                elif c_key[w, e] == customers + s:
                    own_entry = e
            hit = system if system_entry >= 0 else 0
            if own_entry >= 0:
                hit = system + c_size[w, own_entry]
            hit = min(hit, r_prompt[r] - 1) // block * block
            needed = r_prompt[r] - hit
            if memory[w] + needed > cache_tokens and num_running[w] > 0:
                break
            head[w] = r_next[r]
            if head[w] < 0:
                tail[w] = -1
            num_waiting[w] -= 1
            r_cached[r] = hit
            r_memory[r] = needed
            memory[w] += needed

            # Put the instructions and the conversation in the cache.
            for part in range(2):
                if part == 0:
                    if who < 0:
                        continue
                    key, size, entry = who, system, system_entry
                else:
                    key, size, entry = customers + s, r_prompt[r] - system, own_entry
                if entry < 0:
                    entry = _free_entry(w, c_key, c_size, c_used, c_total, has, customers)
                    c_key[w, entry] = key
                c_total[w] += size - c_size[w, entry]
                c_size[w, entry] = size
                # Slightly newer, so instructions outlive the conversations using them.
                c_used[w, entry] = now + (1e-6 if part == 0 else 0.0)
            while c_total[w] > cache_tokens:
                oldest = _oldest_entry(c_key[w], c_used[w])
                if c_used[w, oldest] >= now:
                    break
                _drop(w, oldest, c_key, c_size, c_total, has, customers)

            n = min(needed, budget)
            r_to_read[r] = needed - n
            prefill += n
            budget -= n
            r_output[r] = r_to_read[r] == 0
            running[w, num_running[w]] = r
            num_running[w] += 1
        stepping[w] = True
        took = cost[0] + prefill * cost[1] + decode * cost[2]
        heapq.heappush(events, (now + took, order, STEP_DONE, w))
        order += 1

    return r_sent[:sent], r_first[:sent], r_prompt[:sent], r_cached[:sent]


@njit(nogil=True, cache=True)
def _oldest_entry(keys, used):
    oldest = -1
    for e in range(len(keys)):
        if keys[e] >= 0 and (oldest < 0 or used[e] < used[oldest]):
            oldest = e
    return oldest


@njit(nogil=True, cache=True)
def _drop(w, entry, c_key, c_size, c_total, has, customers):
    if c_key[w, entry] < customers:
        has[c_key[w, entry], w] = False
    c_total[w] -= c_size[w, entry]
    c_key[w, entry] = -1
    c_size[w, entry] = 0


@njit(nogil=True, cache=True)
def _free_entry(w, c_key, c_size, c_used, c_total, has, customers):
    for e in range(CACHE_ENTRIES):
        if c_key[w, e] < 0:
            return e
    e = _oldest_entry(c_key[w], c_used[w])
    _drop(w, e, c_key, c_size, c_total, has, customers)
    return e


def main() -> None:
    p = argparse.ArgumentParser(description="Compare fleet designs in a fast simulation.")
    p.add_argument("--scenario", nargs="+", choices=SCENARIOS, default=["agents", "same-prompt"])
    p.add_argument("--design", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    p.add_argument("--workers", type=int, default=800)
    p.add_argument("--traffic", type=float, default=2.0, help="times the scenario's usual rate")
    p.add_argument("--duration", type=float, default=24, help="simulated seconds")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    def run(job: tuple[str, str]) -> tuple[Result, float]:
        scenario = SCENARIOS[job[0]]
        # The part sent at the same time gets busier too.
        also = scenario.also and replace(
            scenario.also, sessions_per_s=scenario.also.sessions_per_s * a.traffic
        )
        scenario = replace(
            scenario, sessions_per_s=scenario.sessions_per_s * a.traffic, also=also
        )
        begin = time.perf_counter()
        result = simulate(scenario, DESIGNS[job[1]], a.workers, a.duration, a.seed)
        return result, time.perf_counter() - begin

    jobs = [(s, d) for s in a.scenario for d in a.design]
    print(f"{a.workers} workers, {a.traffic:g}x traffic")
    print("scenario     design           TTFT p50  TTFT p95  cache hits  requests   took")
    # Three at a time: large pools need about 0.5 GB each.
    with ThreadPoolExecutor(3) as pool:
        for (scenario, design), (r, took) in zip(jobs, pool.map(run, jobs), strict=True):
            print(
                f"{scenario:12} {design:16} {r.ttft_p50_s * 1000:5.0f} ms"
                f" {r.ttft_p95_s * 1000:6.0f} ms  {r.cache_hit_rate:9.0%}"
                f" {r.requests:9}  {took:4.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
