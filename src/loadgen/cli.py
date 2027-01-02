"""Command line: run scenarios, print a table, save the results."""

import argparse
import asyncio
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from gateway.routing import DEFAULT_POLICY, POLICIES
from loadgen.fleet import local_fleet
from loadgen.report import Summary, summarize
from loadgen.runner import play
from loadgen.workload import SCENARIOS, make_sessions

COLUMNS: list[tuple[str, Callable[[Summary], float], str]] = [
    ("TTFT p50 ms", lambda s: s.ttft_p50_s * 1000, ".0f"),
    ("TTFT p95 ms", lambda s: s.ttft_p95_s * 1000, ".0f"),
    ("answer p50 s", lambda s: s.latency_p50_s, ".2f"),
    ("answer p95 s", lambda s: s.latency_p95_s, ".2f"),
    ("tokens/s", lambda s: s.output_tokens_per_s, ".0f"),
    ("cache hit %", lambda s: s.cache_hit_rate * 100, ".0f"),
    ("best hit %", lambda s: s.best_cache_hit_rate * 100, ".0f"),
    ("busiest worker", lambda s: s.busiest_worker_share, ".1f"),  # times its fair share
]


def benchmark(
    scenario: str,
    policy: str,
    workers: int,
    duration_s: float,
    warmup_s: float,
    seed: int,
    broken: int = 0,
) -> Summary:
    """Run one scenario on a fresh fleet, so no run inherits another's caches."""
    sessions = make_sessions(SCENARIOS[scenario], duration_s, seed)
    with local_fleet(workers, policy, broken) as fleet:
        run = asyncio.run(play(fleet.url, "sim-8b", sessions, duration_s))
        lag = max(fleet.worker_metric("sim:max_lag_seconds"))
    return summarize(run, warmup_s, duration_s, workers, lag)


def table(results: dict[str, list[Summary]]) -> str:
    """One row per scenario: the average over seeds, then the range."""
    rows = [["scenario", *(name for name, _, _ in COLUMNS), "failed"]]
    for scenario, summaries in results.items():
        row = [scenario]
        for _, value, spec in COLUMNS:
            values = [value(s) for s in summaries]
            cell = format(mean(values), spec)
            if len(values) > 1:
                cell += f" ({min(values):{spec}}-{max(values):{spec}})"
            row.append(cell)
        failed = sum(s.failed for s in summaries)
        rows.append([*row, f"{failed}/{sum(s.requests for s in summaries)}"])
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return "\n".join(
        "  ".join(cell.rjust(w) for cell, w in zip(row, widths, strict=True)) for row in rows
    )


def main() -> None:
    p = argparse.ArgumentParser(prog="loadgen", description="Benchmark a simulated fleet.")
    p.add_argument("--scenario", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--policy", choices=POLICIES, default=DEFAULT_POLICY)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--broken", type=int, default=0, help="workers that fail every request")
    p.add_argument("--duration", type=float, default=40, help="seconds of traffic per run")
    p.add_argument("--warmup", type=float, default=10, help="seconds left out of the results")
    p.add_argument("--seeds", type=int, nargs="+", default=[1], help="one run for each")
    p.add_argument("--save", type=Path, help="write the results to this JSON file")
    a = p.parse_args()
    if not 0 <= a.warmup < a.duration:
        p.error("--warmup must be shorter than --duration")

    results: dict[str, list[Summary]] = {}
    for scenario in a.scenario:
        for seed in a.seeds:
            s = benchmark(scenario, a.policy, a.workers, a.duration, a.warmup, seed, a.broken)
            results.setdefault(scenario, []).append(s)
            print(f"{scenario} seed {seed}: {s.requests} requests, peak {s.peak_in_flight} at once")
            for warning in s.warnings:
                print(f"  WARNING, do not trust this run: {warning}")
    print("\n" + table(results))
    if a.save:
        names = ("policy", "workers", "broken", "duration", "warmup", "seeds")
        settings = {k: getattr(a, k) for k in names}
        data = {
            "settings": settings,
            "scenarios": {name: asdict(SCENARIOS[name]) for name in results},
            "results": {name: [asdict(s) for s in runs] for name, runs in results.items()},
        }
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
