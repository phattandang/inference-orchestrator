"""What happens to requests when workers crash under load?

Kills one of four workers at a time, restarting it before the next crash.
Crashes are spaced so that no request can meet two of them: a request that
fails on two workers is given up on purpose (HTTP 502).

    uv run python benchmarks/failover.py streaming
    uv run python benchmarks/failover.py full
"""

import argparse
import asyncio
import itertools
import time
from collections import Counter

import common

WORKERS = 4
CLIENTS = 64
CRASHES = 8
MAX_TOKENS = 50
# Few enough that a crashed worker holds waiting requests as well as started ones.
WORKER_ARGS = ("--max-num-seqs", "8")


async def main(stream: bool) -> None:
    ports = [common.free_port() for _ in range(WORKERS)]
    workers = [common.start_worker(p, *WORKER_ARGS) for p in ports]
    gateway_port = common.free_port()
    gateway_process = common.start_gateway(gateway_port, ports)
    gateway = common.url(gateway_port)

    outcomes: Counter[str] = Counter()
    started: dict[int, float] = {}  # open requests and when they were sent
    ids = itertools.count()
    running = True

    async def client() -> None:
        while running:
            i = next(ids)
            started[i] = time.perf_counter()
            outcome, _ = await common.ask(http, gateway, f"question {i} " * 10, MAX_TOKENS, stream)
            del started[i]
            outcomes[outcome] += 1

    try:
        async with common.session() as http:
            await common.wait_healthy(http, gateway, WORKERS)
            clients = [asyncio.create_task(client()) for _ in range(CLIENTS)]
            await asyncio.sleep(2)
            recovered_at = 0.0
            for crash in range(CRASHES):
                while min(started.values()) < recovered_at:
                    await asyncio.sleep(0.02)
                i = crash % WORKERS
                workers[i].kill()
                workers[i].wait()
                await asyncio.sleep(1)
                workers[i] = common.start_worker(ports[i], *WORKER_ARGS)
                await common.wait_healthy(http, gateway, WORKERS)
                recovered_at = time.perf_counter()
            running = False
            await asyncio.gather(*clients)
            attempts = await common.read_metric(http, gateway, "gateway:requests_total")
            lag = await common.max_lag(http, ports)
    finally:
        common.stop([*workers, gateway_process])

    total = sum(outcomes.values())
    # With one crash per request at most, each failed attempt is a different request.
    before_output = int(attempts.get("dropped", 0) + attempts.get("unreachable", 0))
    failed = total - outcomes["ok"]
    hit = before_output + int(attempts.get("interrupted", 0))
    print(f"{'streaming' if stream else 'full'} answers: {CRASHES} crashes, {total} requests")
    print(f"  as seen by clients:         {dict(outcomes)}")
    print(f"  hit by a crash:             {hit}, of which {before_output} before any output")
    print(f"  recovered on another worker: {hit - failed} ({(hit - failed) / hit:.1%})")
    print(f"  worst simulator lag:        {lag * 1000:.0f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crash workers under load.")
    parser.add_argument("answers", choices=["streaming", "full"])
    asyncio.run(main(parser.parse_args().answers == "streaming"))
