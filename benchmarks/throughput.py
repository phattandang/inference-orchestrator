"""How much does the gateway slow things down, compared to calling workers directly?

The simulated workers' speed caps the throughput, so this shows whether the
gateway keeps up with them. It says nothing about GPU speed.

    uv run python benchmarks/throughput.py
"""

import asyncio
import itertools
import statistics
import time

import common
from loadgen.fleet import free_ports

WORKERS = 20
STREAMS = 100
MAX_TOKENS = 200
ROUNDS = 5


async def main() -> None:
    gateway_port, *ports = free_ports(WORKERS + 1)
    programs = [common.start_worker(p) for p in ports]
    programs.append(common.start_gateway(gateway_port, ports))
    gateway = common.url(gateway_port)
    targets = {"direct": [common.url(p) for p in ports], "gateway": [gateway]}
    speeds: dict[str, list[float]] = {name: [] for name in targets}
    first_outputs: dict[str, list[float]] = {name: [] for name in targets}
    ids = itertools.count()

    try:
        async with common.session() as http:
            await common.wait_healthy(http, gateway, WORKERS, programs)
            await asyncio.sleep(1)
            for round_ in range(ROUNDS):
                # Swap the order every round so neither side always goes first.
                for name in list(targets)[:: 1 if round_ % 2 else -1]:
                    urls = targets[name]
                    start = time.perf_counter()
                    replies = await asyncio.gather(
                        *(
                            common.ask(http, urls[i % len(urls)], f"q {next(ids)}", MAX_TOKENS, True)
                            for i in range(STREAMS)
                        )
                    )
                    elapsed = time.perf_counter() - start
                    if any(outcome != "ok" for outcome, _ in replies):
                        raise SystemExit("some requests failed, so this run is not valid")
                    speeds[name].append(STREAMS * MAX_TOKENS / elapsed)
                    first_outputs[name].append(statistics.median(first for _, first in replies))
                    await asyncio.sleep(0.3)
            lag = await common.max_lag(http, ports)
    finally:
        for program in programs:
            program.kill()

    print(f"{STREAMS} streams, {WORKERS} workers, median of {ROUNDS} rounds")
    for name in targets:
        s = speeds[name]
        print(
            f"  {name:8} {statistics.median(s):,.0f} tokens/s ({min(s):,.0f}-{max(s):,.0f}), "
            f"first token after {statistics.median(first_outputs[name]) * 1000:.0f} ms"
        )
    print(f"  worst simulator lag: {lag * 1000:.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
