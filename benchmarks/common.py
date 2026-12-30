"""Shared by the benchmarks: starts real processes and sends them requests."""

import asyncio
import re
import socket
import subprocess
import sys
import time

import aiohttp


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def start_worker(port: int, *args: str) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "simworker", "--model", "sim", "--port", str(port)]
    return subprocess.Popen([*cmd, *args])


def start_gateway(port: int, worker_ports: list[int]) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "gateway", "--port", str(port)]
    for p in worker_ports:
        cmd += ["--worker", url(p)]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop(processes: list[subprocess.Popen]) -> None:
    for p in processes:
        p.kill()
    for p in processes:
        p.wait()


def session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=60)
    )


async def wait_healthy(http: aiohttp.ClientSession, gateway: str, count: int) -> None:
    end = time.monotonic() + 40
    while time.monotonic() < end:
        try:
            async with http.get(f"{gateway}/workers") as r:
                if sum(w["healthy"] for w in await r.json()) == count:
                    return
        except aiohttp.ClientError:
            pass  # the gateway itself is still starting
        await asyncio.sleep(0.05)
    raise SystemExit("the workers never became healthy")


async def ask(
    http: aiohttp.ClientSession, base: str, text: str, max_tokens: int, stream: bool
) -> tuple[str, float | None]:
    """Send one request. Returns its outcome and the seconds until its first output."""
    payload = {
        "model": "sim",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": stream,
    }
    start = time.perf_counter()
    first = None
    tail = b""
    try:
        async with http.post(f"{base}/v1/chat/completions", json=payload) as r:
            async for chunk in r.content.iter_any():
                if first is None:
                    first = time.perf_counter() - start
                tail = (tail + chunk)[-4000:]
            if r.status != 200:
                return f"http_{r.status}", first
    except (aiohttp.ClientError, ConnectionError):
        return "cut_off", first
    # A 200 is not enough: check that the answer has its ending.
    ending = b"[DONE]" if stream else b'"finish_reason":"length"'
    return ("ok" if ending in tail.replace(b" ", b"") else "incomplete"), first


async def read_metric(http: aiohttp.ClientSession, base: str, name: str) -> dict[str, float]:
    """Values of one metric, summed by its `outcome` label if it has one."""
    async with http.get(f"{base}/metrics") as r:
        text = await r.text()
    values: dict[str, float] = {}
    for labels, value in re.findall(rf"^{re.escape(name)}\{{(.*)\}} (\S+)$", text, re.M):
        outcome = re.search(r'outcome="([^"]+)"', labels)
        key = outcome[1] if outcome else ""
        values[key] = values.get(key, 0) + float(value)
    return values


async def max_lag(http: aiohttp.ClientSession, ports: list[int]) -> float:
    """How far the simulators fell behind. If large, discard the run."""
    lags = [await read_metric(http, url(p), "sim:max_lag_seconds") for p in ports]
    return max(lag[""] for lag in lags)
