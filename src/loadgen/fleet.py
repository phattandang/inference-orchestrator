"""Starts simulated workers and a gateway on this computer for one benchmark."""

import json
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class Fleet:
    url: str
    workers: list[str]

    def worker_metric(self, name: str) -> list[float]:
        """The value of one metric on every worker."""
        values = []
        for worker in self.workers:
            lines = _get(f"{worker}/metrics").splitlines()
            values += [float(x.rsplit(" ", 1)[1]) for x in lines if x.startswith(name + "{")]
        return values


@contextmanager
def local_fleet(
    num_workers: int, policy: str = "round-robin", timeout_s: float = 60
) -> Iterator[Fleet]:
    ports = _free_ports(num_workers + 1)
    urls = [f"http://127.0.0.1:{p}" for p in ports]
    fleet = Fleet(urls[0], urls[1:])
    commands = [["simworker", "--port", str(p)] for p in ports[1:]]
    commands.append(["gateway", "--port", str(ports[0]), "--policy", policy])
    for worker in fleet.workers:
        commands[-1] += ["--worker", worker]
    processes = []
    try:
        for command in commands:
            processes.append(
                subprocess.Popen([sys.executable, "-m", *command], stderr=subprocess.DEVNULL)
            )
        deadline = time.monotonic() + timeout_s
        while not _all_healthy(fleet):
            if any(p.poll() is not None for p in processes) or time.monotonic() > deadline:
                raise RuntimeError("the local fleet failed to start")
            time.sleep(0.2)
        yield fleet
    finally:
        for p in processes:
            p.terminate()
        for p in processes:
            p.wait()


def _all_healthy(fleet: Fleet) -> bool:
    try:
        return all(w["healthy"] for w in json.loads(_get(f"{fleet.url}/workers")))
    except OSError:
        return False


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read().decode()


def _free_ports(n: int) -> list[int]:
    # Hold all sockets open together, or the same port could come up twice.
    sockets = [socket.socket() for _ in range(n)]
    try:
        for s in sockets:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in sockets]
    finally:
        for s in sockets:
            s.close()
