"""Starts simulated workers and a gateway on this computer, for benchmarks."""

import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from gateway.routing import DEFAULT_POLICY


class Program:
    """One of this project's programs. Keeps its messages, to explain a failure."""

    def __init__(self, *command: str):
        self.command = " ".join(command)
        self._log = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            [sys.executable, "-m", *command], stdout=self._log, stderr=self._log
        )

    @property
    def running(self) -> bool:
        return self._process.poll() is None

    def kill(self) -> None:
        self._process.kill()
        self._process.wait()

    def last_messages(self) -> str:
        """Only for a program that has ended: reading would disturb its writing."""
        size = self._log.seek(0, 2)
        self._log.seek(max(size - 2000, 0))
        return self._log.read().decode(errors="replace").strip()


def failure(problem: str, programs: Iterable[Program]) -> RuntimeError:
    """Stops the programs. Returns an error that includes what they said."""
    lines = [problem]
    for p in programs:
        ended = "" if p.running else " (it had already stopped)"
        p.kill()
        if messages := p.last_messages():
            lines.append(f"--- {p.command}{ended}\n{messages}")
    return RuntimeError("\n".join(lines))


def free_ports(n: int) -> list[int]:
    # Hold all sockets open together, or the same port could come up twice.
    sockets = [socket.socket() for _ in range(n)]
    try:
        for s in sockets:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in sockets]
    finally:
        for s in sockets:
            s.close()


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
    num_workers: int, policy: str = DEFAULT_POLICY, broken: int = 0, timeout_s: float = 60
) -> Iterator[Fleet]:
    ports = free_ports(num_workers + 1)
    urls = [f"http://127.0.0.1:{p}" for p in ports]
    fleet = Fleet(urls[0], urls[1:])
    # The first `broken` workers look healthy but fail every request.
    commands = [["simworker", "--port", str(p)] for p in ports[1:]]
    for command in commands[:broken]:
        command.append("--broken")
    commands.append(["gateway", "--port", str(ports[0]), "--policy", policy])
    for worker in fleet.workers:
        commands[-1] += ["--worker", worker]
    programs: list[Program] = []
    try:
        for command in commands:
            programs.append(Program(*command))
        deadline = time.monotonic() + timeout_s
        while not _all_healthy(fleet):
            if time.monotonic() > deadline or not all(p.running for p in programs):
                raise failure("The local fleet failed to start.", programs)
            time.sleep(0.2)
        yield fleet
        if not all(p.running for p in programs):
            raise failure("Part of the local fleet stopped during the benchmark.", programs)
    finally:
        for p in programs:
            p.kill()


def _all_healthy(fleet: Fleet) -> bool:
    try:
        return all(w["healthy"] for w in json.loads(_get(f"{fleet.url}/workers")))
    except OSError:
        return False


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read().decode()
