"""Shared by the test files."""

import threading
import time
from contextlib import contextmanager

import httpx
import uvicorn

from simworker.engine import EngineConfig
from simworker.server import Worker, create_app

# The connection was cut. Expecting httpx.HTTPError instead would also accept a
# timeout, so a test for cut connections would pass when they hang.
CUT_OFF = (httpx.RemoteProtocolError, httpx.ReadError)


@contextmanager
def serve(
    startup_delay_s: float = 0.0,
    max_num_queued_reqs: int | None = None,
    model: str = "sim",
    **config,
):
    """Run a real worker on a free port."""
    worker = Worker(model, EngineConfig(**config), max_num_queued_reqs)
    server = uvicorn.Server(
        uvicorn.Config(create_app(worker, startup_delay_s), port=0, log_level="warning")
    )
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive()
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            yield client, worker
    finally:
        server.should_exit = True
        thread.join(10)


def body(content: str = "hello", **extra) -> dict:
    return {"model": "sim", "messages": [{"role": "user", "content": content}], **extra}


def metric(client: httpx.Client, name: str) -> float:
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name} is not exported")


def wait_until(condition, timeout: float = 3.0) -> None:
    end = time.time() + timeout
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.02)
