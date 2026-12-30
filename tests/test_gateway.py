import asyncio
import json
import socket
import subprocess
import sys
import threading
from collections import Counter
from contextlib import contextmanager

import httpx
import pytest
from aiohttp import web

from gateway.registry import Registry
from gateway.routing import RoundRobin
from gateway.server import Gateway
from helpers import body, metric, serve, wait_until

CHAT = "/v1/chat/completions"


@contextmanager
def serve_app(app: web.Application):
    """Run an aiohttp app in a thread, set up the way `main` does it."""
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app, handler_cancellation=True, access_log=None, shutdown_timeout=1)

    async def start() -> int:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        return runner.addresses[0][1]

    thread = threading.Thread(target=loop.run_forever)
    thread.start()
    try:
        port = asyncio.run_coroutine_threadsafe(start(), loop).result(10)
        yield f"http://127.0.0.1:{port}"
    finally:
        asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(10)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
        loop.close()


@contextmanager
def gateway(*urls, healthy: int | None = None):
    """Run a gateway and wait until `healthy` workers (default: all) are up."""
    gw = Gateway(Registry(str(u) for u in urls), RoundRobin())
    with serve_app(gw.app()) as url, httpx.Client(base_url=url, timeout=30) as client:
        target = len(gw.registry.workers) if healthy is None else healthy
        wait_until(lambda: sum(w.healthy for w in gw.registry.workers) == target, 10)
        yield client, gw


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def worker_process(*args):
    """A worker in its own process, so a test can kill it."""
    port = free_port()
    cmd = [sys.executable, "-m", "simworker", "--model", "sim", "--port", str(port), *args]
    process = subprocess.Popen(cmd)
    try:
        yield f"http://127.0.0.1:{port}", process
    finally:
        process.kill()
        process.wait()


def broken_worker(calls: list, before: bytes = b"") -> web.Application:
    """Looks healthy, but sends `before` and then hangs up on every chat request."""

    async def chat(request: web.Request):
        calls.append(1)
        await request.read()
        response = web.StreamResponse()
        await response.prepare(request)
        if before:
            await response.write(before)
            await asyncio.sleep(0.1)
        request.transport.close()
        return response

    async def models(_):
        return web.json_response({"data": [{"id": "sim"}]})

    async def health(_):
        return web.Response()

    app = web.Application()
    app.add_routes([web.post(CHAT, chat), web.get("/v1/models", models)])
    app.add_routes([web.get("/health", health)])
    return app


def test_requests_take_turns_and_answers_are_unchanged():
    with serve() as (a, _), serve() as (b, _), serve() as (c, _):
        with gateway(a.base_url, b.base_url, c.base_url) as (client, _):
            payload = body(max_tokens=5, ignore_eos=True)
            replies = [client.post(CHAT, json=payload) for _ in range(9)]
            seen = Counter(r.headers["x-worker"] for r in replies)
            assert sorted(seen.values()) == [3, 3, 3]
            direct = a.post(CHAT, json=payload).json()
            assert all(r.json()["choices"] == direct["choices"] for r in replies)


def test_each_model_goes_to_its_own_workers():
    with serve(model="llama") as (a, _), serve(model="qwen") as (b, _):
        with gateway(a.base_url, b.base_url) as (client, _):
            for model, worker in (("llama", a), ("qwen", b)) * 2:
                r = client.post(CHAT, json=body(max_tokens=1) | {"model": model})
                assert r.headers["x-worker"] == str(worker.base_url).rstrip("/")
            models = client.get("/v1/models").json()["data"]
            assert [m["id"] for m in models] == ["llama", "qwen"]
            assert client.post(CHAT, json=body() | {"model": "gpt"}).status_code == 404


def test_tokens_are_streamed_as_they_are_produced():
    with serve() as (a, worker), gateway(a.base_url) as (client, _):
        payload = body(max_tokens=100, ignore_eos=True, stream=True)
        with client.stream("POST", CHAT, json=payload) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            lines = r.iter_lines()
            next(lines)
            assert worker.engine.num_unfinished == 1  # first text arrived mid-generation
            events = [x for x in lines if x]
        assert events[-1] == "data: [DONE]"
        assert json.loads(events[-2][6:])["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("raw", [b"{oops", b"[]", b"{}", b'{"model": 3}'])
def test_bad_json_is_rejected(raw):
    with serve() as (a, _), gateway(a.base_url) as (client, _):
        assert client.post(CHAT, content=raw).status_code == 400


def test_worker_errors_are_passed_through():
    with serve() as (a, _), gateway(a.base_url) as (client, _):
        r = client.post(CHAT, json=body("x" * 2_000_000))  # also over aiohttp's 1 MB default
        assert r.status_code == 400
        assert "context length" in r.json()["error"]["message"]


def test_more_than_100_requests_at_once():
    with serve() as (a, worker), gateway(a.base_url) as (client, gw):

        async def flood():
            limits = httpx.Limits(max_connections=None)
            async with httpx.AsyncClient(
                base_url=client.base_url, limits=limits, timeout=60
            ) as c:
                jobs = [c.post(CHAT, json=body(str(i), max_tokens=60, ignore_eos=True))
                        for i in range(150)]  # fmt: skip
                task = asyncio.gather(*jobs)
                peak = 0
                while not task.done():
                    peak = max(peak, worker.engine.num_unfinished)
                    await asyncio.sleep(0.02)
                return peak, await task

        peak, replies = asyncio.run(flood())
        assert all(r.status_code == 200 for r in replies)
        assert peak > 120
        assert gw.registry.workers[0].in_flight == 0


@pytest.mark.parametrize("streaming", [True, False])
def test_client_hanging_up_stops_the_worker(streaming):
    with serve() as (a, worker), gateway(a.base_url) as (client, gw):
        payload = body(max_tokens=10_000, ignore_eos=True, stream=streaming)
        with pytest.raises(httpx.ReadTimeout):
            if streaming:
                with client.stream("POST", CHAT, json=payload) as r:
                    lines = r.iter_lines()
                    next(lines)
                    assert worker.engine.num_unfinished == 1
                    raise httpx.ReadTimeout("client gives up")
            client.post(CHAT, json=payload, timeout=0.3)
        wait_until(lambda: worker.engine.num_unfinished == 0)
        wait_until(lambda: gw.registry.workers[0].in_flight == 0)


def test_crash_retries_unstarted_requests_and_cuts_off_started_ones():
    # The doomed worker handles one request at a time, so the second one waits.
    with worker_process("--max-num-seqs", "1") as (doomed, process), serve() as (ok, _):
        with gateway(doomed) as (client, gw):
            started = client.build_request(
                "POST", CHAT, json=body(max_tokens=10_000, ignore_eos=True, stream=True)
            )
            r = client.send(started, stream=True)
            lines = r.iter_lines()
            next(lines)

            waiting = {}
            payload = body("second", max_tokens=5, ignore_eos=True, stream=True)
            thread = threading.Thread(
                target=lambda: waiting.update(reply=client.post(CHAT, json=payload))
            )
            thread.start()
            wait_until(lambda: gw.registry.workers[0].in_flight == 2)

            # Only now does a second worker join, so both went to the doomed one.
            spare = Registry([str(ok.base_url)]).workers[0]
            spare.healthy, spare.models = True, ("sim",)
            gw.registry.workers.append(spare)
            process.kill()

            with pytest.raises(httpx.HTTPError):
                for _ in lines:
                    pass
            thread.join(10)
            assert waiting["reply"].status_code == 200
            assert waiting["reply"].headers["x-worker"] == spare.url
            assert waiting["reply"].text.rstrip().endswith("[DONE]")


def test_dead_worker_is_skipped_and_returns_when_restarted():
    port = free_port()
    cmd = [sys.executable, "-m", "simworker", "--model", "sim", "--port", str(port)]
    process = subprocess.Popen(cmd)
    try:
        with serve() as (a, _), gateway(a.base_url, f"http://127.0.0.1:{port}") as (client, gw):
            flaky = gw.registry.workers[1]
            process.kill()
            process.wait()
            for _ in range(6):
                assert client.post(CHAT, json=body(max_tokens=1)).status_code == 200
            assert not flaky.healthy
            process = subprocess.Popen(cmd)
            wait_until(lambda: flaky.healthy, 15)
            replies = [client.post(CHAT, json=body(max_tokens=1)) for _ in range(4)]
            assert Counter(r.headers["x-worker"] for r in replies)[flaky.url] == 2
    finally:
        process.kill()
        process.wait()


def test_no_reachable_workers_gives_503():
    with gateway(f"http://127.0.0.1:{free_port()}", healthy=0) as (client, _):
        r = client.post(CHAT, json=body())
        assert r.status_code == 503
        assert r.headers["retry-after"] == "1"
        assert client.get("/health").status_code == 503


def test_request_that_kills_workers_is_tried_only_twice():
    calls = []
    with serve_app(broken_worker(calls)) as a, serve_app(broken_worker(calls)) as b:
        with serve_app(broken_worker(calls)) as c, gateway(a, b, c) as (client, _):
            assert client.post(CHAT, json=body()).status_code == 502
            assert len(calls) == 2


def test_answer_that_already_started_is_never_retried():
    calls = []
    with serve_app(broken_worker(calls, b"data: {}\n\n")) as a, serve() as (b, _):
        with gateway(a, b.base_url) as (client, gw):
            with pytest.raises(httpx.HTTPError):
                client.post(CHAT, json=body(stream=True))
            assert len(calls) == 1
            text = client.get("/metrics").text
            assert f'outcome="interrupted",worker="{a}"' in text
            assert gw.registry.workers[0].in_flight == 0


def test_metrics_show_worker_state():
    with serve() as (a, _), gateway(a.base_url) as (client, _):
        client.post(CHAT, json=body(max_tokens=1))
        assert metric(client, "gateway:worker_healthy") == 1
        assert metric(client, "gateway:in_flight") == 0
        assert metric(client, "gateway:requests_total") == 1
