import asyncio
import json
import subprocess
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager

import aiohttp
import httpx
import pytest
from aiohttp import web

from gateway.registry import Registry, Worker
from gateway.routing import POLICIES
from gateway.server import RUN_OPTIONS, Gateway
from helpers import CUT_OFF, body, give_up_on_full_answer, metric, serve, wait_until
from loadgen.fleet import free_ports

CHAT = "/v1/chat/completions"


@contextmanager
def serve_app(app: web.Application, loop: asyncio.AbstractEventLoop | None = None):
    """Run an aiohttp app in a thread, set up the way `main` does it."""
    loop = loop or asyncio.new_event_loop()
    runner = web.AppRunner(app, shutdown_timeout=1, **RUN_OPTIONS)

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
def gateway(*urls, healthy: int | None = None, policy: str = "round-robin"):
    """Run a gateway and wait until `healthy` workers (default: all) are up."""
    gw = Gateway(Registry(str(u) for u in urls), POLICIES[policy]())
    gw.test_loop = asyncio.new_event_loop()
    with serve_app(gw.app(), gw.test_loop) as url, httpx.Client(base_url=url, timeout=30) as client:
        target = len(gw.registry.workers) if healthy is None else healthy
        wait_until(lambda: sum(w.healthy for w in gw.registry.workers) == target, 10)
        yield client, gw


def add_worker(gw: Gateway, url) -> Worker:
    """Add a worker the way an autoscaler would, and wait until it is up."""

    async def add() -> Worker:
        return gw.registry.add(str(url))

    worker = asyncio.run_coroutine_threadsafe(add(), gw.test_loop).result(5)
    wait_until(lambda: worker.healthy, 5)
    return worker


def hang(worker) -> None:
    """Stop a simulated worker's engine but leave its connections open."""
    task = worker._task
    task.get_loop().call_soon_threadsafe(task.cancel)


@contextmanager
def worker_process(*args):
    """A worker in its own process, so a test can kill it."""
    (port,) = free_ports(1)
    cmd = [sys.executable, "-m", "simworker", "--model", "sim", "--port", str(port), *args]
    process = subprocess.Popen(cmd)
    try:
        yield f"http://127.0.0.1:{port}", process
    finally:
        process.kill()
        process.wait()


def attempts(client: httpx.Client, worker: Worker, outcome: str) -> float:
    """How many requests the gateway sent to a worker that ended this way."""
    start = f'gateway:requests_total{{outcome="{outcome}",worker="{worker.url}"}} '
    lines = client.get("/metrics").text.splitlines()
    return sum(float(x.removeprefix(start)) for x in lines if x.startswith(start))


def broken_worker(calls: list, before: bytes = b"", status: int | None = None) -> web.Application:
    """Looks healthy, but on chat requests answers `status`, or sends `before` and hangs up."""

    async def chat(request: web.Request):
        calls.append(1)
        await request.read()
        if status:
            return web.json_response({"error": {"code": status}}, status=status)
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
        if streaming:
            with client.stream("POST", CHAT, json=payload) as r:
                lines = r.iter_lines()  # httpx hangs up if this is garbage collected
                next(lines)
                assert worker.engine.num_unfinished == 1
        else:
            give_up_on_full_answer(client, CHAT, payload, worker)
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
            spare = add_worker(gw, ok.base_url)
            process.kill()

            with pytest.raises(CUT_OFF):
                for _ in lines:
                    pass
            thread.join(10)
            assert waiting["reply"].status_code == 200
            assert waiting["reply"].headers["x-worker"] == spare.url
            assert waiting["reply"].text.rstrip().endswith("[DONE]")


def test_dead_worker_is_skipped_and_returns_when_restarted():
    (port,) = free_ports(1)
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
    with gateway(f"http://127.0.0.1:{free_ports(1)[0]}", healthy=0) as (client, _):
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
            with pytest.raises(CUT_OFF):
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


@pytest.mark.parametrize("started", [False, True])
def test_requests_on_a_hung_worker_are_not_stuck(started):
    with serve() as (a, stuck), serve() as (b, _), gateway(a.base_url) as (client, gw):
        payload = body(max_tokens=300, ignore_eos=True, stream=True)
        if started:
            with client.stream("POST", CHAT, json=payload) as r:
                lines = r.iter_lines()
                next(lines)
                hang(stuck)
                with pytest.raises(CUT_OFF):
                    for _ in lines:
                        pass
        else:
            hang(stuck)
            result = {}
            thread = threading.Thread(target=lambda: result.update(r=client.post(CHAT, json=payload)))
            thread.start()
            wait_until(lambda: gw.registry.workers[0].in_flight == 1)
            spare = add_worker(gw, b.base_url)
            thread.join(15)
            assert result["r"].headers["x-worker"] == spare.url
            assert result["r"].text.rstrip().endswith("[DONE]")
        assert gw.registry.workers[0].in_flight == 0


def test_full_worker_passes_requests_to_a_free_one():
    none = {"max_num_queued_reqs": 0}
    with serve(**none) as (full, _), serve(**none) as (full2, _), serve() as (free, _):
        with gateway(full.base_url, full2.base_url, free.base_url) as (client, _):
            replies = [client.post(CHAT, json=body(max_tokens=1)) for _ in range(4)]
            assert [r.status_code for r in replies] == [200] * 4
        with gateway(full.base_url) as (client, _):
            r = client.post(CHAT, json=body())
            assert r.status_code == 503
            assert r.json()["error"]["message"] == "Request queue is full."
            assert r.headers["retry-after"] == "1"


def test_worker_that_answers_with_errors_is_retried_elsewhere_but_only_once():
    calls = []
    with serve_app(broken_worker(calls, status=500)) as bad, serve() as (ok, _):
        with gateway(bad, ok.base_url) as (client, _):
            assert client.post(CHAT, json=body(max_tokens=1)).status_code == 200
        with serve_app(broken_worker(calls, status=500)) as bad2:
            with serve_app(broken_worker(calls, status=500)) as bad3:
                calls.clear()
                with gateway(bad, bad2, bad3) as (client, _):
                    assert client.post(CHAT, json=body()).status_code == 500
                    assert len(calls) == 2


def test_removed_worker_finishes_its_requests_but_gets_no_more():
    with serve() as (a, _), serve() as (b, _), gateway(a.base_url, b.base_url) as (client, gw):
        leaving, staying = gw.registry.workers
        payload = body(max_tokens=100, ignore_eos=True, stream=True)
        with client.stream("POST", CHAT, json=payload) as r:
            assert r.headers["x-worker"] == leaving.url
            lines = r.iter_lines()
            next(lines)
            gw.registry.remove(leaving)
            for _ in range(3):
                reply = client.post(CHAT, json=body(max_tokens=1))
                assert reply.headers["x-worker"] == staying.url
            assert [x for x in lines if x][-1] == "data: [DONE]"
        wait_until(lambda: len(gw.registry._checks) == 1, 5)  # no longer watched


def test_request_id_reaches_the_worker_and_the_client():
    with serve() as (a, _), gateway(a.base_url) as (client, _):
        r = client.post(CHAT, json=body(max_tokens=1), headers={"X-Request-Id": "abc-1"})
        assert r.headers["x-request-id"] == "abc-1"
        assert r.json()["id"] == "chatcmpl-abc-1"
        ids = {client.post(CHAT, json=body(max_tokens=1)).headers["x-request-id"] for _ in "12"}
        assert len(ids) == 2
        assert client.post(CHAT, content=b"{").headers["x-request-id"]


def test_clients_leaving_mid_answer_log_no_errors(caplog):
    with serve() as (a, worker), gateway(a.base_url) as (client, gw):
        payload = body(max_tokens=500, ignore_eos=True, stream=True)
        url = str(client.base_url).rstrip("/")

        async def leave_early() -> None:
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as http:

                async def one(i: int) -> None:
                    async with http.post(f"{url}{CHAT}", json=payload) as r:
                        await r.content.readany()
                        await asyncio.sleep(i * 0.003)

                await asyncio.gather(*(one(i) for i in range(100)))

        asyncio.run(leave_early())
        wait_until(lambda: worker.engine.num_unfinished == gw.registry.workers[0].in_flight == 0)
        assert attempts(client, gw.registry.workers[0], "cancelled") == 100
        assert not caplog.records


def test_prefix_policy_reuses_the_workers_cache():
    system = {"role": "system", "content": "Follow these rules. " * 200}
    with serve() as (a, _), serve() as (b, _), serve() as (c, _):
        with gateway(a.base_url, b.base_url, c.base_url, policy="prefix") as (client, _):
            messages = [system]
            seen = set()
            for turn in range(4):
                messages.append({"role": "user", "content": f"question {turn} " * 20})
                payload = body(max_tokens=20, ignore_eos=True) | {"messages": messages}
                r = client.post(CHAT, json=payload)
                seen.add(r.headers["x-worker"])
                usage = r.json()["usage"]
                if turn:
                    # Everything up to the end of the last answer, in full blocks.
                    assert usage["prompt_tokens_details"]["cached_tokens"] >= previous - 32
                previous = usage["total_tokens"]
                messages.append(r.json()["choices"][0]["message"])
    assert len(seen) == 1


@pytest.mark.parametrize("failure", ["cut", "status", "unreachable"])
def test_prefix_policy_does_not_go_back_to_a_worker_that_failed(failure):
    """Or every turn of the conversation would fail there first."""
    outcome = {"cut": "dropped", "status": "500", "unreachable": "unreachable"}[failure]
    app = broken_worker([], status=500 if failure == "status" else None)
    with serve() as (good, _), serve_app(app) as bad:
        with gateway(bad, good.base_url, policy="prefix") as (client, gw):
            broken = gw.registry.workers[0]
            if failure == "unreachable":
                broken.url = f"http://127.0.0.1:{free_ports(1)[0]}"
            for _ in range(3):
                r = client.post(CHAT, json=body("long prompt " * 100, max_tokens=2))
                assert r.status_code == 200
                assert r.headers["x-worker"] == str(good.base_url).rstrip("/")
            assert attempts(client, broken, outcome) == 1


def test_prefix_policy_leaves_a_worker_that_failed_during_an_answer():
    prompt = body("long prompt " * 100, max_tokens=2)
    with serve() as (good, _), serve_app(broken_worker([], before=b"data: ")) as bad:
        with gateway(bad, good.base_url, policy="prefix") as (client, _):
            with pytest.raises(CUT_OFF):
                client.post(CHAT, json=prompt)
            assert client.post(CHAT, json=prompt).status_code == 200


def test_a_full_worker_keeps_its_conversations():
    prompt = body("long prompt " * 100, max_tokens=2)
    with serve(max_num_queued_reqs=1) as (a, busy), serve() as (b, _):
        with gateway(a.base_url, b.base_url, policy="prefix") as (client, gw):
            first = gw.registry.workers[0]
            assert client.post(CHAT, json=prompt).headers["x-worker"] == first.url
            busy.max_num_queued_reqs = 0
            assert client.post(CHAT, json=prompt).headers["x-worker"] != first.url
            assert busy.rejections == 1
            assert gw.policy._sent[first]


def test_a_prompt_a_full_worker_refused_is_not_expected_in_its_cache():
    prompt = body("long prompt " * 100, max_tokens=2)
    with serve(max_num_queued_reqs=0) as (a, full), serve() as (b, _):
        with gateway(a.base_url, b.base_url, policy="prefix") as (client, gw):
            assert client.post(CHAT, json=prompt).headers["x-worker"] == gw.registry.workers[1].url
            full.max_num_queued_reqs = None
            later = [client.post(CHAT, json=prompt).headers["x-worker"] for _ in range(4)]
            assert full.rejections == 1
            assert set(later) == {gw.registry.workers[1].url}


@pytest.mark.parametrize("stream", [True, False])
def test_unread_tokens_are_counted_until_the_first_output(stream):
    prompt = body("x" * 40_000, max_tokens=60, ignore_eos=True, stream=stream)
    with serve() as (a, _), gateway(a.base_url, policy="balanced") as (client, gw):
        (worker,) = gw.registry.workers
        assert worker.unread_tokens == 0
        seen = []
        thread = threading.Thread(target=client.post, args=(CHAT,), kwargs={"json": prompt})
        thread.start()
        wait_until(lambda: worker.in_flight == 1)
        while thread.is_alive():
            seen.append((worker.in_flight, round(worker.unread_tokens, -3)))
            time.sleep(0.005)
        assert (1, 10_000) in seen
        # A full answer arrives all at once, so nothing shows when reading ends.
        # The request is then still open for a moment, which a sample can catch.
        read_but_open = seen.count((1, 0)) / len(seen)
        assert read_but_open > 0.2 if stream else read_but_open < 0.1
        wait_until(lambda: worker.in_flight == worker.unread_tokens == 0)


@pytest.mark.parametrize("failure", ["cut", "status", "full", "unreachable", "client leaves"])
def test_no_unread_tokens_are_left_behind(failure):
    """Or the worker would look busy forever."""
    with serve(max_num_queued_reqs=0 if failure == "full" else None) as (a, sim):
        status = 500 if failure == "status" else None
        with serve_app(broken_worker([], status=status)) as bad:
            url = bad if failure in ("cut", "status", "unreachable") else a.base_url
            with gateway(url, policy="balanced") as (client, gw):
                (worker,) = gw.registry.workers
                routes = []
                choose = gw.policy.choose
                gw.policy.choose = lambda *args: routes.append(choose(*args)) or routes[-1]
                if failure == "unreachable":
                    worker.url = f"http://127.0.0.1:{free_ports(1)[0]}"
                if failure == "client leaves":
                    hang(sim)
                    with pytest.raises(httpx.ReadTimeout):
                        client.post(CHAT, json=body("x" * 4000), timeout=0.3)
                else:
                    assert client.post(CHAT, json=body("x" * 4000)).status_code >= 500
                assert routes[0].new_tokens > 900
                wait_until(lambda: worker.in_flight == 0)
                assert worker.unread_tokens == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_a_worker_that_keeps_failing_is_paused_until_it_works_again(policy):
    with serve() as (a, sim), serve() as (b, _), serve() as (c, _):
        sim.broken = True
        with gateway(a.base_url, b.base_url, c.base_url, policy=policy) as (client, gw):
            broken, now = gw.registry.workers[0], [1000.0]
            gw.pausing._clock = lambda: now[0]

            def ask(n: int) -> None:
                for i in range(n):
                    assert client.post(CHAT, json=body(f"{i}", max_tokens=1)).status_code == 200

            ask(30)
            assert attempts(client, broken, "500") == 3
            assert broken.healthy
            assert client.get("/workers").json()[0]["paused"] is True
            assert metric(client, "gateway:worker_paused") == 1

            now[0] += 5
            ask(10)
            assert attempts(client, broken, "500") == 4  # the trial
            sim.broken = False
            now[0] += 10
            ask(10)
            assert attempts(client, broken, "200") > 1
            assert metric(client, "gateway:worker_paused") == 0


def pause(gw: Gateway, worker: Worker) -> None:
    for _ in range(3):
        gw.pausing.closed(worker, gw.pausing.opened(worker), "500")
    assert worker.paused


def test_a_paused_worker_is_the_last_resort():
    with serve() as (a, _), serve_app(broken_worker([], status=500)) as bad:
        with gateway(a.base_url, bad) as (client, gw):
            paused, failing = gw.registry.workers
            pause(gw, paused)
            r = client.post(CHAT, json=body(max_tokens=1))
            assert attempts(client, failing, "500") == 1
            assert r.status_code == 200
            assert r.headers["x-worker"] == paused.url
            assert not paused.paused


def test_a_paused_worker_is_not_used_because_the_others_are_full():
    with serve() as (a, sim), serve(max_num_queued_reqs=0) as (b, full):
        sim.broken = True
        with gateway(a.base_url, b.base_url) as (client, gw):
            pause(gw, gw.registry.workers[0])
            r = client.post(CHAT, json=body(max_tokens=1))
            assert full.rejections == 1
            assert r.status_code == 503
            assert r.headers["retry-after"] == "1"
            assert attempts(client, gw.registry.workers[0], "500") == 0


def test_a_restarted_worker_is_no_longer_paused():
    with serve() as (a, _), serve() as (b, _), gateway(a.base_url, b.base_url) as (_, gw):
        worker = gw.registry.workers[0]
        pause(gw, worker)
        gw.registry.mark_down(worker, "test")
        wait_until(lambda: worker.healthy, 5)
        assert not worker.paused and worker.failures == 0
