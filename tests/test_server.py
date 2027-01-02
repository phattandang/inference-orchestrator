import json
import threading
import time

import httpx
import pytest

from helpers import CUT_OFF, body, give_up_on_full_answer, metric, serve, wait_until

CHAT = "/v1/chat/completions"


@pytest.fixture(scope="module")
def client():
    with serve() as (c, _):
        yield c


def stream(client: httpx.Client, payload: dict) -> list[dict]:
    with client.stream("POST", CHAT, json=payload | {"stream": True}) as r:
        assert r.status_code == 200
        lines = [x.removeprefix("data: ") for x in r.iter_lines() if x]
    assert lines[-1] == "[DONE]"
    return [json.loads(x) for x in lines[:-1]]


def test_streamed_and_plain_answers_match(client):
    payload = body("tell me a story", max_tokens=20, ignore_eos=True)
    plain = client.post(CHAT, json=payload).json()
    chunks = stream(client, payload | {"stream_options": {"include_usage": True}})
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == plain["choices"][0]["message"]["content"]
    assert plain["usage"]["completion_tokens"] == 20
    assert chunks[-1]["usage"]["completion_tokens"] == 20
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"


def test_cached_tokens_are_reported(client):
    payload = body("a long shared prompt " * 100, max_tokens=1)
    client.post(CHAT, json=payload)
    hits = metric(client, "vllm:prefix_cache_hits_total")
    usage = client.post(CHAT, json=payload).json()["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    assert cached > 500
    assert metric(client, "vllm:prefix_cache_hits_total") == hits + cached


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (body() | {"model": "other"}, 404),
        (body("x" * 100_000), 400),
        (body(max_tokens=20_000), 400),
    ],
)
def test_bad_requests(client, payload, status):
    r = client.post(CHAT, json=payload)
    assert r.status_code == status
    assert r.json()["error"]["code"] == status


@pytest.mark.parametrize("streaming", [True, False])
def test_disconnecting_client_frees_the_gpu(streaming):
    with serve() as (client, worker):
        payload = body(max_tokens=10_000, ignore_eos=True, stream=streaming)
        if streaming:
            with client.stream("POST", CHAT, json=payload) as r:
                lines = r.iter_lines()  # httpx hangs up if this is garbage collected
                next(lines)
                assert metric(client, "vllm:num_requests_running") == 1
        else:
            give_up_on_full_answer(client, CHAT, payload, worker)
        wait_until(lambda: metric(client, "vllm:num_requests_running") == 0)
        assert worker.engine.pool.usage == 0


def test_full_queue_returns_503():
    with serve(max_num_queued_reqs=1) as (client, _):
        payload = body(max_tokens=10_000, ignore_eos=True, stream=True)
        with client.stream("POST", CHAT, json=payload) as r:
            lines = r.iter_lines()  # httpx hangs up if this is garbage collected
            next(lines)
            assert client.post(CHAT, json=body()).status_code == 503
        assert metric(client, "vllm:admission_rejections_total") == 1


def test_real_time_matches_the_cost_formula():
    with serve() as (client, worker):
        payload = body(max_tokens=200, ignore_eos=True)
        start = time.perf_counter()
        client.post(CHAT, json=payload)
        elapsed = time.perf_counter() - start
        c = worker.engine.config
        expected = 200 * (c.step_base_s + c.decode_s_per_seq)
        assert expected * 0.95 < elapsed < expected * 1.15


@pytest.mark.parametrize("streaming", [False, True])
def test_engine_crash_fails_open_requests_and_refuses_new_ones(streaming):
    def crash():
        raise RuntimeError("simulated engine bug")

    with serve() as (client, worker):
        payload = body(max_tokens=10_000, ignore_eos=True, stream=streaming)
        if streaming:
            with client.stream("POST", CHAT, json=payload) as r:
                lines = r.iter_lines()
                next(lines)
                worker.engine.step = crash
                with pytest.raises(CUT_OFF):
                    for _ in lines:
                        pass
        else:
            timer = threading.Timer(0.3, setattr, (worker.engine, "step", crash))
            timer.start()
            assert client.post(CHAT, json=payload, timeout=5).status_code == 500
        assert client.post(CHAT, json=body(), timeout=5).status_code == 500
        assert client.get("/health").status_code == 503
