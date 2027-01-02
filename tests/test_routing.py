import gc
import time
from collections import Counter

import pytest

from gateway.registry import Worker
from gateway.routing import (
    CHUNK_CHARS,
    MEDIA_TOKENS,
    OPEN_REQUEST_TOKENS,
    POLICIES,
    CacheAware,
    no_load,
    own_work,
    read_prompt,
)
from loadgen.workload import SCENARIOS, make_sessions
from virtual import play

SYSTEM = {"role": "system", "content": "Follow these rules. " * 100}


def workers(n: int) -> list[Worker]:
    return [Worker(f"http://w{i}") for i in range(n)]


def request(*messages: dict | str, **extra) -> dict:
    messages = [{"role": "user", "content": m} if isinstance(m, str) else m for m in messages]
    return {"model": "sim", "messages": messages, **extra}


def hashes(r: dict, *limit: int) -> list[int]:
    return read_prompt(r, *limit)[0]


def tokens(r: dict) -> int:
    return read_prompt(r)[1]


def shared(a: dict, b: dict) -> int:
    """How many leading chunks two requests have in common."""
    pairs = zip(hashes(a), hashes(b), strict=False)
    return next((i for i, (x, y) in enumerate(pairs) if x != y), len(hashes(a)))


def test_a_conversation_stays_on_its_worker():
    policy, fleet = POLICIES["prefix"](), workers(4)
    history = [SYSTEM | {"content": f"{i} {SYSTEM['content']}"} for i in range(8)]
    first = [policy.choose(request(h, "hi"), fleet).worker for h in history]
    assert set(Counter(first).values()) == {2}  # new conversations are spread evenly
    for h, worker in zip(history, first, strict=True):
        answer = {"role": "assistant", "content": "hello " * 100}
        assert policy.choose(request(h, "hi", answer, "more"), fleet).worker is worker


def test_the_longest_match_wins():
    policy, fleet = POLICIES["prefix"](), workers(3)
    a, b = "a" * 5000, "b" * 5000
    short = policy.choose(request(SYSTEM, a), fleet).worker
    others = [w for w in fleet if w is not short]
    long = policy.choose(request(SYSTEM, b), others).worker
    assert policy.choose(request(SYSTEM, b, "more"), fleet).worker is long
    assert policy.choose(request(SYSTEM, a, "more"), fleet).worker is short


def test_other_workers_are_used_when_the_best_one_is_not_offered():
    policy, fleet = POLICIES["prefix"](), workers(2)
    best = policy.choose(request(SYSTEM), fleet).worker
    (other,) = [w for w in fleet if w is not best]
    assert policy.choose(request(SYSTEM), [other]).worker is other


def test_hashes_cover_everything_before_them():
    base = request(SYSTEM, "x" * 3000)
    assert shared(base, request(SYSTEM, "x" * 3000, "more")) >= len(hashes(base)) - 1
    assert 0 < shared(base, request(SYSTEM, "y" * 3000)) < len(hashes(base))
    changed = request(SYSTEM | {"content": "X" + SYSTEM["content"][1:]}, "x" * 3000)
    assert not set(hashes(base)) & set(hashes(changed))


@pytest.mark.parametrize(
    "extra", [{"model": "other"}, {"cache_salt": "tenant-b"}, {"tools": [{"type": "function"}]}]
)
def test_requests_that_cannot_share_a_cache_do_not_match(extra):
    assert shared(request(SYSTEM), request(SYSTEM) | extra) == 0


def test_settings_that_do_not_change_the_prompt_are_ignored():
    assert hashes(request(SYSTEM)) == hashes(request(SYSTEM, temperature=0, seed=1))


@pytest.mark.parametrize(
    "messages",
    [None, "text", 5, [], [None], [{"content": None}], [{"content": "\ud800" * 999}], 1e999],
)
def test_malformed_requests_are_left_for_the_worker_to_reject(messages):
    fleet = workers(2)
    route = POLICIES["balanced"]().choose({"model": "sim", "messages": messages}, fleet)
    assert route.worker in fleet


def test_the_oldest_prompts_and_their_ends_are_forgotten_first():
    policy, (worker,) = CacheAware(no_load, chunks_per_worker=10), workers(1)

    def remembered(r: dict) -> int:
        return policy._match(worker, hashes(r))

    old, new = request("a" * CHUNK_CHARS * 6), request("b" * CHUNK_CHARS * 6)
    policy.choose(old, [worker])
    policy.choose(new, [worker])
    assert remembered(new) == 6
    assert remembered(old) == 4
    policy.choose(request("c" * CHUNK_CHARS * 50), [worker])  # longer than the memory
    assert len(policy._sent[worker]) == 10


def test_a_huge_request_does_not_block_the_gateway():
    """Everything else waits while a worker is being chosen."""
    policy, fleet = POLICIES["balanced"](), workers(8)
    huge = request("x" * 60_000_000)
    start = time.perf_counter()
    policy.choose(huge, fleet)
    assert time.perf_counter() - start < 0.05
    assert hashes(huge, 10) == hashes(huge)[:10]


def test_deeply_nested_requests_are_accepted():
    content = "x" * 1000
    for _ in range(100_000):
        content = [content]
    assert len(hashes(request(SYSTEM, content))) > len(hashes(request(SYSTEM)))


def test_failed_and_removed_workers_are_forgotten():
    policy, fleet = POLICIES["prefix"](), workers(3)
    worker = policy.choose(request(SYSTEM), fleet).worker
    policy.forget(worker)
    policy.forget(worker)  # several requests can fail together
    assert policy.choose(request(SYSTEM), fleet).worker is not worker
    assert len(policy._sent) == 1
    del worker, fleet
    gc.collect()
    assert len(policy._sent) == 0


def test_length_is_estimated_from_all_the_text():
    text = request("x" * 40_000)
    assert tokens(text) == pytest.approx(10_000, rel=0.01)
    assert tokens(request("x" * 4_000_000)) == pytest.approx(1_000_000, rel=0.01)
    as_parts = request({"role": "user", "content": [{"type": "text", "text": "x" * 40_000}]})
    assert tokens(as_parts) == pytest.approx(10_000, rel=0.01)


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 2_000_000}},
        {"type": "input_audio", "input_audio": {"data": "A" * 2_000_000, "format": "wav"}},
    ],
)
def test_media_counts_as_a_fixed_amount(part):
    """Its raw data looks like a huge amount of text."""
    with_media = request({"role": "user", "content": [part, {"type": "text", "text": "Hm?"}]})
    assert MEDIA_TOKENS <= tokens(with_media) < MEDIA_TOKENS + 50
    other = {"type": part["type"], "other": "B" * 2_000}
    assert shared(with_media, request({"role": "user", "content": [other]})) == 0


def test_only_text_that_is_not_cached_counts_as_work():
    policy, (worker,) = POLICIES["balanced"](), workers(1)
    first = policy.choose(request(SYSTEM, "x" * 8000), [worker])
    assert first.new_tokens == tokens(request(SYSTEM, "x" * 8000))
    second = policy.choose(request(SYSTEM, "x" * 8000, "y" * 4000), [worker])
    assert 1000 <= second.new_tokens < 1000 + 2 * CHUNK_CHARS / 4 + 20


def test_long_requests_count_for_more_than_short_ones():
    policy, (a, b) = POLICIES["balanced"](), workers(2)
    a.in_flight, a.unread_tokens = 1, 10_000  # one long document
    b.in_flight, b.unread_tokens = 3, 150  # three short questions
    assert policy.choose(request("hi"), [a, b]).worker is b


def test_a_warm_cache_is_used_until_waiting_costs_more_than_it_saves():
    policy, (warm, cold) = POLICIES["balanced"](), workers(2)
    prompt = request("x" * 12_000)  # 3,000 tokens
    policy.choose(prompt, [warm])
    warm.unread_tokens = 2500
    assert policy.choose(prompt, [warm, cold]).worker is warm
    warm.unread_tokens = 3500
    assert policy.choose(prompt, [warm, cold]).worker is cold
    # Now both have it, so the less busy one gets it.
    assert policy.choose(prompt, [warm, cold]).worker is cold


def test_open_requests_count_after_their_prompt_is_read():
    (worker,) = workers(1)
    worker.in_flight = 2
    assert own_work(worker) == 2 * OPEN_REQUEST_TOKENS


def test_a_refused_prompt_is_forgotten_but_earlier_ones_are_not():
    policy, (a, b) = POLICIES["prefix"](), workers(2)
    policy.choose(request(SYSTEM), [a])
    longer = request(SYSTEM, "x" * 5000)
    policy.refused(policy.choose(longer, [a]))
    assert policy.choose(longer, [b]).worker is b
    assert {policy.choose(longer, [a, b]).worker for _ in range(4)} == {b}
    assert policy.choose(request(SYSTEM), [a]).new_tokens < 100


@pytest.mark.parametrize("scenario", ["same-prompt", "mixed"])
def test_balanced_routing_avoids_overload(scenario):
    sessions = make_sessions(SCENARIOS[scenario], 20, 1)
    p50, p95, _ = play(POLICIES["balanced"](), sessions, 20)
    for other in ("round-robin", "prefix"):
        other_p50, other_p95, _ = play(POLICIES[other](), sessions, 20)
        assert p50 < other_p50 and p95 < other_p95, other


def test_balanced_routing_still_reuses_caches():
    sessions = make_sessions(SCENARIOS["agents"], 20, 1)
    _, _, hits = play(POLICIES["balanced"](), sessions, 20)
    _, _, most = play(POLICIES["prefix"](), sessions, 20)
    assert most > 0.8
    assert hits > most - 0.05
