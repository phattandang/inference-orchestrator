import gc
import time
from collections import Counter

import pytest

from gateway.registry import Worker
from gateway.routing import CHUNK_CHARS, PrefixMatch, chunk_hashes

SYSTEM = {"role": "system", "content": "Follow these rules. " * 100}


def workers(n: int) -> list[Worker]:
    return [Worker(f"http://w{i}") for i in range(n)]


def request(*messages: dict | str, **extra) -> dict:
    messages = [{"role": "user", "content": m} if isinstance(m, str) else m for m in messages]
    return {"model": "sim", "messages": messages, **extra}


def shared(a: dict, b: dict) -> int:
    """How many leading chunks two requests have in common."""
    pairs = zip(chunk_hashes(a), chunk_hashes(b), strict=False)
    return next((i for i, (x, y) in enumerate(pairs) if x != y), len(chunk_hashes(a)))


def test_a_conversation_stays_on_its_worker():
    policy, fleet = PrefixMatch(), workers(4)
    history = [SYSTEM | {"content": f"{i} {SYSTEM['content']}"} for i in range(8)]
    first = [policy.choose(request(h, "hi"), fleet) for h in history]
    assert set(Counter(first).values()) == {2}  # new conversations are spread evenly
    for h, worker in zip(history, first, strict=True):
        answer = {"role": "assistant", "content": "hello " * 100}
        assert policy.choose(request(h, "hi", answer, "more"), fleet) is worker


def test_the_longest_match_wins():
    policy, fleet = PrefixMatch(), workers(3)
    a, b = "a" * 5000, "b" * 5000
    short = policy.choose(request(SYSTEM, a), fleet)
    others = [w for w in fleet if w is not short]
    long = policy.choose(request(SYSTEM, b), others)
    assert policy.choose(request(SYSTEM, b, "more"), fleet) is long
    assert policy.choose(request(SYSTEM, a, "more"), fleet) is short


def test_other_workers_are_used_when_the_best_one_is_not_offered():
    policy, fleet = PrefixMatch(), workers(2)
    best = policy.choose(request(SYSTEM), fleet)
    (other,) = [w for w in fleet if w is not best]
    assert policy.choose(request(SYSTEM), [other]) is other


def test_hashes_cover_everything_before_them():
    base = request(SYSTEM, "x" * 3000)
    assert shared(base, request(SYSTEM, "x" * 3000, "more")) >= len(chunk_hashes(base)) - 1
    assert 0 < shared(base, request(SYSTEM, "y" * 3000)) < len(chunk_hashes(base))
    changed = request(SYSTEM | {"content": "X" + SYSTEM["content"][1:]}, "x" * 3000)
    assert not set(chunk_hashes(base)) & set(chunk_hashes(changed))


@pytest.mark.parametrize(
    "extra", [{"model": "other"}, {"cache_salt": "tenant-b"}, {"tools": [{"type": "function"}]}]
)
def test_requests_that_cannot_share_a_cache_do_not_match(extra):
    assert shared(request(SYSTEM), request(SYSTEM) | extra) == 0


def test_settings_that_do_not_change_the_prompt_are_ignored():
    assert chunk_hashes(request(SYSTEM)) == chunk_hashes(request(SYSTEM, temperature=0, seed=1))


@pytest.mark.parametrize(
    "messages",
    [None, "text", 5, [], [None], [{"content": None}], [{"content": "\ud800" * 999}], 1e999],
)
def test_malformed_requests_are_left_for_the_worker_to_reject(messages):
    fleet = workers(2)
    assert PrefixMatch().choose({"model": "sim", "messages": messages}, fleet) in fleet


def test_the_oldest_prompts_and_their_ends_are_forgotten_first():
    policy, (worker,) = PrefixMatch(chunks_per_worker=10), workers(1)

    def remembered(r: dict) -> int:
        return policy._match(worker, chunk_hashes(r))

    old, new = request("a" * CHUNK_CHARS * 6), request("b" * CHUNK_CHARS * 6)
    policy.choose(old, [worker])
    policy.choose(new, [worker])
    assert remembered(new) == 6
    assert remembered(old) == 4
    policy.choose(request("c" * CHUNK_CHARS * 50), [worker])  # longer than the memory
    assert len(policy._sent[worker]) == 10


def test_a_huge_request_does_not_block_the_gateway():
    """Everything else waits while a worker is being chosen."""
    policy, fleet = PrefixMatch(), workers(8)
    huge = request("x" * 60_000_000)
    start = time.perf_counter()
    policy.choose(huge, fleet)
    assert time.perf_counter() - start < 0.05
    assert chunk_hashes(huge, limit=10) == chunk_hashes(huge)[:10]


def test_deeply_nested_requests_are_accepted():
    content = "x" * 1000
    for _ in range(100_000):
        content = [content]
    assert len(chunk_hashes(request(SYSTEM, content))) > len(chunk_hashes(request(SYSTEM)))


def test_failed_and_removed_workers_are_forgotten():
    policy, fleet = PrefixMatch(), workers(3)
    worker = policy.choose(request(SYSTEM), fleet)
    policy.forget(worker)
    policy.forget(worker)  # several requests can fail together
    assert policy.choose(request(SYSTEM), fleet) is not worker
    assert len(policy._sent) == 1
    del worker, fleet
    gc.collect()
    assert len(policy._sent) == 0
