import random

import pytest

from simworker.engine import Engine, EngineConfig, Request
from simworker.tokens import encode_chat


def make_engine(**overrides) -> Engine:
    return Engine(EngineConfig(**overrides))


def run(engine: Engine, max_steps: int = 100_000) -> float:
    """Step until idle and return the simulated time taken."""
    elapsed = 0.0
    for _ in range(max_steps):
        if not engine.num_unfinished:
            return elapsed
        elapsed += engine.step().duration_s
    raise AssertionError("engine never finished")


def prompt(n: int, seed: int = 0) -> list[int]:
    return [random.Random(seed).getrandbits(32) ^ i for i in range(n)]


def request(tokens: list[int], max_tokens: int = 8) -> Request:
    return Request(tokens, max_tokens, ignore_eos=True)


def test_repeated_prompt_reuses_all_but_the_last_block():
    engine = make_engine()
    first, second = request(prompt(160)), request(prompt(160))
    engine.add(first)
    run(engine)
    engine.add(second)
    run(engine)
    assert first.num_cached_tokens == 0
    assert second.num_cached_tokens == 144  # the final block is recomputed
    assert second.tokens == first.tokens


def test_only_the_shared_prefix_is_reused():
    engine = make_engine()
    system = prompt(320)
    a, b = request(system + prompt(50, 1)), request(system + prompt(50, 2))
    engine.add(a)
    run(engine)
    engine.add(b)
    run(engine)
    assert b.num_cached_tokens == 320


def test_same_text_after_a_different_start_is_not_reused():
    engine = make_engine()
    shared = prompt(160)
    engine.add(request(prompt(16, 1) + shared))
    run(engine)
    other = request(prompt(16, 2) + shared)
    engine.add(other)
    run(engine)
    assert other.num_cached_tokens == 0


def test_next_chat_turn_reuses_the_previous_answer():
    engine = make_engine()
    history = [("system", "x" * 400), ("user", "hello there")]
    first = Request(encode_chat(history), 64, ignore_eos=True)
    engine.add(first)
    answer = ""
    while engine.num_unfinished:
        answer += "".join(o.text for o in engine.step().outputs)
    history += [("assistant", answer), ("user", "and then?")]
    second = Request(encode_chat(history), 8)
    engine.add(second)
    run(engine)
    assert second.num_cached_tokens > len(first.prompt)


def test_prefix_caching_can_be_disabled():
    engine = make_engine(enable_prefix_caching=False)
    for _ in range(2):
        engine.add(request(prompt(160)))
        run(engine)
    assert engine.prefix_hits == engine.prefix_queries == 0


def test_least_recently_used_prefix_is_evicted():
    engine = make_engine(num_blocks=24, max_model_len=384)
    for seed in (1, 2, 1, 3):  # 1 is used again, so 2 is the oldest when 3 arrives
        engine.add(request(prompt(160, seed), 1))
        run(engine)
    again_1 = request(prompt(160, 1), 1)
    engine.add(again_1)
    run(engine)
    again_2 = request(prompt(160, 2), 1)
    engine.add(again_2)
    run(engine)
    assert again_1.num_cached_tokens == 144
    assert again_2.num_cached_tokens < 144


def test_long_prompt_is_split_while_running_requests_keep_generating():
    engine = make_engine()
    chat = request(prompt(16, 1), 100)
    engine.add(chat)
    engine.step()
    engine.add(request(prompt(5000, 2), 1))
    prefill = []
    for _ in range(3):
        before = chat.num_output
        prefill.append(engine.step().prefill_tokens)
        assert chat.num_output == before + 1
    assert prefill == [2047, 2047, 906]


def test_batching_beats_running_one_at_a_time():
    together, alone = make_engine(), make_engine()
    for seed in range(32):
        together.add(request(prompt(64, seed), 64))
    batched = run(together)
    sequential = 0.0
    for seed in range(32):
        alone.add(request(prompt(64, seed), 64))
        sequential += run(alone)
    assert sequential > 10 * batched


def test_running_out_of_memory_preempts_and_still_finishes():
    engine = make_engine(num_blocks=64, max_model_len=1024)
    reqs = [request(prompt(200, seed), 300) for seed in range(4)]
    for r in reqs:
        engine.add(r)
    run(engine)
    assert engine.preemptions > 0
    assert reqs[0].num_preemptions == 0  # the oldest request is protected
    assert all(r.num_output == 300 for r in reqs)

    # Being preempted must not change the answer.
    calm = make_engine()
    expected = request(prompt(200, 3), 300)
    calm.add(expected)
    run(calm)
    assert reqs[3].tokens == expected.tokens


def test_kv_cache_must_hold_one_full_request():
    with pytest.raises(ValueError):
        EngineConfig(num_blocks=10, max_model_len=1024)


def test_average_output_length_matches_the_setting():
    engine = make_engine(mean_output_tokens=100)
    reqs = [Request(prompt(20, seed), 5000) for seed in range(1000)]
    for r in reqs:
        engine.add(r)
    run(engine)
    assert 85 < sum(r.num_output for r in reqs) / len(reqs) < 115


@pytest.mark.parametrize("seed", range(20))
def test_random_load_never_corrupts_memory(seed):
    rng = random.Random(seed)
    engine = make_engine(num_blocks=80, max_model_len=1024, max_num_batched_tokens=256)
    pool, live = engine.pool, []
    for _ in range(1500):
        if rng.random() < 0.2:
            shared = prompt(rng.choice([0, 64, 160]), rng.randrange(3))
            r = request(shared + prompt(rng.randint(1, 200), rng.random()), rng.randint(1, 200))
            engine.add(r)
            live.append(r)
        if live and rng.random() < 0.03:
            engine.abort(live.pop(rng.randrange(len(live))))
        engine.step()

        refs = [0] * pool.num_blocks
        for r in engine.running:
            for b in r.blocks:
                refs[b] += 1
        assert refs == pool._refs
        assert set(pool._free) == {b for b, n in enumerate(refs) if n == 0}
        assert all(pool._hash_of[b] == h for h, b in pool._cached.items())
    run(engine)
    assert pool.num_free == pool.num_blocks
