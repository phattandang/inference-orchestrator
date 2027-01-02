import asyncio

import pytest

from helpers import metric, serve
from loadgen.fleet import local_fleet
from loadgen.report import best_cache_hit_rate, percentile, summarize
from loadgen.runner import Record, Run, play
from loadgen.workload import SCENARIOS, Session, Turn, make_sessions


def play_on(client, sessions, duration_s=60.0) -> Run:
    return asyncio.run(play(str(client.base_url).rstrip("/"), "sim", sessions, duration_s))


@pytest.mark.parametrize("name", SCENARIOS)
def test_same_seed_gives_same_traffic(name):
    scenario = SCENARIOS[name]
    assert make_sessions(scenario, 20, 1) == make_sessions(scenario, 20, 1)
    assert make_sessions(scenario, 20, 1) != make_sessions(scenario, 20, 2)


@pytest.mark.parametrize("name", [n for n, s in SCENARIOS.items() if s.also is None])
def test_traffic_matches_the_scenario(name):
    scenario = SCENARIOS[name]
    sessions = make_sessions(scenario, 300, 1)
    assert len(sessions) == pytest.approx(300 * scenario.sessions_per_s, rel=0.2)
    assert all(0 < s.start_s < 300 for s in sessions)
    assert len({s.system for s in sessions if s.system}) == scenario.tenants
    for s in sessions:
        assert scenario.turns[0] <= len(s.turns) <= scenario.turns[1]
        for t in s.turns:
            assert scenario.user_tokens[0] <= len(t.text) / 4 <= scenario.user_tokens[1]


def test_mixed_traffic_contains_both_kinds_in_order():
    mixed = SCENARIOS["mixed"]
    sessions = make_sessions(mixed, 300, 1)
    documents = [s for s in sessions if s.system is None]
    assert len(documents) == pytest.approx(300 * mixed.also.sessions_per_s, rel=0.2)
    assert len(sessions) - len(documents) == pytest.approx(300 * mixed.sessions_per_s, rel=0.2)
    assert sessions == sorted(sessions, key=lambda s: s.start_s)


def test_measured_times_match_the_cost_formula():
    with serve() as (client, worker):
        c = worker.engine.config
        run = play_on(client, [Session(0.1, None, [Turn("x" * 8000, 101, 0.0)])])
    (r,) = run.records
    assert r.ok and r.output_tokens == 101
    ttft = c.step_base_s + r.prompt_tokens * c.prefill_s_per_token
    assert ttft < r.ttft_s < ttft + 0.1
    decode = 100 * (c.step_base_s + c.decode_s_per_seq)
    assert r.latency_s - r.ttft_s == pytest.approx(decode, rel=0.1)


def test_later_turns_include_the_history_and_hits_agree_with_the_worker():
    turns = [Turn("a" * 800, 40, 0.0), Turn("b" * 400, 40, 0.05), Turn("c" * 400, 40, 0.05)]
    with serve() as (client, _):
        run = play_on(client, [Session(0.0, "s" * 2000, turns)])
        assert [len(r.messages) for r in run.records] == [2, 4, 6]
        cached = sum(r.cached_tokens for r in run.records)
        assert cached == metric(client, "vllm:prefix_cache_hits_total")
        prompts = sum(r.prompt_tokens for r in run.records)
        assert prompts == metric(client, "vllm:prefix_cache_queries_total")
    # One idle worker with plenty of memory should reach the theoretical best.
    assert cached > 0
    assert best_cache_hit_rate(run.records, 0) == cached / prompts


def test_slow_system_does_not_slow_down_arrivals():
    sessions = [Session(i * 0.1, None, [Turn(f"{i:04}", 100, 0.0)]) for i in range(5)]
    with serve(max_num_seqs=1) as (client, _):  # about 1 s each, one at a time
        run = play_on(client, sessions)
    starts = [r.start_s for r in run.records]
    assert starts == pytest.approx([0, 0.1, 0.2, 0.3, 0.4], abs=0.09)
    assert run.records[-1].ttft_s > 3
    assert run.peak_in_flight == 5


def test_nothing_is_sent_after_the_run_ends():
    turns = [Turn("hi", 5, 0.0), Turn("again", 5, 30.0)]
    with serve() as (client, _):
        run = play_on(client, [Session(0.0, None, turns)], duration_s=1.0)
    assert len(run.records) == 1


def test_failures_are_counted_and_end_the_session():
    turns = [Turn("x" * 100_000, 5, 0.0), Turn("never sent", 5, 0.0)]
    with serve() as (client, _):
        run = play_on(client, [Session(0.0, None, turns), Session(0.0, None, [Turn("ok", 5, 0.0)])])
    assert sorted(r.error for r in run.records) == ["", "HTTP 400"]
    summary = summarize(run, 0, 1, 1)
    assert (summary.requests, summary.failed) == (2, 1)


def test_summary_ignores_the_warmup():
    def record(start, ttft):
        return Record(start, [{"role": "user", "content": "x"}], True, "", "w", ttft, ttft + 1,
                      "", 100, 50, 11)  # fmt: skip

    run = Run([record(1, 9.0), record(6, 0.1), record(7, 0.3)])
    s = summarize(run, warmup_s=5, duration_s=10, workers=2)
    assert s.requests == 2
    assert s.ttft_p95_s == 0.3
    assert s.output_tokens_per_s == 22 / 5
    assert s.s_per_output_token == pytest.approx(0.1)
    assert s.cache_hit_rate == 0.5
    assert s.busiest_worker_share == 2.0  # one of two workers did everything
    assert not s.warnings


def test_overload_is_flagged():
    ok = Record(0, [{"role": "user", "content": "x"}], True, "", "w", 1, 2, "", 1, 0, 2)
    run = Run([ok], peak_in_flight=500, max_send_delay_s=1.0)
    assert len(summarize(run, 0, 10, 1, worker_lag_s=1.0).warnings) == 3


def test_percentile():
    values = list(range(1, 101))
    assert [percentile(values, p) for p in (50, 95, 99, 100)] == [50, 95, 99, 100]
    assert percentile([7], 95) == 7


def test_local_fleet_serves_a_scenario_evenly():
    sessions = make_sessions(SCENARIOS["agents"], 4, 1)
    with local_fleet(3, "round-robin") as fleet:
        run = asyncio.run(play(fleet.url, "sim-8b", sessions, 4))
        assert len(fleet.worker_metric("sim:max_lag_seconds")) == 3
    assert run.records and all(r.ok for r in run.records)
    assert {r.worker for r in run.records} == set(fleet.workers)
