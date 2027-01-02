from dataclasses import replace

import pytest

from gateway.routing import POLICIES
from loadgen.workload import SCENARIOS, make_sessions
from scale import DESIGNS, simulate
from virtual import play


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


@pytest.mark.parametrize(("name", "traffic"), [("agents", 3), ("same-prompt", 1)])
def test_agrees_with_the_real_policy_and_the_detailed_engine(name, traffic):
    """The routing rule and the engine's rules are written twice, so they must not drift apart."""
    scenario = replace(SCENARIOS[name], sessions_per_s=SCENARIOS[name].sessions_per_s * traffic)
    detailed = [
        play(POLICIES["balanced"](), make_sessions(scenario, 24, seed), 24) for seed in (1, 2)
    ]
    p50, p95, hits = map(mean, zip(*detailed, strict=True))
    fast = [simulate(scenario, DESIGNS["cells"], workers=8, seed=seed) for seed in range(10)]
    assert mean([r.ttft_p50_s for r in fast]) == pytest.approx(p50, rel=0.15)
    assert mean([r.ttft_p95_s for r in fast]) == pytest.approx(p95, rel=0.35)
    assert mean([r.cache_hit_rate for r in fast]) == pytest.approx(hits, abs=0.04)


def test_knowing_about_other_gateways_changes_nothing_if_there_are_none():
    results = [
        simulate(SCENARIOS["agents"], DESIGNS[name], workers=16)
        for name in ("pool-own", "pool-own+polled")
    ]
    assert results[0] == results[1]


def test_every_design_answers_every_request():
    for design in DESIGNS.values():
        assert simulate(SCENARIOS["mixed"], design, workers=64, duration_s=8).requests > 100
