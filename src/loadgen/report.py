"""Turns the records of a run into the numbers we compare."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from loadgen.runner import Record, Run
from simworker.tokens import encode, encode_chat

BLOCK_SIZE = 16  # vLLM's default

# Limits measured on the development laptop. Past them, results describe the
# laptop instead of the routing.
MAX_IN_FLIGHT = 100
MAX_TOKENS_PER_S = 8000
MAX_DELAY_S = 0.25


@dataclass(frozen=True)
class Summary:
    requests: int
    failed: int
    ttft_p50_s: float
    ttft_p95_s: float
    ttft_p99_s: float
    latency_p50_s: float
    latency_p95_s: float
    s_per_output_token: float
    output_tokens_per_s: float
    cache_hit_rate: float
    best_cache_hit_rate: float
    busiest_worker_share: float  # 1.0 = perfectly even
    peak_in_flight: int
    warnings: tuple[str, ...]


def summarize(
    run: Run, warmup_s: float, duration_s: float, workers: int, worker_lag_s: float = 0.0
) -> Summary:
    """Summarize requests sent after the warm-up, when caches are no longer empty."""
    measured = [r for r in run.records if r.start_s >= warmup_s]
    ok = [r for r in measured if r.ok]
    if not ok:
        errors = Counter(r.error for r in measured)
        raise RuntimeError(f"no successful requests to measure: {dict(errors)}")
    ttft = [r.ttft_s for r in ok]
    latency = [r.latency_s for r in ok]
    decode_s = sum(r.latency_s - r.ttft_s for r in ok)
    decode_tokens = sum(r.output_tokens - 1 for r in ok)
    per_worker = Counter(r.worker for r in ok)
    tokens_per_s = sum(r.output_tokens for r in ok) / (duration_s - warmup_s)

    warnings = []
    if run.peak_in_flight > MAX_IN_FLIGHT:
        warnings.append(f"{run.peak_in_flight} requests at once; the gateway may be the limit")
    if tokens_per_s > MAX_TOKENS_PER_S:
        warnings.append(f"{tokens_per_s:.0f} tokens/s; the gateway may be the limit")
    if worker_lag_s > MAX_DELAY_S:
        warnings.append(f"a simulated worker fell {worker_lag_s:.2f} s behind")
    if run.max_send_delay_s > MAX_DELAY_S:
        warnings.append(f"the load generator sent {run.max_send_delay_s:.2f} s late")

    return Summary(
        requests=len(measured),
        failed=len(measured) - len(ok),
        ttft_p50_s=percentile(ttft, 50),
        ttft_p95_s=percentile(ttft, 95),
        ttft_p99_s=percentile(ttft, 99),
        latency_p50_s=percentile(latency, 50),
        latency_p95_s=percentile(latency, 95),
        s_per_output_token=decode_s / max(decode_tokens, 1),
        output_tokens_per_s=tokens_per_s,
        cache_hit_rate=sum(r.cached_tokens for r in ok) / max(sum(r.prompt_tokens for r in ok), 1),
        best_cache_hit_rate=best_cache_hit_rate(run.records, warmup_s),
        busiest_worker_share=max(per_worker.values()) * workers / len(ok),
        peak_in_flight=run.peak_in_flight,
        warnings=tuple(warnings),
    )


def percentile(values: Sequence[float], p: float) -> float:
    """The smallest value that at least `p` percent of values do not exceed."""
    ordered = sorted(values)
    rank = -(-len(ordered) * p // 100)
    return ordered[max(int(rank) - 1, 0)]


def best_cache_hit_rate(records: Sequence[Record], warmup_s: float) -> float:
    """The hit rate if every worker shared one cache that never ran out.

    No routing policy can beat this, so it shows how much room is left.
    """
    seen: set[int] = set()
    hits = total = 0
    for r in records:
        if not r.ok:
            continue
        prompt = encode_chat((m["role"], m["content"]) for m in r.messages)
        tokens = prompt + encode(r.answer)
        reusable = 0
        parent = 0
        for end in range(BLOCK_SIZE, len(tokens) + 1, BLOCK_SIZE):
            parent = hash((parent, *tokens[end - BLOCK_SIZE : end]))
            # The last prompt token is always recomputed.
            if parent in seen and end < len(prompt):
                reusable = end
            seen.add(parent)
        if r.start_s >= warmup_s:
            hits += reusable
            total += len(prompt)
    return hits / max(total, 1)
