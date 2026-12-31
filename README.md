# Inference orchestrator

An orchestration layer for vLLM, in progress. Today it is a streaming gateway
with health checks, round-robin routing and failover. Prefix-aware routing,
autoscaling and fairness between requests are planned but not built yet.

It is developed against a simulated vLLM worker, so it needs no GPU and costs
nothing to run. It has not been run against real vLLM yet.

## Status

- [x] Phase 1.1: simulated vLLM worker (`src/simworker`)
- [x] Phase 1.2: gateway with round-robin routing (`src/gateway`)
- [x] Phase 1.3: load generator and round-robin baseline (`src/loadgen`)
- [ ] Phase 2: prefix-aware routing

## Run it

Start two workers and the gateway, each in its own terminal:

```
uv run python -m simworker --port 8001
uv run python -m simworker --port 8002
uv run python -m gateway --worker http://127.0.0.1:8001 --worker http://127.0.0.1:8002
```

Then send requests to the gateway on port 8000:

```
curl -i http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"sim-8b\", \"max_tokens\": 20, \"messages\": [{\"role\": \"user\", \"content\": \"hello\"}]}"
curl http://127.0.0.1:8000/workers
curl http://127.0.0.1:8000/metrics
```

The `X-Worker` response header shows which worker answered. In PowerShell, type
`curl.exe` instead of `curl`. `--help` lists the options of either program,
including a worker's cold-start delay and KV-cache size.

## How the gateway handles failures

| What happens | What the gateway does |
|---|---|
| Worker cannot be reached | Marks it down and tries another |
| Worker fails before any output | Tries one other worker, then returns 502 |
| Worker fails during the answer | Cuts the connection, so the client knows it is incomplete |
| Client disconnects | Stops the work on the worker |
| No healthy worker for the model | Returns 503 with `Retry-After` |

Workers are checked every second. There is no authentication, rate limiting or
queueing yet, so keep it on `127.0.0.1`.

## Routing baseline

```
uv run python -m loadgen --scenario agents
```

This starts its own workers and gateway, sends traffic for 40 seconds, prints a
table and shuts everything down. `--seeds 1 2 3` repeats it with different
traffic, and `--save FILE` keeps the results. The same seed always sends the same
traffic, so routing policies can be compared fairly.

Round-robin baseline: 8 workers, averages of seeds 1-3, details in
`results/round-robin`.

| Scenario | TTFT p50 | TTFT p95 | Answer p50 | Cache hits | Best possible |
|---|---|---|---|---|---|
| `chat`: short instructions, growing conversations | 70 ms | 157 ms | 1.96 s | 54% | 90% |
| `agents`: long shared instructions, many quick steps | 195 ms | 716 ms | 1.50 s | 61% | 92% |
| `documents`: nothing shared | 298 ms | 389 ms | 2.50 s | 0% | 0% |

TTFT is the time to the first token; p95 means 95% of requests were at least this
fast. "Best possible" assumes every worker shares one cache that never fills up.
The scenarios are in `src/loadgen/workload.py`; they are plausible guesses, not
recordings of real users.

## What is real and what is simulated

| Follows vLLM | Simulated |
|---|---|
| Chat API, streaming, `/health`, `/metrics` names | Output text is random letters |
| Continuous batching and chunked prefill | About 4 characters per token |
| KV-cache blocks, prefix reuse, LRU eviction, preemption | Step time comes from a formula |
| Optional queue limit (HTTP 503) | Cold start is a fixed delay |

The timing constants in `EngineConfig` are guesses until they are calibrated
against real vLLM, so results show whether the orchestration logic works, not
real GPU speed. If `sim:max_lag_seconds` grows large during a benchmark, the
computer is overloaded and that run's timings should be discarded.

The gateway is one Python process. On the development laptop it relays about
8,000 tokens per second comfortably; beyond that, some requests wait seconds for
their first token. Keep benchmarks below that so they measure routing, not the
laptop.

## Benchmarks

```
uv run python benchmarks/failover.py streaming
uv run python benchmarks/failover.py full
uv run python benchmarks/throughput.py
```

Measured on the development laptop (8 logical CPUs, no GPU) with simulated workers:

**Crashes.** One of four workers was killed 16 times under load, 8 times for each
kind of answer.

| Answers | Requests hit by a crash | Recovered on another worker |
|---|---|---|
| Streaming | 254 | 209 (82%) |
| Full (not streamed) | 265 | 265 (100%) |
| Total | 519 | 474 (91%) |

The 45 that were lost had already started streaming, so they were cut off. The
share depends on the traffic: longer streams mean more of them. Crashes were
spaced so that no request met two; a request that does gets a 502.

**Throughput.** With 100 streams across 20 workers, the gateway relayed 8,603
tokens per second, against 8,725 when calling the workers directly (median of 5
rounds). The simulated workers' speed caps both numbers.

## Tests

```
uv run pytest
```
