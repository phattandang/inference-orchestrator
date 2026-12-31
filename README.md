# Inference orchestrator

An orchestration layer for vLLM, in progress. Today it is a streaming gateway
with health checks, failover, and round-robin or prefix-aware routing. Load
balancing, autoscaling and fairness between requests are planned but not built yet.

It is developed against a simulated vLLM worker, so it needs no GPU and costs
nothing to run. It has not been run against real vLLM yet.

## Status

- [x] Phase 1.1: simulated vLLM worker (`src/simworker`)
- [x] Phase 1.2: gateway with round-robin routing (`src/gateway`)
- [x] Phase 1.3: load generator and round-robin baseline (`src/loadgen`)
- [x] Phase 2.1: prefix matching (`src/gateway/routing.py`)
- [ ] Phase 2.2: load balancing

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
| Worker is full (503) | Tries the others; returns 503 if all are full |
| Worker fails or answers with an error before any output | Tries one other worker, then returns the error |
| Worker hangs with its connections open | Gives up on it after 5 failed health checks, then as above |
| Worker fails during the answer | Cuts the connection, so the client knows it is incomplete |
| Client disconnects | Stops the work on the worker |
| No healthy worker for the model | Returns 503 with `Retry-After` |

Every request has an ID, taken from the client's `X-Request-Id` header or created
by the gateway. It is passed to the worker, returned to the client and included in
the gateway's warnings, so one request can be followed through all the logs.

Workers are checked every second. There is no authentication, rate limiting or
queueing yet, so keep it on `127.0.0.1`.

## Routing

Choose a policy with `--policy` when you start the gateway:

- **`round-robin`** (default): workers take turns.
- **`prefix`**: the worker that was sent the longest matching start of the prompt
  gets it, because it can probably reuse that work from its cache. Requests that
  match nothing take turns.

The gateway cannot see the workers' caches. It remembers what it sent to each
worker, as hashes of 256-character chunks, and forgets the oldest first. When a
worker fails, everything remembered about it is dropped. A wrong guess costs
speed, never a wrong answer.

**`prefix` ignores load, so do not use it for real traffic yet.** If every request
starts with the same text, they all go to one worker.

### Results

```
uv run python -m loadgen --policy prefix --scenario agents
```

This starts its own workers and gateway, sends traffic for 40 seconds, prints a
table and shuts everything down. `--seeds 1 2 3` repeats it with different
traffic, and `--save FILE` keeps the results. The same seed always sends the same
traffic, so routing policies can be compared fairly.

8 workers, averages of seeds 1-3, details in `results/`:

| Scenario | Policy | TTFT p50 | TTFT p95 | Answer p50 | Cache hits | Busiest worker |
|---|---|---|---|---|---|---|
| `chat`: short instructions, growing conversations | round-robin | 70 ms | 157 ms | 1.96 s | 54% | 1.0x |
| | prefix | 39 ms | 55 ms | 1.91 s | 90% | 2.4x |
| `agents`: long shared instructions, many quick steps | round-robin | 195 ms | 716 ms | 1.50 s | 61% | 1.0x |
| | prefix | 72 ms | 135 ms | 0.94 s | 92% | 2.5x |
| `documents`: nothing shared | round-robin | 298 ms | 389 ms | 2.50 s | 0% | 1.0x |
| | prefix | 296 ms | 386 ms | 2.50 s | 0% | 1.0x |

TTFT is the time to the first token; p95 means 95% of requests were at least this
fast. "Busiest worker" is its number of requests compared with an even share. Even
one shared cache that never fills up could not beat 90% cache hits for `chat` and
92% for `agents`, so `prefix` reaches the limit in both.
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

## Known limits

- The gateway is a single process, and what it knows about workers is in its own
  memory. Several gateways would not share it.
- Only `/v1/chat/completions` is relayed.
- `prefix` assumes that a worker's cache holds about 65,000 tokens
  (`CHUNKS_PER_WORKER`), which fits the simulated workers. If the real cache is
  much smaller or larger, routing gets somewhat worse.
- A worker that passes health checks but fails every request, or never answers,
  stays in rotation. This matters more once routing prefers the least busy
  worker, because a worker that fails fast always looks idle.
- When vLLM hits an error while streaming, it can report it inside a normal (200)
  answer. The gateway does not look for that yet and would count it as a success.

## Bad patterns

`quality/` keeps mistakes from coming back, following an idea from
[Lauren Tan](https://sozai.app/transcript/lauren-tan-30-ai-agents-ship-prs/): an
agent writes problems down instead of fixing them one by one, so that a person can
see what they have in common.

1. `scout.py` runs Claude Code with read-only access on changed files and adds
   what it finds to `bad-patterns.md`.
2. You review that list every few days. `/fix-patterns` in Claude Code groups the
   entries, proposes one fix for each cause and waits for your approval.
3. Each fix adds a check to `checks.py`, which runs with the tests.

To scan by hand, run `uv run python quality/scout.py --now`. It needs Claude Code
and uses your plan's allowance. To scan automatically after each Claude Code turn,
add an async `Stop` hook that runs `scout.py` to `.claude/settings.local.json`.

## Tests

```
uv run pytest
```
