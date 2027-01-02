# Inference orchestrator

An orchestration layer for vLLM, in progress. Today it is a streaming gateway
with health checks, failover, pausing of workers that keep failing, and routing that
weighs warm caches against load.
Autoscaling and fairness between requests are planned but not built yet.

It is developed against a simulated vLLM worker, so it needs no GPU and costs
nothing to run. It has not been run against real vLLM yet.

## Status

- [x] Phase 1.1: simulated vLLM worker (`src/simworker`)
- [x] Phase 1.2: gateway with round-robin routing (`src/gateway`)
- [x] Phase 1.3: load generator and round-robin baseline (`src/loadgen`)
- [x] Phase 2.1: prefix matching (`src/gateway/routing.py`)
- [x] Phase 2.2: load balancing
- [x] Phase 2.3: pausing workers that keep failing (`src/gateway/pausing.py`)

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
| Worker looks healthy but keeps failing requests | Pauses it after 3 failures in a row, see below |
| Client disconnects | Stops the work on the worker |
| No healthy worker for the model | Returns 503 with `Retry-After` |

Every request has an ID, taken from the client's `X-Request-Id` header or created
by the gateway. It is passed to the worker, returned to the client and included in
the gateway's warnings, so one request can be followed through all the logs.

Workers are checked every second. There is no authentication, rate limiting or
queueing yet, so keep it on `127.0.0.1`.

### Pausing

A worker can pass its health checks and still fail every request. It fails quickly, so
it looks idle and would attract even more requests. The gateway therefore pauses it:

- **When:** after 3 failed requests in a row. Server errors, dropped connections and
  interrupted answers count. A full worker (503), a mistake in the request (4xx) and a
  client that leaves do not.
- **How long:** 5 seconds. Then it gets one request at a time. The first complete answer
  ends the pause; a failure extends it by 10 seconds, and that request goes to another
  worker.
- **How many:** at most half of the healthy workers that serve the same model. If more
  than that fail at once, the requests may be to blame.

A paused worker is still used if nothing else is left. Each pause is logged with its
cause, and `/workers` and the `gateway:worker_paused` metric show it.

Requests that failed for the user when 2 of 8 workers looked healthy but failed
everything (`balanced`, 20 seconds of traffic, seeds 1 and 2 together):

| Scenario | Without pausing | With pausing |
|---|---|---|
| `documents` | 329 of 482 (68%) | 2 of 482 (0.4%) |
| `chat` | 36 of 306 (12%) | 4 of 358 (1.1%) |
| `agents` | 17 of 518 (3.3%) | 5 of 528 (0.9%) |

The remaining failures are requests that met both broken workers. `agents` suffers less
without pausing because a worker that failed is taken to have lost its cache, which
makes long shared prompts avoid it. To repeat the right-hand column:

```
uv run python -m loadgen --scenario documents chat agents --broken 2 --duration 20 --warmup 0 --seeds 1 2
```

## Routing

Choose a policy with `--policy` when you start the gateway:

- **`round-robin`**: workers take turns.
- **`balanced`** (default): the worker with the least to do before it can answer. That is the
  part of the prompt it does not have cached, plus the prompts it still has to read
  for other requests, plus 150 tokens for each open request. So a warm cache is used
  until waiting for it costs more than it saves, and a popular prompt spreads to more
  workers.
- **`prefix`**: only the warm cache counts. One popular prompt overloads one worker,
  so this is only useful for comparison.

The gateway cannot see the workers' caches. It remembers what it sent to each
worker, as hashes of 256-character chunks, and forgets the oldest first. When a
worker fails, everything remembered about it is dropped. A wrong guess costs
speed, never a wrong answer.

Prompt lengths are estimates: 4 characters per token, and 1,000 tokens for each image,
audio clip or video. A prompt counts as unread until the first output arrives. An
answer that is not streamed arrives all at once, so its prompt counts until the end.

### Results

```
uv run python -m loadgen --policy balanced --scenario agents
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
| | balanced | 39 ms | 79 ms | 1.85 s | 86% | 1.2x |
| `agents`: long shared instructions, many quick steps | round-robin | 195 ms | 716 ms | 1.50 s | 61% | 1.0x |
| | prefix | 72 ms | 135 ms | 0.94 s | 92% | 2.5x |
| | balanced | 69 ms | 139 ms | 0.90 s | 92% | 2.2x |
| `documents`: nothing shared | round-robin | 298 ms | 389 ms | 2.50 s | 0% | 1.0x |
| | prefix | 296 ms | 386 ms | 2.50 s | 0% | 1.0x |
| | balanced | 296 ms | 386 ms | 2.43 s | 0% | 1.1x |
| `same-prompt`: agents that all share one prompt | round-robin | 161 ms | 458 ms | 1.61 s | 72% | 1.0x |
| | prefix | 6,302 ms | 13,440 ms | 13.40 s | 77% | 8.0x |
| | balanced | 85 ms | 168 ms | 1.23 s | 91% | 1.8x |
| `mixed`: short chats and very long documents | round-robin | 359 ms | 1,659 ms | 3.44 s | 8% | 1.0x |
| | prefix | 545 ms | 1,242 ms | 3.39 s | 15% | 2.6x |
| | balanced | 88 ms | 1,202 ms | 3.09 s | 12% | 1.2x |

TTFT is the time to the first token; p95 means 95% of requests were at least this
fast. "Busiest worker" is its number of requests compared with an even share.
Runs in which the laptop stalled were repeated. `prefix` with `same-prompt` is so
overloaded that the laptop limits it as well.

`balanced` is best or close to it everywhere. In `chat` it gives up a few cache hits to
spread the load, which costs 24 ms at the p95 compared with `prefix`.

The scenarios are in `src/loadgen/workload.py`; they are plausible guesses, not
recordings of real users.

## Growing to thousands of workers

The plan is to split the fleet (all the workers) into **cells**: small groups of
workers, each with its own gateway. This gateway is one cell. Three rules keep that
possible:

1. **Each worker belongs to exactly one cell.** Its gateway then sees all of its
   requests, which is what makes `balanced` accurate.
2. **Cells never depend on each other,** so one failure cannot spread to the rest.
3. **Layers above get only summaries of cells,** never details of single requests.

A cell has about 8 workers for now. In busy `agents` traffic they produce about 4,400
tokens per second, and one gateway handles about 8,000.

`benchmarks/scale.py` compares designs in a fast simulation:

```
uv run python benchmarks/scale.py --workers 8000 --traffic 3 --scenario agents
```

| 8,000 workers, `agents` at 3 times the usual traffic | TTFT p50 | TTFT p95 |
|---|---|---|
| Cells of 8 | 77 ms | 438 ms |
| Cells of 8, behind 20 front doors with second-old reports | 75 ms | 655 ms |
| Shared pool, each gateway knows its own requests | 94 ms | 1,125 ms |
| Shared pool, gateways tell each other | 83 ms | 3,330 ms |
| Shared pool, own requests and polled workers | 72 ms | 5,972 ms |
| Shared pool, gateways only poll workers | 78 ms | 8,254 ms |

These are single runs, and the pools were not tuned, so trust the order more than the
numbers. With `same-prompt` traffic, 20 front doors raise the p95 from 146 ms to
2,488 ms. How to choose a cell therefore still needs a design; front doors, cells and
standby gateways are not built yet.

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

**Crashes.** One of four workers was killed 32 times under load: 24 times with streaming
answers and 8 times with full ones.

| Answers | Requests hit by a crash | Recovered on another worker |
|---|---|---|
| Streaming | 547 | 416 (76%) |
| Full (not streamed) | 191 | 191 (100%) |

The 131 that were lost had already started streaming, so they were cut off. The
share depends on the traffic: longer streams mean more of them. Crashes were
spaced so that no request met two; a request that does gets a 502.

**Throughput.** With 100 streams across 20 workers, the gateway relayed 8,565
tokens per second, against 8,653 when calling the workers directly (median of 5
rounds). The simulated workers' speed caps both numbers.

## Known limits

- The gateway is a single process, and what it knows about workers is in its own
  memory. Several gateways would not share it.
- Only `/v1/chat/completions` is relayed.
- `balanced` has two settings that fit the simulated workers and need checking on real
  ones: the size of a worker's cache (`CHUNKS_PER_WORKER`, about 65,000 tokens) and the
  weight of an open request (`OPEN_REQUEST_TOKENS`).
- `balanced` is wrong if anything else sends requests to the same workers.
- A worker that passes health checks but never answers, or is only very slow, stays in
  rotation.
- A worker that crashes and restarts within a few seconds can be paused without the health
  checks noticing the restart, so it sits out the pause. In the crash benchmark this costs
  about 10% of the throughput.
- A repaired worker may wait longer than its pause, because its cache is taken to be
  empty and other workers look cheaper until they are busy.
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
