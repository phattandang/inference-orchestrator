# Inference orchestrator

An orchestration layer for vLLM, in progress. Today it is a streaming gateway
with health checks, round-robin routing and failover. Prefix-aware routing,
autoscaling and fairness between requests are planned but not built yet.

It is developed against a simulated vLLM worker, so it needs no GPU and costs
nothing to run. It has not been run against real vLLM yet.

## Status

- [x] Phase 1.1: simulated vLLM worker (`src/simworker`)
- [x] Phase 1.2: gateway with round-robin routing (`src/gateway`)
- [ ] Phase 1.3: load generator and baseline numbers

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

## Tests

```
uv run pytest
```
