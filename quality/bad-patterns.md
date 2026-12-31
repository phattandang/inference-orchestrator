# Bad patterns

A buffer between noticing a problem and fixing it. A background agent
(`scout.py`) adds entries under **Open** and never changes code. Every few days,
read them together, look for the cause they share, and fix that once with
`/fix-patterns` in Claude Code.

## Open

### 1. A task dies and the code waiting on it is never told, so it waits forever

- Seen 2026-12-30: `benchmarks/failover.py:54` `while min(started.values()) < recovered_at:`
- Seen 2026-12-30: `benchmarks/common.py:83` `except (aiohttp.ClientError, ConnectionError):`
- Harm: A request that takes over 60 s raises TimeoutError, which ask() does not catch. That client stops without removing its `started` entry, so the benchmark never ends.
- Possible check: Run clients in an asyncio.TaskGroup, which stops everything when one fails.
- Note: The same pattern in the simulator is fixed, see below.

### 2. A test passes when its setup never happens, because the expected error or end state is also what a broken run produces

- Seen 2026-12-30: `tests/test_gateway.py:196` `with pytest.raises(httpx.ReadTimeout):`
- Seen 2026-12-30: `tests/test_gateway.py:203` `client.post(CHAT, json=payload, timeout=0.3)`
- Seen 2026-12-30: `tests/test_server.py:107` `with client.stream("POST", CHAT, json=payload) as r, pytest.raises(CUT_OFF):`
- Harm: In test_client_hanging_up_stops_the_worker, the non-streaming case never checks that the request reached the worker. If the gateway never forwards it, post() times out after 0.3 s, num_unfinished is already 0, and the test passes. In the streaming case, if the gateway holds back all output, the 30 s client timeout raises the same ReadTimeout the test expects. In the engine crash test, pytest.raises(CUT_OFF) also covers the first next(lines), so a stream cut before the crash is injected passes too.
- Possible check: Syntax check: a pytest.raises block should hold only the step expected to fail, with no earlier next() or assert inside it. Tests of cancellation should assert that the work started (num_unfinished == 1) before waiting for it to reach 0.

### 3. State records an action as done before it has succeeded, and is not undone when it is refused

- Seen 2026-12-30: `src/gateway/routing.py:67` `self._remember(worker, chunks)`
- Seen 2026-12-30: `src/gateway/server.py:157` `outcome.startswith("5") and outcome != "503"`
- Harm: PrefixMatch.choose remembers the prompt for a worker before the request is sent. If that worker answers 503 (queue full), forget is deliberately not called, so the gateway still believes the worker has this prompt cached. The retry records it for a second worker as well. The next turn can then tie between the two and go by turn to the worker that never processed it, losing the cache hit.
- Possible check: Test: worker A has a full queue and the request is served by B. Free A, send the next turn several times, and assert that it always goes to B.

## Rejected

Not true, or not worth fixing. Listed so that the scout does not report them again.

## Fixed

| Pattern | Fixed at the root by | Stopped from returning by |
|---|---|---|
| A library's hidden default limit (100 connections, 1 MB bodies) looks like a slow or broken worker | Setting every such limit on purpose | `hidden_limits` in `checks.py` |
| Waiting on a worker with no way out, so a hung worker traps its requests forever | `Worker.until_lost`, which ends every wait once health checks give up | `endless_waits` in `checks.py` |
| Taking one item from a temporary stream iterator, which closes the connection | Keeping the iterator in a variable | `dropped_iterators` in `checks.py` |
| The simulated engine crashes and its requests wait forever, with nothing logged | Failing open requests and refusing new ones, as vLLM does | `test_engine_crash_fails_open_requests_and_refuses_new_ones` |
| A test expects an error so broad that a hang passes too (4 places) | `CUT_OFF` in `tests/helpers.py` | `vague_errors` in `checks.py` |
