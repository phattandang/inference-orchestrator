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
