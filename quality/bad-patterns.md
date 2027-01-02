# Bad patterns

A buffer between noticing a problem and fixing it. A background agent
(`scout.py`) adds entries under **Open** and never changes code. Every few days,
read them together, look for the cause they share, and fix that once with
`/fix-patterns` in Claude Code.

## Open

## Rejected

Not true, or not worth fixing. Listed so that the scout does not report them again.

- `assert read_but_open > 0.2 if stream else read_but_open < 0.1` in `test_gateway.py`
  can pass without its setup: no, the line before it requires a sample of an open,
  unread request.
- The crash test in `test_server.py` passes if the stream is cut before the crash: no,
  it then fails at its next step. Its setup was still moved out of `pytest.raises`.

## Fixed

| Pattern | Fixed at the root by | Stopped from returning by |
|---|---|---|
| A library's hidden default limit (100 connections, 1 MB bodies) looks like a slow or broken worker | Setting every such limit on purpose | `hidden_limits` in `checks.py` |
| Waiting on a worker with no way out, so a hung worker traps its requests forever | `Worker.until_lost`, which ends every wait once health checks give up | `endless_waits` in `checks.py` |
| Taking one item from a temporary stream iterator, which closes the connection | Keeping the iterator in a variable | `dropped_iterators` in `checks.py` |
| The simulated engine crashes and its requests wait forever, with nothing logged | Failing open requests and refusing new ones, as vLLM does | `test_engine_crash_fails_open_requests_and_refuses_new_ones` |
| A test expects an error so broad that a hang passes too (4 places) | `CUT_OFF` in `tests/helpers.py` | `vague_errors` in `checks.py` |
| A full worker turns a prompt away, but the gateway still expects it in that worker's cache | `Policy.refused`, which forgets only what that request added | `test_a_prompt_a_full_worker_refused_is_not_expected_in_its_cache` |
| Tests and simulators copy the gateway's load counting, so they can drift apart | `Route.opened`, `prompt_read` and `closed`, used by the gateway and `tests/virtual.py`. `benchmarks/scale.py` has to be a copy, for speed | `test_scale.py` compares that copy with the real policy, but only for one gateway |
| A benchmark waits forever for a client that has failed | `ask` reports a timeout as an outcome, and clients run in a `TaskGroup`, which stops everything when one fails | `test_a_request_that_times_out_is_an_outcome` |
| A test passes although its setup never happened (5 tests) | Each test first proves its setup: the worker got the request, was full, or was tried | `setup_in_raises` in `checks.py`, which only finds setup steps inside `pytest.raises` |
| A program's error messages are thrown away, so nobody can tell why it failed | `Program` in `loadgen/fleet.py`, which keeps them and shows them on failure | `hidden_messages` in `checks.py` |
| A copied helper misses a fix (picking free ports) | One `free_ports`, used by the load generator, benchmarks and tests | `copied_code` in `checks.py` |
| Tests start the gateway with their own copy of its settings, so they miss a lost one | `RUN_OPTIONS`, used by the gateway and the tests | `copied_code` in `checks.py` |
