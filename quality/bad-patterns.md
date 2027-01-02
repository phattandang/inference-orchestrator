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

- Seen 2026-12-31: `tests/test_gateway.py:449` `assert gw.policy._sent[first]`
- Seen 2026-12-30: `tests/test_gateway.py:391` `assert not caplog.records`
- Seen 2026-12-30: `tests/test_gateway.py:428` `assert len(calls) == (failure != "unreachable")`
- Seen 2026-12-30: `tests/test_gateway.py:196` `with pytest.raises(httpx.ReadTimeout):`
- Seen 2026-12-30: `tests/test_gateway.py:203` `client.post(CHAT, json=payload, timeout=0.3)`
- Seen 2026-12-30: `tests/test_server.py:107` `with client.stream("POST", CHAT, json=payload) as r, pytest.raises(CUT_OFF):`
- Harm: In test_client_hanging_up_stops_the_worker, the non-streaming case never checks that the request reached the worker. If the gateway never forwards it, post() times out after 0.3 s, num_unfinished is already 0, and the test passes. In the streaming case, if the gateway holds back all output, the 30 s client timeout raises the same ReadTimeout the test expects. In the engine crash test, pytest.raises(CUT_OFF) also covers the first next(lines), so a stream cut before the crash is injected passes too.
- Possible check: Syntax check: a pytest.raises block should hold only the step expected to fail, with no earlier next() or assert inside it. Tests of cancellation should assert that the work started (num_unfinished == 1) before waiting for it to reach 0.

### 4. A child process's error output is thrown away, so its failure cannot be explained

- Seen 2026-12-30: `src/loadgen/fleet.py:43` `subprocess.Popen([sys.executable, "-m", *command], stderr=subprocess.DEVNULL)`
- Seen 2026-12-30: `benchmarks/common.py:32` `return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)`
- Harm: If a simulated worker or the gateway crashes on start (bad argument, import error, port already taken), local_fleet only says 'the local fleet failed to start' and the traceback is gone. The benchmarks also discard the gateway's stdout and stderr, so its crash shows up only as 'the workers never became healthy' after 40 s, and its warnings about dropped requests during a failover run are lost.
- Possible check: Syntax check: flag subprocess.Popen calls that pass stderr=subprocess.DEVNULL. Send stderr to the parent or to a log file, and show it when startup fails.

### 5. A helper is copied, and a fix made in one copy is missing from the others

- Seen 2026-12-31: `tests/test_gateway.py:77` `s.bind(("127.0.0.1", 0))`
- Seen 2026-12-30: `benchmarks/failover.py:28` `ports = [common.free_port() for _ in range(WORKERS)]`
- Seen 2026-12-30: `benchmarks/common.py:15` `s.bind(("127.0.0.1", 0))`
- Seen 2026-12-30: `src/loadgen/fleet.py:71` `# Hold all sockets open together, or the same port could come up twice.`
- Harm: fleet._free_ports holds all its sockets open so that the same port cannot be returned twice. benchmarks/common.free_port closes each socket before the next call, so a benchmark can give two processes the same port. The second one fails to bind, the gateway merges the duplicate worker URL, and the run stops after 40 s with 'the workers never became healthy'. This is occasional and hard to reproduce.
- Possible check: Syntax check: allow bind() to port 0 for reserving ports in only one shared function that returns n ports at once, with the sockets held together.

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
| A full worker turns a prompt away, but the gateway still expects it in that worker's cache | `Policy.refused`, which forgets only what that request added | `test_a_prompt_a_full_worker_refused_is_not_expected_in_its_cache` |
| Tests and simulators copy the gateway's load counting, so they can drift apart | `Route.opened`, `prompt_read` and `closed`, used by the gateway and `tests/virtual.py`. `benchmarks/scale.py` has to be a copy, for speed | `test_scale.py` compares that copy with the real policy, but only for one gateway |
