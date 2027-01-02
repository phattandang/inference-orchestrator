"""The benchmark tools must notice failures and explain them."""

import asyncio

import pytest
from aiohttp import web

import common
from loadgen.fleet import free_ports, local_fleet


def test_a_request_that_times_out_is_an_outcome():
    """An error instead would end that client, and the benchmark would wait for it forever."""
    received = []

    async def hang(request: web.Request):
        received.append(await request.read())
        await asyncio.sleep(30)

    async def run() -> tuple[str, float | None]:
        server = web.Server(hang)
        listener = await asyncio.get_running_loop().create_server(server, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        try:
            async with common.session(timeout_s=0.5) as http:
                return await common.ask(http, common.url(port), "hi", 5, stream=True)
        finally:
            listener.close()
            await server.shutdown(0.1)

    assert asyncio.run(run()) == ("timed_out", None)
    assert len(received) == 1


def test_a_fleet_that_cannot_start_says_why():
    with pytest.raises(RuntimeError, match="invalid choice: 'no-such-policy'"):
        with local_fleet(1, policy="no-such-policy"):
            pass


def test_waiting_for_a_gateway_that_stopped_says_why():
    async def wait(program) -> None:
        async with common.session() as http:
            await common.wait_healthy(http, common.url(port), 1, [program])

    (port,) = free_ports(1)
    gateway = common.start_gateway(port, [])  # it needs at least one worker
    with pytest.raises(RuntimeError, match="arguments are required: --worker"):
        asyncio.run(wait(gateway))


def test_free_ports_are_all_different():
    assert len(set(free_ports(200))) == 200
