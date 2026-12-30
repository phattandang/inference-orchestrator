"""Accepts OpenAI-style requests and relays each one to a worker."""

import argparse
import asyncio
import json
import logging

import aiohttp
from aiohttp import web
from prometheus_client import CollectorRegistry, Counter, generate_latest
from prometheus_client.core import GaugeMetricFamily

from gateway.registry import Registry, Worker
from gateway.routing import Policy, RoundRobin

log = logging.getLogger("gateway")

MAX_BODY_BYTES = 64 * 1024 * 1024  # aiohttp's 1 MB default rejects long prompts
# Generating an answer can take minutes, so only connecting is time-limited.
FORWARD_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=1.0)
# Must be shorter than vLLM's 5 s, or we may reuse a connection as it closes.
KEEPALIVE_S = 3.0
# A request that crashes workers must not be allowed to take them all down.
MAX_DROPPED_ATTEMPTS = 2

CONNECT_ERRORS = (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError)
WORKER_ERRORS = (aiohttp.ClientError, TimeoutError, ConnectionError)


class Gateway:
    def __init__(self, registry: Registry, policy: Policy):
        self.registry = registry
        self.policy = policy
        self.metrics = CollectorRegistry()
        self.metrics.register(self)
        self.requests = Counter(
            "gateway:requests",
            "Attempts by worker and outcome: an HTTP status, unreachable, dropped "
            "(failed before any output), interrupted (failed during output) or cancelled.",
            ["worker", "outcome"],
            registry=self.metrics,
        )

    def app(self) -> web.Application:
        app = web.Application(client_max_size=MAX_BODY_BYTES)
        app.add_routes(
            [
                web.post("/v1/chat/completions", self.chat),
                web.get("/v1/models", self.list_models),
                web.get("/health", self.health),
                web.get("/workers", self.list_workers),
                web.get("/metrics", self.show_metrics),
            ]
        )
        app.cleanup_ctx.append(self._background)
        return app

    async def _background(self, _: web.Application):
        # limit=0: the default allows only 100 connections at once.
        connector = aiohttp.TCPConnector(limit=0, keepalive_timeout=KEEPALIVE_S)
        async with aiohttp.ClientSession(connector=connector) as self.session:
            watcher = asyncio.create_task(self.registry.watch(self.session))
            yield
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    async def chat(self, http: web.Request) -> web.StreamResponse:
        raw = await http.read()
        try:
            body = json.loads(raw)
        except ValueError:
            return error(400, "The request body is not valid JSON.")
        if not isinstance(body, dict) or not isinstance(body.get("model"), str):
            return error(400, "The request must be a JSON object with a `model` name.")
        model = body["model"]

        tried: set[Worker] = set()
        dropped = 0
        while dropped < MAX_DROPPED_ATTEMPTS:
            workers = [w for w in self.registry.available(model) if w not in tried]
            if not workers:
                if tried or self.registry.might_serve(model):
                    return error(503, f"No worker is available for `{model}`.", retry_after=1)
                return error(404, f"The model `{model}` does not exist.")
            worker = self.policy.choose(body, workers)
            tried.add(worker)

            outcome = "cancelled"
            upstream = None
            worker.in_flight += 1
            try:
                # Wait for the first piece of output before answering the
                # client. Until then, another worker can still take over.
                try:
                    upstream = await self.session.post(
                        f"{worker.url}/v1/chat/completions",
                        data=raw,
                        headers={"Content-Type": "application/json"},
                        timeout=FORWARD_TIMEOUT,
                    )
                    chunk = await upstream.content.readany()
                except CONNECT_ERRORS as e:
                    outcome = "unreachable"
                    self.registry.mark_down(worker, repr(e))
                    continue
                except WORKER_ERRORS as e:
                    outcome = "dropped"
                    dropped += 1
                    log.warning("worker %s dropped a request: %r", worker.url, e)
                    continue

                response = web.StreamResponse(
                    status=upstream.status, headers={"X-Worker": worker.url}
                )
                response.content_type = upstream.content_type
                await response.prepare(http)
                while chunk:
                    await response.write(chunk)
                    try:
                        chunk = await upstream.content.readany()
                    except WORKER_ERRORS as e:
                        outcome = "interrupted"
                        log.warning("worker %s failed mid-answer: %r", worker.url, e)
                        # Cut the connection so the client can tell that the
                        # answer is incomplete.
                        http.transport.abort()
                        return response
                await response.write_eof()
                outcome = str(upstream.status)
                return response
            finally:
                worker.in_flight -= 1
                self.requests.labels(worker.url, outcome).inc()
                if upstream is not None:
                    # Unless the answer is complete, this disconnects from the
                    # worker, which then stops generating.
                    upstream.close()
        return error(502, "Workers failed while handling this request.")

    async def list_models(self, _: web.Request) -> web.Response:
        names = sorted({m for w in self.registry.workers if w.healthy for m in w.models})
        cards = [{"id": name, "object": "model", "owned_by": "vllm"} for name in names]
        return web.json_response({"object": "list", "data": cards})

    async def health(self, _: web.Request) -> web.Response:
        ok = any(w.healthy for w in self.registry.workers)
        return web.Response(status=200 if ok else 503)

    async def list_workers(self, _: web.Request) -> web.Response:
        fields = ("url", "healthy", "models", "in_flight")
        return web.json_response(
            [{f: getattr(w, f) for f in fields} for w in self.registry.workers]
        )

    async def show_metrics(self, _: web.Request) -> web.Response:
        return web.Response(body=generate_latest(self.metrics), content_type="text/plain")

    def collect(self):
        """Prometheus hook, called on each scrape."""
        healthy = GaugeMetricFamily("gateway:worker_healthy", "1 if healthy.", labels=["worker"])
        in_flight = GaugeMetricFamily("gateway:in_flight", "Open requests.", labels=["worker"])
        for w in self.registry.workers:
            healthy.add_metric([w.url], w.healthy)
            in_flight.add_metric([w.url], w.in_flight)
        yield healthy
        yield in_flight


def error(status: int, message: str, retry_after: int | None = None) -> web.Response:
    kinds = {400: "BadRequestError", 404: "NotFoundError"}
    body = {
        "message": message,
        "type": kinds.get(status, "ServiceUnavailableError"),
        "param": None,
        "code": status,
    }
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return web.json_response({"error": body}, status=status, headers=headers)


def main() -> None:
    p = argparse.ArgumentParser(prog="gateway", description="Route requests to vLLM workers.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--worker", action="append", required=True, metavar="URL", help="repeatable")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    gateway = Gateway(Registry(a.worker), RoundRobin())
    # handler_cancellation: when a client disconnects, stop its work too.
    web.run_app(
        gateway.app(), host=a.host, port=a.port, handler_cancellation=True, access_log=None
    )
