"""Accepts OpenAI-style requests and relays each one to a worker."""

import argparse
import json
import logging
import uuid

import aiohttp
from aiohttp import web
from prometheus_client import CollectorRegistry, Counter, generate_latest
from prometheus_client.core import GaugeMetricFamily

from gateway.pausing import Pausing
from gateway.registry import Registry, Worker, describe
from gateway.routing import DEFAULT_POLICY, POLICIES, Policy, Route

log = logging.getLogger("gateway")

MAX_BODY_BYTES = 64 * 1024 * 1024  # aiohttp's 1 MB default rejects long prompts
# Generating an answer can take minutes, so only connecting is time-limited.
FORWARD_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=1.0)
# Must be shorter than vLLM's 5 s, or we may reuse a connection as it closes.
KEEPALIVE_S = 3.0
# A request that crashes workers must not be allowed to take them all down.
MAX_FAILED_ATTEMPTS = 2

# For aiohttp, wherever the gateway is started. handler_cancellation: when a
# client disconnects, stop its work too.
RUN_OPTIONS = {"handler_cancellation": True, "access_log": None}

CONNECT_ERRORS = (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError)
WORKER_ERRORS = (aiohttp.ClientError, TimeoutError, ConnectionError)


class Gateway:
    def __init__(self, registry: Registry, policy: Policy):
        self.registry = registry
        self.policy = policy
        self.pausing = Pausing(registry)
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
            self.registry.start(self.session)
            yield
            await self.registry.stop()

    async def chat(self, http: web.Request) -> web.StreamResponse:
        # Ties together the client's, the gateway's and the worker's logs.
        request_id = http.headers.get("X-Request-Id", "")[:128] or uuid.uuid4().hex
        response = await self._route(http, request_id)
        if not response.prepared:
            response.headers["X-Request-Id"] = request_id
        return response

    async def _route(self, http: web.Request, request_id: str) -> web.StreamResponse:
        """Try workers until one of them answers."""
        raw = await http.read()
        try:
            body = json.loads(raw)
        except ValueError:
            return error(400, "The request body is not valid JSON.")
        if not isinstance(body, dict) or not isinstance(body.get("model"), str):
            return error(400, "The request must be a JSON object with a `model` name.")
        model = body["model"]

        tried: set[Worker] = set()
        failures = 0
        some_full = False
        failure: web.Response | None = None  # the last error a worker answered with
        while failures < MAX_FAILED_ATTEMPTS:
            left = [w for w in self.registry.available(model) if w not in tried]
            # A paused worker is the last resort. But if others were only full,
            # the client had better try again later.
            workers = self.pausing.ready(left) or ([] if some_full else left)
            if not workers:
                if failure is not None:
                    return failure
                if tried or self.registry.might_serve(model):
                    return error(503, f"No worker is available for `{model}`.", retry_after=1)
                return error(404, f"The model `{model}` does not exist.")
            route = self.policy.choose(body, workers)
            tried.add(route.worker)
            outcome, response = await self._attempt(http, route, raw, request_id)
            if response is not None and response.status < 500:
                return response
            failure = response or failure
            # The request did no harm if the worker was away (unreachable) or
            # full (503), so it may go on to any number of others.
            failures += outcome not in ("unreachable", "503")
            some_full = some_full or outcome == "503"
        return failure or error(502, "Workers failed while handling this request.")

    async def _attempt(
        self, http: web.Request, route: Route, raw: bytes, request_id: str
    ) -> tuple[str, web.StreamResponse | None]:
        """Send the request to one worker. Returns the outcome and any response."""
        worker = route.worker
        outcome = "cancelled"
        upstream = None
        route.opened()
        trial = self.pausing.opened(worker)
        try:
            # Wait for the first piece of output before answering the client.
            # Until then, another worker can still take over.
            try:
                upstream = await worker.until_lost(
                    self.session.post(
                        f"{worker.url}/v1/chat/completions",
                        data=raw,
                        headers={"Content-Type": "application/json", "X-Request-Id": request_id},
                        timeout=FORWARD_TIMEOUT,
                    )
                )
                chunk = await worker.until_lost(upstream.content.readany())
                route.prompt_read()
                if upstream.status >= 500:
                    chunk += await worker.until_lost(upstream.content.read())
            except CONNECT_ERRORS as e:
                outcome = "unreachable"
                self.registry.mark_down(worker, describe(e))
                return outcome, None
            except WORKER_ERRORS as e:
                outcome = "dropped"
                log.warning("worker %s dropped %s: %s", worker.url, request_id, describe(e))
                return outcome, None

            headers = {"X-Worker": worker.url, "X-Request-Id": request_id}
            if upstream.status >= 500:
                outcome = str(upstream.status)
                log.warning("worker %s answered %s with %s", worker.url, request_id, outcome)
                if upstream.status == 503:
                    headers["Retry-After"] = "1"
                response = web.Response(status=upstream.status, headers=headers, body=chunk)
                response.content_type = upstream.content_type
                return outcome, response

            response = web.StreamResponse(status=upstream.status, headers=headers)
            response.content_type = upstream.content_type
            outcome = await self._relay(http, worker, upstream, response, chunk)
            if outcome == "interrupted":
                log.warning("worker %s failed during its answer to %s", worker.url, request_id)
            return outcome, response
        finally:
            route.closed()
            self.pausing.closed(worker, trial, outcome)
            if outcome == "503":
                self.policy.refused(route)
            elif outcome in ("unreachable", "dropped", "interrupted") or outcome.startswith("5"):
                self.policy.forget(worker)
            self.requests.labels(worker.url, outcome).inc()
            if upstream is not None:
                # Unless the answer is complete, this disconnects from the
                # worker, which then stops generating.
                upstream.close()

    async def _relay(
        self,
        http: web.Request,
        worker: Worker,
        upstream: aiohttp.ClientResponse,
        response: web.StreamResponse,
        chunk: bytes,
    ) -> str:
        """Copy the answer to the client, starting with `chunk`. Returns the outcome."""
        try:
            await response.prepare(http)
            while chunk:
                await response.write(chunk)
                try:
                    chunk = await worker.until_lost(upstream.content.readany())
                except WORKER_ERRORS:
                    # Cut the connection so the client can tell that the answer
                    # is incomplete.
                    if http.transport is not None:
                        http.transport.abort()
                    return "interrupted"
            await response.write_eof()
        except ConnectionResetError:
            return "cancelled"  # the client left, which is not an error
        return str(upstream.status)

    async def list_models(self, _: web.Request) -> web.Response:
        names = sorted({m for w in self.registry.workers if w.healthy for m in w.models})
        cards = [{"id": name, "object": "model", "owned_by": "vllm"} for name in names]
        return web.json_response({"object": "list", "data": cards})

    async def health(self, _: web.Request) -> web.Response:
        ok = any(w.healthy for w in self.registry.workers)
        return web.Response(status=200 if ok else 503)

    async def list_workers(self, _: web.Request) -> web.Response:
        fields = ("url", "healthy", "paused", "models", "in_flight", "unread_tokens")
        return web.json_response(
            [{f: getattr(w, f) for f in fields} for w in self.registry.workers]
        )

    async def show_metrics(self, _: web.Request) -> web.Response:
        return web.Response(body=generate_latest(self.metrics), content_type="text/plain")

    def collect(self):
        """Prometheus hook, called on each scrape."""
        healthy = GaugeMetricFamily("gateway:worker_healthy", "1 if healthy.", labels=["worker"])
        paused = GaugeMetricFamily(
            "gateway:worker_paused", "1 if it kept failing requests.", labels=["worker"]
        )
        in_flight = GaugeMetricFamily("gateway:in_flight", "Open requests.", labels=["worker"])
        unread = GaugeMetricFamily(
            "gateway:unread_tokens", "Estimated prompt tokens still to read.", labels=["worker"]
        )
        for w in self.registry.workers:
            healthy.add_metric([w.url], w.healthy)
            paused.add_metric([w.url], w.paused)
            in_flight.add_metric([w.url], w.in_flight)
            unread.add_metric([w.url], w.unread_tokens)
        yield healthy
        yield paused
        yield in_flight
        yield unread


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
    p.add_argument("--policy", choices=POLICIES, default=DEFAULT_POLICY)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    gateway = Gateway(Registry(a.worker), POLICIES[a.policy]())
    web.run_app(gateway.app(), host=a.host, port=a.port, **RUN_OPTIONS)
