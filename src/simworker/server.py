"""The HTTP side of the simulated worker: the parts of vLLM's API we rely on."""

import argparse
import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi import Request as HttpRequest
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from pydantic import BaseModel, Field

from simworker.engine import Engine, EngineConfig, Output, Request
from simworker.tokens import encode_chat

log = logging.getLogger("simworker")

LATENCY_BUCKETS = (
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10, 20, 40, 80, 160, 640,
)  # fmt: skip


class Message(BaseModel):
    role: str
    content: str | list[dict] | None = None

    def text(self) -> str:
        if isinstance(self.content, list):
            return "".join(part.get("text", "") for part in self.content)
        return self.content or ""


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False


class EngineDeadError(Exception):
    """The engine has crashed, so no request can be served. Named as in vLLM."""


class Worker:
    """Runs the engine in real time and hands tokens to waiting HTTP requests."""

    def __init__(self, model: str, config: EngineConfig, max_num_queued_reqs: int | None = None):
        self.model = model
        self.engine = Engine(config)
        self.max_num_queued_reqs = max_num_queued_reqs
        self.rejections = 0
        self.broken = False  # fail every request, but pass health checks
        # How far the simulation is behind real time. If this grows, the
        # computer is overloaded and measured latencies cannot be trusted.
        self.lag_s = 0.0
        self.max_lag_s = 0.0
        self._streams: dict[Request, asyncio.Queue[Output | EngineDeadError]] = {}
        self._dead = False
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None

        self.registry = CollectorRegistry()
        self.registry.register(self)
        self._labels = {"model_name": model, "engine": "0"}
        self.ttft = self._histogram("vllm:time_to_first_token_seconds", "Time to first token.")
        self.e2e = self._histogram("vllm:e2e_request_latency_seconds", "End-to-end latency.")

    def _histogram(self, name: str, doc: str) -> Histogram:
        return Histogram(
            name, doc, list(self._labels), registry=self.registry, buckets=LATENCY_BUCKETS
        ).labels(**self._labels)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)

    @property
    def healthy(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def is_full(self) -> bool:
        limit = self.max_num_queued_reqs
        return limit is not None and self.engine.num_unfinished >= limit

    async def _run(self) -> None:
        try:
            await self._run_steps()
        except Exception:
            log.exception("the engine crashed")
            self._dead = True
            for stream in self._streams.values():  # or these would wait forever
                stream.put_nowait(EngineDeadError())

    async def _run_steps(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        while True:
            if not self.engine.num_unfinished:
                self._wake.clear()
                await self._wake.wait()
                deadline = loop.time()
            result = self.engine.step()
            # Sleeping until an absolute deadline stops small oversleeps from
            # adding up over thousands of steps.
            deadline += result.duration_s
            await asyncio.sleep(max(0.0, deadline - loop.time()))
            self.lag_s = max(0.0, loop.time() - deadline)
            self.max_lag_s = max(self.max_lag_s, self.lag_s)
            for output in result.outputs:
                stream = self._streams.get(output.request)
                if stream is not None:
                    stream.put_nowait(output)

    async def generate(self, req: Request) -> AsyncIterator[Output]:
        """Yield tokens as they are produced; closing this early aborts the request."""
        if self._dead:
            raise EngineDeadError
        start = time.perf_counter()
        stream = self._streams[req] = asyncio.Queue()
        self.engine.add(req)
        self._wake.set()
        first = True
        try:
            while True:
                output = await stream.get()
                if isinstance(output, EngineDeadError):
                    raise output
                if first:
                    self.ttft.observe(time.perf_counter() - start)
                    first = False
                if output.finish_reason:
                    self.e2e.observe(time.perf_counter() - start)
                yield output
                if output.finish_reason:
                    return
        finally:
            del self._streams[req]
            self.engine.abort(req)

    def collect(self):
        """Prometheus hook, called on each scrape."""
        e = self.engine
        gauges = {
            "vllm:num_requests_running": len(e.running),
            "vllm:num_requests_waiting": len(e.waiting),
            "vllm:kv_cache_usage_perc": e.pool.usage,
            "sim:lag_seconds": self.lag_s,
            "sim:max_lag_seconds": self.max_lag_s,
        }
        counters = {
            "vllm:prefix_cache_queries": e.prefix_queries,
            "vllm:prefix_cache_hits": e.prefix_hits,
            "vllm:prompt_tokens": e.prompt_tokens,
            "vllm:generation_tokens": e.generation_tokens,
            "vllm:num_preemptions": e.preemptions,
        }
        for family, values in ((GaugeMetricFamily, gauges), (CounterMetricFamily, counters)):
            for name, value in values.items():
                metric = family(name, name, labels=list(self._labels))
                metric.add_metric(list(self._labels.values()), value)
                yield metric
        rejected = CounterMetricFamily(
            "vllm:admission_rejections", "Rejected requests.", labels=["model_name", "reason"]
        )
        rejected.add_metric([self.model, "max_num_queued_reqs"], self.rejections)
        yield rejected


def error(status: int, message: str, kind: str) -> JSONResponse:
    body = {"message": message, "type": kind, "param": None, "code": status}
    return JSONResponse({"error": body}, status_code=status)


def usage(req: Request) -> dict:
    return {
        "prompt_tokens": len(req.prompt),
        "completion_tokens": req.num_output,
        "total_tokens": len(req.tokens),
        "prompt_tokens_details": {"cached_tokens": req.num_cached_tokens},
    }


def create_app(worker: Worker, startup_delay_s: float = 0.0) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Uvicorn opens the port only after this, so a loading worker refuses
        # connections, as real vLLM does.
        await asyncio.sleep(startup_delay_s)
        worker.start()
        yield
        await worker.stop()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(EngineDeadError)
    async def engine_dead(*_):
        return error(500, "The engine has crashed.", "InternalServerError")

    @app.get("/health")
    async def health():
        return Response(status_code=200 if worker.healthy else 503)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(worker.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models():
        card = {
            "id": worker.model,
            "object": "model",
            "owned_by": "vllm",
            "max_model_len": worker.engine.config.max_model_len,
        }
        return {"object": "list", "data": [card]}

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, http: HttpRequest):
        if body.model != worker.model:
            return error(404, f"The model `{body.model}` does not exist.", "NotFoundError")
        prompt = encode_chat((m.role, m.text()) for m in body.messages)
        room = worker.engine.config.max_model_len - len(prompt)
        max_tokens = body.max_completion_tokens or body.max_tokens or room
        if room < 1 or max_tokens > room:
            return error(
                400,
                f"Maximum context length is {worker.engine.config.max_model_len} tokens; "
                f"the prompt uses {len(prompt)}.",
                "BadRequestError",
            )
        if worker.broken:
            return error(500, "This worker is broken on purpose.", "InternalServerError")
        if worker.is_full:
            worker.rejections += 1
            return error(503, "Request queue is full.", "ServiceUnavailableError")

        req = Request(prompt, max_tokens, body.ignore_eos)
        head = {
            "id": f"chatcmpl-{http.headers.get('X-Request-Id') or uuid.uuid4().hex}",
            "created": int(time.time()),
            "model": worker.model,
        }
        if body.stream:
            include_usage = bool(body.stream_options and body.stream_options.include_usage)
            return StreamingResponse(
                stream_chat(worker, req, head, include_usage), media_type="text/event-stream"
            )
        return await complete_chat(worker, req, head, http)

    return app


async def stream_chat(
    worker: Worker, req: Request, head: dict, include_usage: bool
) -> AsyncIterator[str]:
    head = head | {"object": "chat.completion.chunk"}

    def event(choices: list, **extra) -> str:
        return f"data: {json.dumps(head | {'choices': choices} | extra)}\n\n"

    def choice(delta: dict, reason: str | None = None) -> list:
        return [{"index": 0, "delta": delta, "finish_reason": reason}]

    first = True
    async for output in worker.generate(req):
        if first:
            yield event(choice({"role": "assistant", "content": ""}))
            first = False
        yield event(choice({"content": output.text}, output.finish_reason))
    if include_usage:
        yield event([], usage=usage(req))
    yield "data: [DONE]\n\n"


async def complete_chat(worker: Worker, req: Request, head: dict, http: HttpRequest) -> Response:
    async def collect() -> tuple[str, str]:
        parts = []
        async for output in worker.generate(req):
            parts.append(output.text)
        return "".join(parts), output.finish_reason

    async def disconnected() -> None:
        while (await http.receive())["type"] != "http.disconnect":
            pass

    # Stop generating if the client gives up.
    work = asyncio.create_task(collect())
    watch = asyncio.create_task(disconnected())
    try:
        await asyncio.wait({work, watch}, return_when=asyncio.FIRST_COMPLETED)
        if not work.done():
            return Response(status_code=499)
        text, reason = work.result()
    finally:
        work.cancel()
        watch.cancel()
    message = {"role": "assistant", "content": text}
    choices = [{"index": 0, "message": message, "finish_reason": reason}]
    return JSONResponse(
        head | {"object": "chat.completion", "choices": choices, "usage": usage(req)}
    )


def main() -> None:
    d = EngineConfig()
    p = argparse.ArgumentParser(prog="simworker", description="Run one simulated vLLM worker.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--model", default="sim-8b")
    p.add_argument("--startup-delay", type=float, default=0.0, help="cold start, in seconds")
    p.add_argument("--max-num-queued-reqs", type=int, help="reject beyond this many in flight")
    p.add_argument("--max-num-seqs", type=int, default=d.max_num_seqs)
    p.add_argument("--num-blocks", type=int, default=d.num_blocks, help="KV-cache size")
    p.add_argument("--max-model-len", type=int, default=d.max_model_len)
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--broken", action="store_true", help="look healthy but fail every request")
    a = p.parse_args()
    config = EngineConfig(
        max_num_seqs=a.max_num_seqs,
        num_blocks=a.num_blocks,
        max_model_len=a.max_model_len,
        enable_prefix_caching=not a.no_prefix_caching,
    )
    worker = Worker(a.model, config, a.max_num_queued_reqs)
    worker.broken = a.broken
    uvicorn.run(create_app(worker, a.startup_delay), host=a.host, port=a.port, log_level="warning")
