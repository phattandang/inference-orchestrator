"""Plays a workload against a gateway in real time and records every request."""

import asyncio
import json
from dataclasses import dataclass, field

import aiohttp

from loadgen.workload import Session

REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=60)


@dataclass
class Record:
    start_s: float  # since the run began
    messages: list[dict]
    ok: bool = False
    error: str = ""
    worker: str = ""
    ttft_s: float = 0.0  # time to first token
    latency_s: float = 0.0  # time to the complete answer
    answer: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Run:
    records: list[Record] = field(default_factory=list)
    peak_in_flight: int = 0
    # How late the busiest moment made us send. If large, this program was the
    # bottleneck, not the system under test.
    max_send_delay_s: float = 0.0


async def play(url: str, model: str, sessions: list[Session], duration_s: float) -> Run:
    """Start sessions on schedule, and send no new requests after `duration_s`."""
    run = Run()
    loop = asyncio.get_running_loop()
    begin = loop.time()
    in_flight = 0

    async def play_session(http: aiohttp.ClientSession, session: Session) -> None:
        nonlocal in_flight
        messages = [{"role": "system", "content": session.system}] if session.system else []
        due = session.start_s
        for turn in session.turns:
            due += turn.think_s
            if due > duration_s:
                return
            await asyncio.sleep(begin + due - loop.time())
            run.max_send_delay_s = max(run.max_send_delay_s, loop.time() - begin - due)
            messages = [*messages, {"role": "user", "content": turn.text}]
            in_flight += 1
            run.peak_in_flight = max(run.peak_in_flight, in_flight)
            try:
                record = await send(http, url, model, messages, turn.output_tokens, begin)
            finally:
                in_flight -= 1
            run.records.append(record)
            if not record.ok:
                return
            messages = [*messages, {"role": "assistant", "content": record.answer}]
            due = loop.time() - begin

    # limit=0: the default allows only 100 connections at once.
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector, timeout=REQUEST_TIMEOUT) as http:
        async with asyncio.TaskGroup() as group:
            for session in sessions:
                group.create_task(play_session(http, session))
    run.records.sort(key=lambda r: r.start_s)
    return run


async def send(
    http: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: list[dict],
    output_tokens: int,
    begin: float,
) -> Record:
    loop = asyncio.get_running_loop()
    start = loop.time()
    record = Record(start - begin, messages)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": output_tokens,
        "ignore_eos": True,  # fixed lengths, so every run does the same work
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    received = bytearray()
    try:
        async with http.post(f"{url}/v1/chat/completions", json=payload) as r:
            record.worker = r.headers.get("X-Worker", "")
            async for chunk in r.content.iter_any():
                if not received:
                    record.ttft_s = loop.time() - start
                received += chunk
            record.latency_s = loop.time() - start
            if r.status != 200:
                record.error = f"HTTP {r.status}"
                return record
    except (aiohttp.ClientError, TimeoutError) as e:
        record.error = type(e).__name__
        return record
    _read_events(record, received.decode())
    return record


def _read_events(record: Record, stream: str) -> None:
    events = [line[6:] for line in stream.splitlines() if line.startswith("data: ")]
    if not events or events[-1] != "[DONE]":
        record.error = "incomplete answer"
        return
    parts = []
    for event in map(json.loads, events[:-1]):
        for choice in event["choices"]:
            parts.append(choice["delta"].get("content") or "")
        if usage := event.get("usage"):
            record.prompt_tokens = usage["prompt_tokens"]
            record.output_tokens = usage["completion_tokens"]
            details = usage.get("prompt_tokens_details") or {}
            record.cached_tokens = details.get("cached_tokens") or 0
    record.answer = "".join(parts)
    record.ok = True
