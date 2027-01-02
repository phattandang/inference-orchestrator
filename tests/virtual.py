"""Plays traffic against a real policy and real engines without waiting.

Time is only a number here, so 40 seconds of traffic take a few seconds. There
is no HTTP: this takes the gateway's place.
"""

import heapq
from dataclasses import dataclass, field
from itertools import count

from gateway.registry import Worker
from gateway.routing import Policy, Route
from loadgen.report import percentile
from loadgen.workload import Session
from simworker.engine import Engine, EngineConfig, Request
from simworker.tokens import encode_chat


@dataclass(eq=False)
class Sent:
    session: Session
    turn: int
    messages: list[dict]
    route: Route
    sent_s: float
    ttft_s: float | None = None
    answer: list[str] = field(default_factory=list)


def play(policy: Policy, sessions: list[Session], duration_s: float, workers: int = 8):
    """Returns (TTFT p50 in s, TTFT p95 in s, cache hit rate), skipping the first quarter."""
    fleet = [Worker(f"http://w{i}") for i in range(workers)]
    engines = {w: Engine(EngineConfig()) for w in fleet}
    stepping: set[Worker] = set()
    open_requests: dict[Request, Sent] = {}
    done: list[tuple[Sent, Request]] = []
    events: list = []
    order = count()  # breaks ties, so events themselves are never compared

    def at(time: float, action, *args) -> None:
        heapq.heappush(events, (time, next(order), action, args))

    def send(now: float, session: Session, turn: int, messages: list[dict]) -> None:
        if now > duration_s:
            return
        messages = [*messages, {"role": "user", "content": session.turns[turn].text}]
        route = policy.choose({"model": "sim", "messages": messages}, fleet)
        route.opened()
        prompt = encode_chat((m["role"], m["content"]) for m in messages)
        request = Request(prompt, session.turns[turn].output_tokens, ignore_eos=True)
        open_requests[request] = Sent(session, turn, messages, route, now)
        engines[route.worker].add(request)
        start_step(now, route.worker)

    def start_step(now: float, worker: Worker) -> None:
        if worker not in stepping and engines[worker].num_unfinished:
            stepping.add(worker)
            result = engines[worker].step()
            at(now + result.duration_s, end_step, worker, result.outputs)

    def end_step(now: float, worker: Worker, outputs: list) -> None:
        stepping.discard(worker)
        for output in outputs:
            sent = open_requests[output.request]
            sent.answer.append(output.text)
            if sent.ttft_s is None:
                sent.ttft_s = now - sent.sent_s
                sent.route.prompt_read()
            if output.finish_reason:
                sent.route.closed()
                done.append((open_requests.pop(output.request), output.request))
                if sent.turn + 1 < len(sent.session.turns):
                    answer = {"role": "assistant", "content": "".join(sent.answer)}
                    pause = sent.session.turns[sent.turn + 1].think_s
                    messages = [*sent.messages, answer]
                    at(now + pause, send, sent.session, sent.turn + 1, messages)
        start_step(now, worker)

    for s in sessions:
        at(s.start_s, send, s, 0, [{"role": "system", "content": s.system}] if s.system else [])
    while events:
        now, _, action, args = heapq.heappop(events)
        action(now, *args)

    assert all(w.in_flight == w.unread_tokens == 0 for w in fleet)
    measured = [(s, r) for s, r in done if s.sent_s >= duration_s / 4]
    ttft = [s.ttft_s for s, _ in measured]
    cached = sum(r.num_cached_tokens for _, r in measured)
    prompts = sum(len(r.prompt) for _, r in measured)
    return percentile(ttft, 50), percentile(ttft, 95), cached / prompts
