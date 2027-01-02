"""Decides what traffic to send. The same seed always gives the same traffic."""

import random
from dataclasses import dataclass

CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class Scenario:
    """One kind of traffic. Pairs are (min, max); lengths are in tokens."""

    description: str
    sessions_per_s: float
    turns: tuple[int, int]  # requests per session, each building on the last
    tenants: int  # customers, each with its own fixed instructions
    system_tokens: int  # length of those instructions
    user_tokens: tuple[int, int]
    output_tokens: tuple[int, int]
    think_s: float  # average pause between an answer and the next request
    also: "Scenario | None" = None  # sent at the same time


SCENARIOS = {
    "chat": Scenario(
        "people chatting; short instructions, growing conversations",
        sessions_per_s=3.0,
        turns=(2, 6),
        tenants=10,
        system_tokens=500,
        user_tokens=(20, 150),
        output_tokens=(80, 250),
        think_s=1.0,
    ),
    "agents": Scenario(
        "AI agents; long shared instructions, many quick steps",
        sessions_per_s=3.0,
        turns=(4, 10),
        tenants=20,
        system_tokens=3000,
        user_tokens=(100, 600),
        output_tokens=(20, 120),
        think_s=0.3,
    ),
    "documents": Scenario(
        "one-off document summaries; nothing shared, so caching cannot help",
        sessions_per_s=12.0,
        turns=(1, 1),
        tenants=0,
        system_tokens=0,
        user_tokens=(1500, 3500),
        output_tokens=(80, 200),
        think_s=0.0,
    ),
    "same-prompt": Scenario(
        "agents that all share one set of instructions, so every request wants the same worker",
        sessions_per_s=4.0,
        turns=(4, 10),
        tenants=1,
        system_tokens=3000,
        user_tokens=(100, 600),
        output_tokens=(20, 120),
        think_s=0.3,
    ),
    "mixed": Scenario(
        "short chats next to very long documents, so counting requests says little about load",
        sessions_per_s=2.0,
        turns=(2, 6),
        tenants=10,
        system_tokens=500,
        user_tokens=(20, 150),
        output_tokens=(80, 250),
        think_s=1.0,
        also=Scenario(
            "the documents",
            sessions_per_s=4.0,
            turns=(1, 1),
            tenants=0,
            system_tokens=0,
            user_tokens=(6000, 12000),
            output_tokens=(80, 200),
            think_s=0.0,
        ),
    ),
}


@dataclass(frozen=True)
class Turn:
    text: str
    output_tokens: int
    think_s: float  # pause before sending; zero for the first turn


@dataclass(frozen=True)
class Session:
    start_s: float
    system: str | None
    turns: list[Turn]


def make_sessions(scenario: Scenario, duration_s: float, seed: int) -> list[Session]:
    rng = random.Random(seed)
    systems = [_text(rng, scenario.system_tokens) for _ in range(scenario.tenants)]
    # A few customers send most of the traffic, as is usual in practice.
    popularity = [1 / (rank + 1) for rank in range(scenario.tenants)]
    sessions = []
    # Random gaps between independent arrivals (a Poisson process).
    now = rng.expovariate(scenario.sessions_per_s)
    while now < duration_s:
        turns = [
            Turn(
                _text(rng, rng.randint(*scenario.user_tokens)),
                rng.randint(*scenario.output_tokens),
                rng.expovariate(1 / scenario.think_s) if i else 0.0,
            )
            for i in range(rng.randint(*scenario.turns))
        ]
        system = rng.choices(systems, popularity)[0] if systems else None
        sessions.append(Session(now, system, turns))
        now += rng.expovariate(scenario.sessions_per_s)
    if scenario.also is not None:
        sessions += make_sessions(scenario.also, duration_s, seed + 1000)
        sessions.sort(key=lambda s: s.start_s)
    return sessions


def _text(rng: random.Random, tokens: int) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz     "
    return "".join(rng.choices(letters, k=tokens * CHARS_PER_TOKEN))
