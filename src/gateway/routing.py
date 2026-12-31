"""Policies that decide which worker gets a request."""

from collections import Counter, OrderedDict
from collections.abc import Sequence
from typing import Protocol
from weakref import WeakKeyDictionary

from gateway.registry import Worker


class Policy(Protocol):
    def choose(self, request: dict, workers: Sequence[Worker]) -> Worker:
        """Pick one of `workers`, which is never empty."""
        ...

    def forget(self, worker: Worker) -> None:
        """A worker failed, so whatever it had cached may be gone."""
        ...


class RoundRobin:
    """Take turns, ignoring load and caches. The baseline to beat."""

    def __init__(self) -> None:
        self._turn: Counter[str] = Counter()  # per model, so models don't skew each other

    def choose(self, request: dict, workers: Sequence[Worker]) -> Worker:
        model = request["model"]
        worker = workers[self._turn[model] % len(workers)]
        self._turn[model] += 1
        return worker

    def forget(self, worker: Worker) -> None:
        pass


# About 64 tokens, or four of vLLM's cache blocks.
CHUNK_CHARS = 256
# How much text to remember per worker, about 65,000 tokens. It should be close
# to what the worker's own cache holds.
CHUNKS_PER_WORKER = 1024


class PrefixMatch:
    """Pick the worker that was sent the longest matching start of this prompt.

    The gateway cannot see the workers' caches. It remembers what it sent to
    each one and drops the oldest first, as vLLM does. A wrong guess only costs
    speed, never a wrong answer.

    Load is ignored, so one popular prompt can overload one worker.
    """

    def __init__(self, chunks_per_worker: int = CHUNKS_PER_WORKER) -> None:
        self._chunks_per_worker = chunks_per_worker
        # Chunk hashes, least recently used first. Weak, so that workers which
        # are gone for good do not pile up here.
        self._sent: WeakKeyDictionary[Worker, OrderedDict[int, None]] = WeakKeyDictionary()
        self._no_preference = RoundRobin()

    def choose(self, request: dict, workers: Sequence[Worker]) -> Worker:
        chunks = chunk_hashes(request, self._chunks_per_worker)
        matches = [self._match(worker, chunks) for worker in workers]
        longest = max(matches)
        best = [w for w, match in zip(workers, matches, strict=True) if match == longest]
        worker = best[0] if len(best) == 1 else self._no_preference.choose(request, best)
        self._remember(worker, chunks)
        return worker

    def forget(self, worker: Worker) -> None:
        self._sent.pop(worker, None)

    def _match(self, worker: Worker, chunks: list[int]) -> int:
        """How many leading chunks this worker was sent before."""
        sent = self._sent.get(worker, ())
        return next((i for i, chunk in enumerate(chunks) if chunk not in sent), len(chunks))

    def _remember(self, worker: Worker, chunks: list[int]) -> None:
        sent = self._sent.setdefault(worker, OrderedDict())
        # Last chunk first, so that the start of a prompt, which is the most
        # likely to be shared, is dropped last.
        for chunk in reversed(chunks):
            sent[chunk] = None
            sent.move_to_end(chunk)
        while len(sent) > self._chunks_per_worker:
            sent.popitem(last=False)


def chunk_hashes(request: dict, limit: int = CHUNKS_PER_WORKER) -> list[int]:
    """One hash for each of the prompt's first `limit` full chunks, covering all text up to there.

    Two requests share their first n hashes only if they start with the same n
    chunks. The gateway has no tokenizer, so it compares text instead of tokens.
    """
    # The parts of a request that decide which cached blocks vLLM can reuse, in
    # the order in which chat templates usually place them.
    parts = [request.get(key) for key in ("model", "cache_salt", "tools", "messages")]
    text = _leading_text(parts, limit * CHUNK_CHARS)
    hashes = []
    parent = 0
    for end in range(CHUNK_CHARS, len(text) + 1, CHUNK_CHARS):
        parent = hash((parent, text[end - CHUNK_CHARS : end]))
        hashes.append(parent)
    return hashes


def _leading_text(value: object, max_chars: int) -> str:
    """The first `max_chars` characters of the text in a piece of parsed JSON.

    Requests can be tens of megabytes, for example with images in them, and the
    gateway can do nothing else meanwhile. So this never touches the rest.
    """
    pieces: list[str] = []
    missing = max_chars
    todo = [value]  # a list instead of recursion, which deep nesting could break
    while todo and missing > 0:
        item = todo.pop()
        if isinstance(item, dict):
            todo.extend(x for key in reversed(item) for x in (item[key], key))
        elif isinstance(item, list):
            todo.extend(reversed(item))
        else:
            piece = (item if isinstance(item, str) else repr(item))[:missing] + "\0"
            pieces.append(piece)
            missing -= len(piece)
    return "".join(pieces)[:max_chars]


POLICIES = {"round-robin": RoundRobin, "prefix": PrefixMatch}
