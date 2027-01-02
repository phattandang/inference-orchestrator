"""Policies that decide which worker gets a request."""

from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from itertools import chain, islice
from typing import Protocol
from weakref import WeakKeyDictionary

from gateway.registry import Worker


@dataclass(eq=False)
class Route:
    """Where a request goes, and what the policy expects of it."""

    worker: Worker
    new_tokens: int = 0  # prompt tokens the worker must read; the rest is probably cached
    new_chunks: list[int] = field(default_factory=list)
    _unread: int = 0

    # Whoever sends the request calls these, to keep the worker's load up to date.

    def opened(self) -> None:
        self._unread = self.new_tokens
        self.worker.in_flight += 1
        self.worker.unread_tokens += self._unread

    def prompt_read(self) -> None:
        """The first output came, which means that the whole prompt has been read."""
        self.worker.unread_tokens -= self._unread
        self._unread = 0

    def closed(self) -> None:
        """The request is over, whether it was answered or not."""
        self.prompt_read()
        self.worker.in_flight -= 1


class Policy(Protocol):
    def choose(self, request: dict, workers: Sequence[Worker]) -> Route:
        """Pick one of `workers`, which is never empty."""
        ...

    def refused(self, route: Route) -> None:
        """The worker was full, so it never read this request."""
        ...

    def forget(self, worker: Worker) -> None:
        """A worker failed, so whatever it had cached may be gone."""
        ...


class RoundRobin:
    """Take turns, ignoring load and caches. The baseline to beat."""

    def __init__(self) -> None:
        self._turn: Counter[str] = Counter()  # per model, so models don't skew each other

    def choose(self, request: dict, workers: Sequence[Worker]) -> Route:
        model = request["model"]
        worker = workers[self._turn[model] % len(workers)]
        self._turn[model] += 1
        return Route(worker)

    def refused(self, route: Route) -> None:
        pass

    def forget(self, worker: Worker) -> None:
        pass


CHARS_PER_TOKEN = 4  # roughly right for English
CHUNK_CHARS = 256  # about four of vLLM's cache blocks
CHUNK_TOKENS = CHUNK_CHARS // CHARS_PER_TOKEN
# How much text to remember per worker, about 65,000 tokens. It should be close
# to what the worker's own cache holds.
CHUNKS_PER_WORKER = 1024
# The work of one open request besides reading its prompt, expressed in tokens
# to read. Nobody knows how long an answer will be, so all count the same.
OPEN_REQUEST_TOKENS = 150
# A guess. Images arrive as megabytes of text, which says nothing about their cost.
MEDIA_TOKENS = 1000
# Longer requests are cut off here, because nothing else runs while one is read.
MAX_PIECES = 50_000


def own_work(worker: Worker) -> float:
    """How busy a worker is, in tokens to read, judging by this gateway's own requests.

    This is only right while no other gateway sends requests to the worker.
    """
    return worker.unread_tokens + OPEN_REQUEST_TOKENS * worker.in_flight


def no_load(worker: Worker) -> float:
    return 0


class CacheAware:
    """Pick the worker with the least work to do before it can answer.

    That is the part of the prompt it does not have cached, plus its `load`. So
    a warm cache is used until the wait for it costs more than it saves.

    The gateway cannot see the workers' caches. It remembers what it sent to
    each one and drops the oldest first, as vLLM does. A wrong guess only costs
    speed, never a wrong answer.
    """

    def __init__(
        self, load: Callable[[Worker], float], chunks_per_worker: int = CHUNKS_PER_WORKER
    ) -> None:
        self._load = load
        self._chunks_per_worker = chunks_per_worker
        # Chunk hashes, least recently used first. Weak, so that workers which
        # are gone for good do not pile up here.
        self._sent: WeakKeyDictionary[Worker, OrderedDict[int, None]] = WeakKeyDictionary()
        self._no_preference = RoundRobin()

    def choose(self, request: dict, workers: Sequence[Worker]) -> Route:
        chunks, tokens = read_prompt(request, self._chunks_per_worker)
        matches = {w: self._match(w, chunks) for w in workers}
        new_tokens = {w: max(tokens - n * CHUNK_TOKENS, 0) for w, n in matches.items()}
        scores = {w: new_tokens[w] + self._load(w) for w in workers}
        lowest = min(scores.values())
        best = [w for w in workers if scores[w] == lowest]
        worker = best[0] if len(best) == 1 else self._no_preference.choose(request, best).worker
        self._remember(worker, chunks)
        return Route(worker, new_tokens[worker], chunks[matches[worker] :])

    def refused(self, route: Route) -> None:
        sent = self._sent.get(route.worker, {})
        for chunk in route.new_chunks:
            sent.pop(chunk, None)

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


def read_prompt(request: dict, max_chunks: int = CHUNKS_PER_WORKER) -> tuple[list[int], int]:
    """A hash for each of the prompt's first full chunks, and its estimated length in tokens.

    Each hash covers all the text up to there, so two requests share their first
    n hashes only if they start with the same n chunks. The gateway has no
    tokenizer, so it compares text instead of tokens.
    """
    # The parts of a request that decide which cached blocks vLLM can reuse, in
    # the order in which chat templates usually place them.
    parts = [request.get(key) for key in ("model", "cache_salt", "tools", "messages")]
    max_chars = max_chunks * CHUNK_CHARS
    pieces: list[str] = []
    missing = max_chars
    tokens = 0.0
    for text, text_tokens in islice(_texts(parts), MAX_PIECES):
        tokens += text_tokens
        if missing > 0:
            # Never copies more than needed: requests can be tens of megabytes.
            pieces.append(text[:missing] + "\0")
            missing -= len(pieces[-1])
    start = "".join(pieces)[:max_chars]
    hashes = []
    parent = 0
    for end in range(CHUNK_CHARS, len(start) + 1, CHUNK_CHARS):
        parent = hash((parent, start[end - CHUNK_CHARS : end]))
        hashes.append(parent)
    return hashes, round(tokens)


def _texts(value: object) -> Iterator[tuple[str, float]]:
    """Every piece of text in some parsed JSON, with its estimated tokens."""
    # Instead of recursion, which deep nesting could break. The flag is set
    # inside images, audio and video.
    todo: list[tuple[Iterator, bool]] = [(iter([value]), False)]
    while todo:
        items, in_media = todo[-1]
        for item in items:
            if isinstance(item, dict):
                kind = item.get("type")
                media = isinstance(kind, str) and kind.startswith(
                    ("image", "audio", "input_audio", "video")
                )
                if media and not in_media:
                    yield "", MEDIA_TOKENS
                todo.append((chain.from_iterable(item.items()), media or in_media))
                break
            if isinstance(item, list):
                todo.append((iter(item), in_media))
                break
            text = item if isinstance(item, str) else repr(item)
            yield text, 0 if in_media else len(text) / CHARS_PER_TOKEN
        else:
            todo.pop()


POLICIES: dict[str, Callable[[], Policy]] = {
    "round-robin": RoundRobin,
    "prefix": partial(CacheAware, no_load),
    "balanced": partial(CacheAware, own_work),
}
DEFAULT_POLICY = "balanced"
