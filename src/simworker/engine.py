"""vLLM's scheduling loop, with a cost formula in place of the GPU.

Each call to `step()` is one forward pass. It decides which requests get
tokens, updates KV-cache memory, and reports how long the pass would take. It
never sleeps or reads a clock, so tests are fast and repeatable; `server.py`
does the waiting.
"""

from collections import deque
from dataclasses import dataclass, field

from simworker.blocks import BlockPool
from simworker.tokens import Generator


@dataclass(frozen=True)
class EngineConfig:
    # vLLM defaults.
    block_size: int = 16
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 2048
    enable_prefix_caching: bool = True

    # Placeholder numbers, loosely an 8B model on one 24 GB GPU. They are
    # guesses until calibrated against real vLLM (phase 5).
    num_blocks: int = 4096
    max_model_len: int = 16384
    step_base_s: float = 0.010
    prefill_s_per_token: float = 0.0001
    decode_s_per_seq: float = 0.0002
    mean_output_tokens: int = 150

    def __post_init__(self) -> None:
        # Otherwise one long request could never fit and would block the queue.
        if self.num_blocks * self.block_size < self.max_model_len:
            raise ValueError("KV cache is too small to hold one max_model_len request")


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_tokens: int
    ignore_eos: bool = False

    tokens: list[int] = field(init=False)  # prompt + output so far
    num_computed: int = 0  # leading tokens already in the KV cache
    blocks: list[int] = field(default_factory=list)
    hashes: list[int] = field(default_factory=list)  # one per full block
    num_cached_tokens: int = 0  # prompt tokens served from the prefix cache
    num_preemptions: int = 0
    generator: Generator | None = None

    def __post_init__(self) -> None:
        self.tokens = list(self.prompt)

    @property
    def num_output(self) -> int:
        return len(self.tokens) - len(self.prompt)


@dataclass(frozen=True)
class Output:
    request: Request
    text: str
    finish_reason: str | None


@dataclass(frozen=True)
class StepResult:
    duration_s: float
    outputs: list[Output]
    prefill_tokens: int
    decode_seqs: int


class Engine:
    def __init__(self, config: EngineConfig):
        self.config = config
        self.pool = BlockPool(config.num_blocks, config.enable_prefix_caching)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        # Lifetime counters, exported as Prometheus metrics.
        self.prefix_queries = 0
        self.prefix_hits = 0
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.preemptions = 0

    @property
    def num_unfinished(self) -> int:
        return len(self.waiting) + len(self.running)

    def add(self, req: Request) -> None:
        if not req.prompt or req.max_tokens < 1:
            raise ValueError("a request needs a prompt and at least one output token")
        if len(req.prompt) + req.max_tokens > self.config.max_model_len:
            raise ValueError("prompt plus max_tokens exceeds max_model_len")
        req.generator = Generator(req.prompt, self.config.mean_output_tokens)
        self.waiting.append(req)

    def abort(self, req: Request) -> None:
        """Drop a request, e.g. because its client disconnected."""
        if req in self.running:
            self.running.remove(req)
            self._free(req)
        elif req in self.waiting:
            self.waiting.remove(req)

    def step(self) -> StepResult:
        scheduled = self._schedule()
        prefill_tokens = decode_seqs = 0
        outputs = []
        for req, n in scheduled:
            if req.num_output and n == 1:
                decode_seqs += 1
            else:
                prefill_tokens += n
            req.num_computed += n
            if req.num_computed == len(req.tokens):
                outputs.append(self._generate(req))
        duration = (
            self.config.step_base_s
            + prefill_tokens * self.config.prefill_s_per_token
            + decode_seqs * self.config.decode_s_per_seq
        )
        return StepResult(duration, outputs, prefill_tokens, decode_seqs)

    def _schedule(self) -> list[tuple[Request, int]]:
        """Share out this step's token budget: running requests, then waiting."""
        budget = self.config.max_num_batched_tokens
        scheduled: list[tuple[Request, int]] = []
        preempted = False

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(len(req.tokens) - req.num_computed, budget)
            if self._reserve(req, n):
                scheduled.append((req, n))
                budget -= n
                i += 1
            else:
                # Out of memory: evict the newest request, possibly `req`.
                self._preempt(self.running.pop())
                preempted = True

        # Admitting new work right after a preemption would only cause another.
        while (
            not preempted
            and self.waiting
            and budget > 0
            and len(self.running) < self.config.max_num_seqs
        ):
            req = self.waiting[0]
            if not self._admit(req):
                break
            self.waiting.popleft()
            self.running.append(req)
            n = min(len(req.tokens) - req.num_computed, budget)
            if not self._reserve(req, n):
                raise RuntimeError("admitted a request that does not fit")
            scheduled.append((req, n))
            budget -= n
        return scheduled

    def _admit(self, req: Request) -> bool:
        """Attach cached prefix blocks if the whole request fits in memory."""
        size = self.config.block_size
        # The last token is always recomputed: its result picks the next token.
        max_hit = (len(req.tokens) - 1) // size
        hit = self.pool.lookup(self._hashes(req, max_hit))
        needed = -(-len(req.tokens) // size) - len(hit)
        if needed > self.pool.num_free_after_acquiring(hit):
            return False
        self.pool.acquire(hit)
        req.blocks = hit
        req.num_computed = len(hit) * size
        if req.num_preemptions == 0:
            req.num_cached_tokens = req.num_computed
            self.prompt_tokens += len(req.prompt)
            if self.config.enable_prefix_caching:
                self.prefix_queries += len(req.prompt)
                self.prefix_hits += req.num_computed
        return True

    def _reserve(self, req: Request, n: int) -> bool:
        """Ensure `req` has memory for its next `n` tokens."""
        size = self.config.block_size
        end = req.num_computed + n
        needed = -(-end // size) - len(req.blocks)
        if needed > self.pool.num_free:
            return False
        if needed > 0:
            req.blocks.extend(self.pool.allocate(needed))
        # Like vLLM, publish full blocks now so requests later in the same
        # step can share them.
        full = end // size
        hashes = self._hashes(req, full)
        for i in range(req.num_computed // size, full):
            self.pool.register(req.blocks[i], hashes[i])
        return True

    def _hashes(self, req: Request, count: int) -> list[int]:
        """Hashes of the first `count` blocks, each covering all tokens before it."""
        size = self.config.block_size
        while len(req.hashes) < count:
            i = len(req.hashes)
            parent = req.hashes[-1] if req.hashes else 0
            req.hashes.append(hash((parent, *req.tokens[i * size : (i + 1) * size])))
        return req.hashes[:count]

    def _generate(self, req: Request) -> Output:
        token, text, wants_stop = req.generator.next()
        req.tokens.append(token)
        self.generation_tokens += 1
        reason = None
        if wants_stop and not req.ignore_eos:
            reason = "stop"
        elif req.num_output >= req.max_tokens:
            reason = "length"
        if reason:
            self.running.remove(req)
            self._free(req)
        return Output(req, text, reason)

    def _preempt(self, req: Request) -> None:
        """Take back a request's memory; it recomputes when it is readmitted."""
        self._free(req)
        req.num_preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(req)

    def _free(self, req: Request) -> None:
        self.pool.release(req.blocks)
        req.blocks = []
        req.num_computed = 0
