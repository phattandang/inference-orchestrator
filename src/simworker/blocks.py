"""KV-cache memory: fixed-size blocks, reference counts, and an LRU prefix cache.

Mirrors vLLM's block pool. A finished request's blocks become free but keep
their contents, so a later request with the same prefix can reuse them until
the memory is needed for something else.
"""

from collections import OrderedDict
from collections.abc import Iterable, Sequence


class BlockPool:
    def __init__(self, num_blocks: int, enable_prefix_caching: bool = True):
        self.num_blocks = num_blocks
        self.enable_prefix_caching = enable_prefix_caching
        self._refs = [0] * num_blocks
        self._hash_of: list[int | None] = [None] * num_blocks
        self._cached: dict[int, int] = {}  # prefix hash -> block id
        # Unreferenced blocks, next to be reused first.
        self._free: OrderedDict[int, None] = OrderedDict.fromkeys(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def usage(self) -> float:
        """Fraction of blocks in active use. Reusable cached blocks count as free."""
        return 1.0 - len(self._free) / self.num_blocks

    def lookup(self, hashes: Iterable[int]) -> list[int]:
        """Blocks holding the longest cached prefix of `hashes`."""
        hit = []
        for h in hashes:
            block = self._cached.get(h)
            if block is None:
                break
            hit.append(block)
        return hit

    def num_free_after_acquiring(self, blocks: Sequence[int]) -> int:
        return len(self._free) - sum(self._refs[b] == 0 for b in blocks)

    def acquire(self, blocks: Iterable[int]) -> None:
        for b in blocks:
            if self._refs[b] == 0:
                del self._free[b]
            self._refs[b] += 1

    def allocate(self, n: int) -> list[int]:
        """Take `n` blocks, evicting the least recently used cached contents."""
        if n > len(self._free):
            raise ValueError(f"need {n} blocks, only {len(self._free)} free")
        blocks = []
        for _ in range(n):
            b, _ = self._free.popitem(last=False)
            old_hash = self._hash_of[b]
            if old_hash is not None:
                del self._cached[old_hash]
                self._hash_of[b] = None
            self._refs[b] = 1
            blocks.append(b)
        return blocks

    def register(self, block: int, prefix_hash: int) -> None:
        """Make a full block reusable. The first block with a given hash wins."""
        if self.enable_prefix_caching and prefix_hash not in self._cached:
            self._cached[prefix_hash] = block
            self._hash_of[block] = prefix_hash

    def release(self, blocks: Sequence[int]) -> None:
        # Tail first, so the start of a prefix (the most shareable part)
        # outlives its end.
        for b in reversed(blocks):
            self._refs[b] -= 1
            if self._refs[b] == 0:
                self._free[b] = None
