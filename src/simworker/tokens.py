"""A stand-in tokenizer and "model".

Only one property of real tokenization matters here: the same text prefix must
always give the same token prefix. Four characters per token is roughly right
for English.
"""

import zlib
from collections.abc import Iterable, Sequence

CHARS_PER_TOKEN = 4
_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def encode(text: str) -> list[int]:
    return [
        zlib.crc32(text[i : i + CHARS_PER_TOKEN].encode("utf-8", "surrogatepass"))
        for i in range(0, len(text), CHARS_PER_TOKEN)
    ]


def encode_chat(messages: Iterable[tuple[str, str]]) -> list[int]:
    """Render (role, content) messages the way a chat template would.

    Each message is encoded separately, so a reply sent back as conversation
    history produces the same tokens the worker generated.
    """
    tokens: list[int] = []
    for role, content in messages:
        tokens.append(zlib.crc32(f"<|{role}|>".encode()))
        tokens.extend(encode(content))
        tokens.append(zlib.crc32(b"<|end|>"))
    tokens.append(zlib.crc32(b"<|assistant|>"))
    return tokens


class Generator:
    """Produces fake output that depends only on the tokens so far.

    Like a real model at temperature 0, the same prompt gives the same answer
    on every worker.
    """

    def __init__(self, prompt: Sequence[int], mean_output_tokens: int):
        self._mean = mean_output_tokens
        self._state = hash(tuple(prompt))

    def next(self) -> tuple[int, str, bool]:
        """Return (token id, text, whether the model wants to stop here)."""
        n = self._state & 0xFFFFFFFFFFFFFFFF
        letters = []
        for _ in range(CHARS_PER_TOKEN - 1):
            n, i = divmod(n, len(_ALPHABET))
            letters.append(_ALPHABET[i])
        text = "".join(letters) + " "
        token = zlib.crc32(text.encode())
        self._state = hash((self._state, token))
        return token, text, n % self._mean == 0
