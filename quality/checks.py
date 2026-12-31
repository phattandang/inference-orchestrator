"""Automated checks for mistakes this project has already made once.

Each check guards one entry under "Fixed" in bad-patterns.md. The message says
what goes wrong and what to do instead, because whoever reads it (a person or
an agent) should fix the cause, not silence the check.

    uv run python quality/checks.py
"""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).parent.parent
FOLDERS = ("src", "tests", "benchmarks", "quality")

Problem = tuple[int, str]  # line number, message


def hidden_limits(tree: ast.AST, path: str) -> Iterator[Problem]:
    for call in _calls(tree):
        name, given = _name(call.func), {k.arg for k in call.keywords}
        if name.endswith("TCPConnector") and "limit" not in given:
            yield (
                call.lineno,
                "TCPConnector silently allows only 100 connections, so request 101 waits "
                "and looks like a slow worker. Pass limit=0, or the limit you really want.",
            )
        if (
            name.endswith("web.Application")
            and path.startswith("src/")
            and "client_max_size" not in given
        ):
            yield (
                call.lineno,
                "web.Application silently rejects bodies over 1 MB, which long prompts "
                "reach. Pass client_max_size.",
            )


def endless_waits(tree: ast.AST, path: str) -> Iterator[Problem]:
    if not path.startswith("src/gateway/"):
        return
    guarded = {
        id(inner)
        for call in _calls(tree)
        if _name(call.func).endswith(".until_lost")
        for argument in call.args
        for inner in ast.walk(argument)
    }
    for call in _calls(tree):
        name = _name(call.func)
        if id(call) not in guarded and (name.endswith("session.post") or ".content." in name):
            yield (
                call.lineno,
                f"{name}() waits forever if the worker hangs with its connection open. "
                "Wrap it in worker.until_lost(...), which gives up once health checks do.",
            )


def dropped_iterators(tree: ast.AST, path: str) -> Iterator[Problem]:
    for call in _calls(tree):
        if _name(call.func) != "next" or not call.args:
            continue
        inner = call.args[0]
        if isinstance(inner, ast.Call) and ".iter_" in _name(inner.func):
            yield (
                call.lineno,
                "The iterator is thrown away here, which makes httpx hang up. Keep it in "
                "a variable for as long as the stream should stay open.",
            )


VAGUE = {"Exception", "httpx.HTTPError", "httpx.TransportError", "aiohttp.ClientError"}


def vague_errors(tree: ast.AST, path: str) -> Iterator[Problem]:
    for call in _calls(tree):
        if _name(call.func) != "pytest.raises" or not call.args:
            continue
        for error in sorted({_name(n) for n in ast.walk(call.args[0])} & VAGUE):
            yield (
                call.lineno,
                f"{error} also covers timeouts, so this test would pass when the code hangs. "
                "Expect the exact error. For cut connections, use CUT_OFF from helpers.py.",
            )


CHECKS = (hidden_limits, endless_waits, dropped_iterators, vague_errors)


def check(source: str, path: str) -> list[str]:
    tree = ast.parse(source, path)
    problems = [(line, c.__name__, text) for c in CHECKS for line, text in c(tree, path)]
    return [f"{path}:{line}: [{name}] {text}" for line, name, text in sorted(problems)]


def check_project() -> list[str]:
    return [
        problem
        for folder in FOLDERS
        for file in sorted((ROOT / folder).rglob("*.py"))
        for problem in check(file.read_text("utf-8"), file.relative_to(ROOT).as_posix())
    ]


def _calls(tree: ast.AST) -> Iterator[ast.Call]:
    return (node for node in ast.walk(tree) if isinstance(node, ast.Call))


def _name(node: ast.AST) -> str:
    """The dotted name being called, such as "self.session.post"."""
    if isinstance(node, ast.Attribute):
        return f"{_name(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else "?"


if __name__ == "__main__":
    found = check_project()
    print("\n".join(found) or "No known bad patterns.")
    sys.exit(bool(found))
