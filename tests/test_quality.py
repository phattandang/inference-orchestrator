import json

import pytest

import checks
from scout import Scout

BUFFER = "# Bad patterns\n\n## Open\n\n## Rejected\n\n## Fixed\n\n| a | b |\n"
CODE = "x = 1\nwhile True:\n    pass\n"


def test_project_has_no_known_bad_patterns():
    assert checks.check_project() == []


@pytest.mark.parametrize(
    ("name", "path", "bad", "good"),
    [
        ("hidden_limits", "tests/a.py", "aiohttp.TCPConnector()", "aiohttp.TCPConnector(limit=0)"),
        ("hidden_limits", "src/a.py", "web.Application()", "web.Application(client_max_size=9)"),
        (
            "endless_waits",
            "src/gateway/a.py",
            "async def f(): await self.session.post(url)",
            "async def f(): await worker.until_lost(self.session.post(url))",
        ),
        (
            "endless_waits",
            "src/gateway/a.py",
            "async def f(): await upstream.content.readany()",
            "async def f(): await worker.until_lost(upstream.content.readany())",
        ),
        ("vague_errors", "tests/a.py", "pytest.raises(httpx.HTTPError)", "pytest.raises(CUT_OFF)"),
        ("dropped_iterators", "tests/a.py", "next(r.iter_lines())", "x = r.iter_lines(); next(x)"),
        ("copied_code", "tests/a.py", "s.bind(('127.0.0.1', 0))", "s.bind(('127.0.0.1', 8000))"),
        ("copied_code", "tests/a.py", "web.AppRunner(app)", "web.AppRunner(app, **RUN_OPTIONS)"),
        (
            "copied_code",
            "src/gateway/a.py",
            "web.run_app(app, handler_cancellation=True, **RUN_OPTIONS)",
            "web.run_app(app, port=1, **RUN_OPTIONS)",
        ),
        (
            "hidden_messages",
            "benchmarks/a.py",
            "subprocess.Popen(c, stderr=subprocess.DEVNULL)",
            "subprocess.Popen(c, stderr=log)",
        ),
        (
            "setup_in_raises",
            "tests/a.py",
            "with pytest.raises(E): x = start(); x.fail()",
            "x = start()\nwith pytest.raises(E): x.fail()",
        ),
        (
            "setup_in_raises",
            "tests/a.py",
            "with pytest.raises(E): next(lines)",
            "next(lines)\nwith pytest.raises(E):\n    for x in lines: pass",
        ),
    ],
)
def test_check_catches_the_bad_and_allows_the_good(name, path, bad, good):
    (problem,) = checks.check(bad, path)
    assert problem.startswith(f"{path}:1: [{name}] ")
    assert checks.check(good, path) == []


@pytest.fixture
def project(tmp_path):
    for folder in ("src", "quality"):
        (tmp_path / folder).mkdir()
    (tmp_path / "src" / "a.py").write_text(CODE)
    (tmp_path / "quality" / "bad-patterns.md").write_text(BUFFER)
    return tmp_path


def finding(quote="while True:", file="src/a.py", title="Endless loop") -> dict:
    return {"title": title, "harm": "never\nends", "check": "ast",
            "seen": [{"file": file, "quote": quote}]}  # fmt: skip


def scout(project, answer: dict, prompts: list | None = None) -> Scout:
    def ask(prompt: str) -> dict:
        if prompts is not None:
            prompts.append(prompt)
        return {"new": [], "again": []} | answer

    return Scout(project, ask)


def buffer(project) -> str:
    return (project / "quality" / "bad-patterns.md").read_text()


def test_findings_are_appended_in_order(project):
    scout(project, {"new": [finding(), finding("x = 1", title="Magic")]}).run()
    text = buffer(project)
    assert text.index("## Open") < text.index("### 1. Endless loop") < text.index("### 2. Magic")
    assert text.index("### 2. Magic") < text.index("## Rejected") < text.index("## Fixed")
    assert "`src/a.py:2` `while True:`" in text
    assert "- Harm: never ends\n" in text


@pytest.mark.parametrize(
    ("quote", "file"),
    [("while False:", "src/a.py"), ("", "src/a.py"), ("x", "src/no.py"), ("x", "../secret.txt")],
)
def test_made_up_code_is_rejected(project, quote, file):
    (project.parent / "secret.txt").write_text("x")
    assert "0 new" in scout(project, {"new": [finding(quote, file)]}).run()
    assert buffer(project) == BUFFER


def test_repeats_are_added_to_the_same_entry_once(project):
    scout(project, {"new": [finding()]}).run()
    (project / "src" / "b.py").write_text("while True:\n    pass\n")
    again = {"again": [{"number": 1, "seen": {"file": "src/b.py", "quote": "while True:"}}]}
    assert "1 seen again" in scout(project, again).run(now=True)
    (project / "src" / "c.py").write_text("")
    assert "0 seen again" in scout(project, again).run(now=True)
    text = buffer(project)
    assert text.count("### ") == 1
    assert text.count("- Seen") == 2


def test_scans_only_when_due_and_only_changed_files(project):
    prompts = []
    s = scout(project, {}, prompts)
    assert "scanned 1 files" in s.run()
    assert s.run(now=True) == "skipped: no code has changed"
    (project / "src" / "b.py").write_text("y = 2\n")
    assert "less than an hour" in s.run()
    assert "scanned 1 files" in s.run(now=True)
    assert "src/b.py" in prompts[-1] and "src/a.py" not in prompts[-1]


def test_failed_scan_changes_nothing_and_is_tried_again_later(project):
    def fail(_):
        raise RuntimeError("offline")

    s = Scout(project, fail)
    with pytest.raises(RuntimeError):
        s.run()
    assert buffer(project) == BUFFER
    assert "less than an hour" in s.run()
    assert json.loads(s.state.read_text())["files"] == {}
    assert "scanned 1 files" in scout(project, {}).run(now=True)


def test_buffer_without_a_rejected_list_is_reported(project):
    (project / "quality" / "bad-patterns.md").write_text("## Open\n\n## Fixed\n")
    with pytest.raises(RuntimeError, match="no '## Rejected' heading"):
        scout(project, {"new": [finding()]}).run()


def test_only_one_scan_at_a_time(project):
    inner = []

    def ask(_):
        inner.append(Scout(project, ask).run(now=True))
        return {"new": [], "again": []}

    Scout(project, ask).run()
    assert inner == ["skipped: another scan is running"]
