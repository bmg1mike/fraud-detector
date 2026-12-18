"""The operator docs stay runnable and consistent with the packaging.

- Every `fraud …` command in README.md and deploy/RUNBOOK.md parses against the real Typer CLI
  (argument parsing only, never invoked): code-block lines strictly, inline mentions leniently
  (a mention may omit required arguments, but every command and option it names must exist).
- Every documented `scripts/loadtest.py` invocation parses against the script's argparse parser.
- One uvicorn worker per container (Task 21 ruling) everywhere it is stated, and the acceptance
  load level is marked as a PLACEHOLDER (spec §14 peak TPS).
"""

from __future__ import annotations

import importlib.util
import re
import shlex
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
import typer
import typer.main

# Typer 0.29 vendors its own click: its exceptions are not the `click` package's.
from typer._click.exceptions import MissingParameter, NoArgsIsHelpError, UsageError

from fraud.cli import app

ROOT = Path(__file__).resolve().parents[2]
DOCS = [ROOT / "README.md", ROOT / "deploy" / "RUNBOOK.md"]
# Documented as NOT built (known gap H3): named in the docs on purpose, must not parse.
NOT_BUILT = {("thresholds", "recommend")}
FENCE = re.compile(r"^[ \t]*```[^\n]*\n(.*?)^[ \t]*```", re.M | re.S)  # also inside list items
INLINE = re.compile(r"`([^`\n]+)`")


def _plain(md: str) -> str:
    """Lower-case markdown text with emphasis removed and line wraps collapsed."""
    return " ".join(md.replace("**", "").split()).lower()


def _load_loadtest() -> ModuleType:
    spec = importlib.util.spec_from_file_location("loadtest", ROOT / "scripts" / "loadtest.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _code_lines(text: str) -> Iterator[str]:
    for block in FENCE.findall(text):
        joined = re.sub(r"\\\n\s*", " ", block)  # shell line continuations
        yield from (ln.strip() for ln in joined.splitlines() if ln.strip())


def _commands(tokens: list[str]) -> Iterator[tuple[str, list[str]]]:
    """('fraud', args) / ('loadtest', args) for each command in a shell line."""
    cmd: list[str] = []
    for tok in [*tokens, "&&"]:
        if tok not in {"&&", ";", "|", "||"}:
            cmd.append(tok)
            continue
        if cmd[:1] == ["fraud"]:
            yield "fraud", cmd[1:]
        elif cmd[:3] == ["uv", "run", "fraud"]:
            yield "fraud", cmd[3:]
        elif cmd[:2] == ["docker", "compose"] and "run" in cmd and "cli" in cmd:
            yield "fraud", cmd[cmd.index("cli", cmd.index("run")) + 1 :]
        elif any(t.endswith("scripts/loadtest.py") for t in cmd):
            i = next(i for i, t in enumerate(cmd) if t.endswith("scripts/loadtest.py"))
            if cmd[i + 1 : i + 2] and cmd[i + 1].startswith("-"):  # an invocation, not a mention
                yield "loadtest", cmd[i + 1 :]
        cmd = []


def _split(line: str) -> list[str] | None:
    if "() {" in line:  # the `fraud() { … }` shell helper definition
        return None
    try:
        return shlex.split(line, comments=True)
    except ValueError:
        return None


def documented(kind: str) -> list[tuple[str, bool, list[str]]]:
    """(where, strict, args) for every documented command of ``kind``."""
    out = []
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        for line in _code_lines(text):
            for k, args in _commands(_split(line) or []):
                if k == kind:
                    out.append((f"{doc.name}: {line}", True, args))
        for span in INLINE.findall(FENCE.sub("", text)):
            # `fraud audit show|replay` names two commands
            variants = [span]
            m = re.search(r"(\S+\|\S+)", span)
            if m and ("fraud" in span or " cli " in span):
                variants = [span.replace(m.group(1), alt) for alt in m.group(1).split("|")]
            for v in variants:
                for k, args in _commands(_split(v) or []):
                    if k == kind:
                        out.append((f"{doc.name}: `{v}`", False, args))
    return out


def _concrete(args: list[str], tmp: Path) -> list[str]:
    """Doc placeholders -> values the parser accepts (paths must exist, numbers be numbers)."""
    out: list[str] = []
    for i, a in enumerate(args):
        prev = args[i - 1] if i else ""
        if a.startswith("/") or re.search(r"\.(csv|ya?ml)$", a):
            p = tmp / Path(a).name
            p.touch()
            out.append(str(p))
        elif prev in {"--flag", "--block"} and not a.isdigit():
            out.append({"--flag": "10", "--block": "20"}[prev])
        elif re.fullmatch(r"YYYY-MM-\d\d", a):
            out.append(a.replace("YYYY-MM", "2026-01"))
        else:
            out.append(a)
    return out


def parse_fraud(args: list[str], *, strict: bool) -> tuple[str, ...]:
    """Parse like `fraud ARGS` without invoking anything; returns the command path."""
    cmd = typer.main.get_command(app)
    path: list[str] = []
    try:
        ctx = cmd.make_context("fraud", list(args))
        while hasattr(cmd, "resolve_command"):  # a command group
            rest = [*ctx._protected_args, *ctx.args]
            if not rest:
                break
            name, sub, rest = cmd.resolve_command(ctx, rest)
            assert name is not None and sub is not None
            path.append(name)
            cmd = sub
            ctx = cmd.make_context(name, rest, parent=ctx)
    except typer.Exit:  # --help
        pass
    except (MissingParameter, NoArgsIsHelpError):
        if strict:
            raise
    return tuple(path)


FRAUD_CASES = documented("fraud")
LOADTEST_CASES = documented("loadtest")


def test_docs_document_cli_commands() -> None:
    assert sum(strict for _, strict, _ in FRAUD_CASES) >= 25
    assert len(LOADTEST_CASES) >= 2


@pytest.mark.parametrize(("where", "strict", "args"), FRAUD_CASES, ids=[c[0] for c in FRAUD_CASES])
def test_documented_fraud_command_parses(
    where: str, strict: bool, args: list[str], tmp_path: Path
) -> None:
    head = tuple(a for a in args[:2] if not a.startswith("-"))
    if head in NOT_BUILT:
        with pytest.raises(UsageError):
            parse_fraud(args, strict=False)
        return
    parse_fraud(_concrete(args, tmp_path), strict=strict)


@pytest.mark.parametrize(
    ("where", "strict", "args"), LOADTEST_CASES, ids=[c[0] for c in LOADTEST_CASES]
)
def test_documented_loadtest_command_parses(where: str, strict: bool, args: list[str]) -> None:
    parser = _load_loadtest().build_parser()
    try:
        parser.parse_args(args)
    except SystemExit as e:  # --help exits 0; a parse error exits 2
        assert e.code == 0, f"{where}: argparse rejected {args}"


def test_parser_rejects_the_old_repeated_data_form(tmp_path: Path) -> None:
    """Guards the checker itself: the form RUNBOOK once documented must fail."""
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.touch()
    b.touch()
    with pytest.raises(UsageError):
        parse_fraud(["train", "--source", "sparkov", "--data", str(a), str(b)], strict=True)
    parse_fraud(["train", "--source", "sparkov", "--data", str(a), "--data", str(b)], strict=True)


def test_one_uvicorn_worker_per_container() -> None:
    dockerfile = (ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
    cmd = next(ln for ln in dockerfile.splitlines() if ln.startswith("CMD "))
    assert '"--workers", "1"' in cmd
    techstack = ROOT / "docs" / "techstack.md"  # git-ignored: present locally, not in CI
    for doc in [*DOCS, *([techstack] if techstack.exists() else [])]:
        text = _plain(doc.read_text(encoding="utf-8"))
        assert "one worker per container" in text or "one uvicorn worker per container" in text, doc
        assert "--workers 4" not in text and "several workers in production" not in text, doc


def test_acceptance_load_level_is_a_placeholder() -> None:
    src = (ROOT / "tests" / "acceptance" / "test_acceptance.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    for name in ("LOAD_REQUESTS", "LOAD_CONCURRENCY"):
        i = next(i for i, ln in enumerate(lines) if ln.startswith(f"{name} ="))
        context = "\n".join(lines[max(0, i - 6) : i + 1])
        assert "PLACEHOLDER" in context and "§14" in context, name
        assert f"FRAUD_ACCEPTANCE_{name}" in lines[i]
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        assert "FRAUD_ACCEPTANCE_LOAD_CONCURRENCY" in text, doc.name
        para = text[text.index("FRAUD_ACCEPTANCE_LOAD_CONCURRENCY") - 600 :][:1200]
        assert "PLACEHOLDER" in para and "peak TPS" in para, doc.name
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"met at ≤ ?4 concurrent requests per worker", readme)
    assert re.search(r"not (met )?at 10\+", readme)
    assert "replicas" in readme and "peak TPS" in readme
