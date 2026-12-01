"""Automatic run logs: which script ran, then which ``file.py:function`` ran, in order.

Every script opens a log with :func:`run_log`. From then on, each function carrying the
:func:`traced` decorator writes one line when it is entered and one when it returns (or
raises), without any logging code inside the function. A log line has five columns::

    time | script | where | event | details

``where`` is ``script`` for the first and last line of a log and ``path/file.py:function``
for everything else. ``event`` is ``start``, ``end``, ``enter``, ``exit``, ``raised`` or
``note``. Only pipeline-level functions are traced; functions called once per simulator step
are not, so that logs stay readable and runs stay fast.
"""

from __future__ import annotations

import argparse
import functools
import inspect
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import IO, Any, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

# Repository root: file paths in the log are written relative to it.
ROOT = Path(__file__).resolve().parents[2]
# Longest text printed for one argument before it is cut.
MAX_VALUE_CHARS = 80
# Collections up to this many simple items are printed in full, longer ones as type[size].
MAX_ITEMS = 8

# Open logs, innermost last. Each entry is (script name, open file). A line is written to
# every open log, so an outer log also records what ran inside a nested one.
_ACTIVE: list[tuple[str, IO[str]]] = []


def _now() -> str:
    """Wall-clock time with milliseconds, the first column of every line."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _write(where: str, event: str, details: str) -> None:
    """Append one line to every open log and flush, so a crash loses nothing."""
    stamp = _now()
    for script, handle in _ACTIVE:
        handle.write(f"{stamp} | {script} | {where} | {event} | {details}\n")
        handle.flush()


def _git_hash() -> str:
    """Short hash of the checked-out commit, or ``unknown`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=False, timeout=5,
        )  # fmt: skip
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _location(filename: str, qualname: str) -> str:
    """``path/file.py:function`` with the path relative to the repository root."""
    try:
        relative = os.path.relpath(filename, ROOT)
    except ValueError:  # different drive on Windows
        relative = filename
    return f"{relative}:{qualname}"


def summarise(value: Any) -> str:
    """Short text for one argument or result: small values in full, large ones by size."""
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, (str, Path)):
        text = str(value)
        return text if len(text) <= MAX_VALUE_CHARS else text[: MAX_VALUE_CHARS - 3] + "..."
    if isinstance(value, (list, tuple, set, frozenset)):
        simple = all(isinstance(v, (str, int, float, bool)) for v in value)
        if simple and len(value) <= MAX_ITEMS:
            items = sorted(map(str, value)) if isinstance(value, (set, frozenset)) else value
            text = "[" + ",".join(map(str, items)) + "]"
            if len(text) <= MAX_VALUE_CHARS:
                return text
        return f"{type(value).__name__}[{len(value)}]"
    if isinstance(value, dict):
        return f"dict[{len(value)}]"
    if isinstance(value, argparse.Namespace):
        # parsed command-line arguments: show every option and its value
        fields = " ".join(f"{k}={summarise(v)}" for k, v in sorted(vars(value).items()))
        return f"Namespace({fields})"
    # Objects are named by their type; a ``name`` attribute (operators, domains) is added.
    name = getattr(value, "name", None)
    label = type(value).__name__
    return f"{label}({name})" if isinstance(name, str) else label


@contextmanager
def run_log(script: str, out_dir: str | Path, argv: Sequence[str] | None = None) -> Iterator[Path]:
    """Open ``<out_dir>/logs/<script>-<timestamp>.log`` for the duration of the block.

    The first line names the script, its arguments, the commit and the working directory;
    the last line says whether the block ended normally and how long it took.

    Args:
        script: Name of the script being run, e.g. ``verify``.
        out_dir: Folder of the run; the log goes into its ``logs`` subfolder.
        argv: Command-line arguments, recorded in the first line.

    Yields:
        Path of the log file.
    """
    folder = Path(out_dir) / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{script}-{stamp}.log"
    started = time.perf_counter()
    status = "ok"
    with open(path, "w", encoding="utf-8") as handle:
        _ACTIVE.append((script, handle))
        try:
            arguments = " ".join(argv) if argv is not None else " ".join(sys.argv[1:])
            _write(
                "script",
                "start",
                f"script={script} argv={arguments} commit={_git_hash()} cwd={os.getcwd()} "
                f"python={sys.version.split()[0]} pid={os.getpid()}",
            )
            yield path
        except BaseException as exc:
            status = f"failed ({type(exc).__name__})"
            raise
        finally:
            elapsed = time.perf_counter() - started
            _write("script", "end", f"status={status} elapsed={elapsed:.3f}s")
            _ACTIVE.pop()


def traced(fn: Callable[P, R]) -> Callable[P, R]:
    """Decorator: log entry and exit of ``fn`` as ``file.py:function`` while a log is open.

    The entry line lists the arguments in summarised form, the exit line the time taken and
    the summarised result. With no open log the function is called directly, at no cost.
    """
    where = _location(fn.__code__.co_filename, fn.__qualname__)
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if not _ACTIVE:  # no script opened a log: behave exactly like the bare function
            return fn(*args, **kwargs)
        try:
            bound = signature.bind(*args, **kwargs)
            shown = " ".join(
                f"{name}={summarise(value)}"
                for name, value in bound.arguments.items()
                if name not in ("self", "cls")
            )
        except TypeError:  # wrong arguments: let the call itself raise the real error
            shown = ""
        _write(where, "enter", shown)
        started = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            _write(where, "raised", f"{type(exc).__name__}: {exc}")
            raise
        elapsed = time.perf_counter() - started
        _write(where, "exit", f"{elapsed:.3f}s -> {summarise(result)}")
        return result

    return wrapper


def note(message: str) -> None:
    """Write a free-form line attributed to the function that calls ``note``."""
    if not _ACTIVE:
        return
    frame = sys._getframe(1)
    code = frame.f_code
    _write(_location(code.co_filename, code.co_qualname), "note", message)
