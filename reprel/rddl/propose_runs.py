"""Five separate proposal runs per operator for Taxi pickup and drop and Box World unlock.

    python -m reprel.rddl.propose_runs OUT [--runs 5] [--rounds 6]

As in the other domains: 4 candidates a round, the rule against solving features in the prompt,
no code of earlier candidates shown, and the ranking of ``taxi_propose.plain_rank``. Every prompt,
raw reply, answer and score is kept in OUT/<operator>/run<n>/r<round>. The model is asked with the
claude command line, without tools and in an empty folder. Its code is screened before it runs.
A round with scores is skipped, so an interrupted call can be repeated.

Fixed before the runs, on training data only: 6 rounds replace 3 if at least 5 of the 15 runs
clearly improve after round 3 (the pick becomes safe, or the share of training states without a
shared optimal action at least halves).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODULE = {"pickup": ("taxi_propose", ["--rule"]), "drop": ("taxi_propose", ["--rule"]),
          "unlock": ("bw_propose", ["--rule", "--plain"])}
BANNED = {"open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals",
          "vars", "input", "breakpoint", "type", "super", "format", "format_map"}
ASK = ["claude", "-p", "--model", "haiku", "--tools", "", "--setting-sources", "",
       "--strict-mcp-config", "--no-session-persistence"]


def screen(code: str) -> None:
    """No imports, classes, underscore names or banned names."""
    for n in ast.walk(ast.parse(code)):
        name = n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else ""
        if (isinstance(n, ast.Import | ast.ImportFrom | ast.Global | ast.ClassDef | ast.While)
                or name in BANNED or name.startswith("__")
                or (isinstance(n, ast.Attribute) and name.startswith("_"))):
            raise ValueError(f"not allowed: {type(n).__name__} {name}")


def parse(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    ans = json.loads(m[1] if m else text[text.index("{"):text.rindex("}") + 1])
    if not ans["candidates"] or not all(isinstance(c.get("phi"), list) for c in ans["candidates"]):
        raise ValueError("no candidates")
    for c in ans["candidates"]:
        for f in c["phi"] + c.get("psi", []):
            f["name"] = str(f["name"])
            screen(f["code"])
    return ans


def step(cmd: str, op: str, run: Path, r: int) -> None:
    module, extra = MODULE[op]
    subprocess.run([sys.executable, "-m", f"reprel.rddl.{module}", cmd, "--op", op, "--dir",
                    str(run), "--round", str(r), *extra], check=True, timeout=1800,
                   stdout=subprocess.DEVNULL)


def one_round(op: str, run: Path, r: int) -> None:
    rd = run / f"r{r}"
    if (rd / f"scores_{op}.json").exists():
        return
    step("prompt", op, run, r)
    prompt, t = (rd / f"prompt_{op}.txt").read_text(), time.time()
    for attempt in range(1, 4):
        with tempfile.TemporaryDirectory() as empty:
            p = subprocess.run(ASK, input=prompt, capture_output=True, text=True, cwd=empty,
                               timeout=900)
        (rd / f"reply_{op}_a{attempt}.txt").write_text(p.stdout + (
            f"\n[stderr]\n{p.stderr}" if p.returncode else ""))
        try:
            ans = parse(p.stdout)
            break
        except (ValueError, KeyError, SyntaxError, TypeError) as e:
            print(f"{op} {run.name} r{r} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
    else:
        raise RuntimeError(f"{op} {run.name} r{r}: no valid answer in 3 attempts")
    (rd / f"answer_{op}.json").write_text(json.dumps(ans, indent=1))
    step("eval", op, run, r)
    (rd / f"time_{op}.json").write_text(json.dumps({"s": time.time() - t, "attempts": attempt}))
    print(f"{op} {run.name} r{r} done", flush=True)


def chain(job: tuple[str, Path, int]) -> str:
    op, run, rounds = job
    try:
        for r in range(1, rounds + 1):
            one_round(op, run, r)
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{op} {run.name} FAILED: {e}"
    return f"{op} {run.name} ok"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    todo = [(op, out / op / f"run{n}", a.rounds) for n in range(a.runs) for op in MODULE]
    with ThreadPoolExecutor(a.jobs) as ex:
        ends = list(ex.map(chain, todo))
    print(*ends, sep="\n", flush=True)
    return int(any("FAILED" in e for e in ends))


if __name__ == "__main__":
    raise SystemExit(main())
