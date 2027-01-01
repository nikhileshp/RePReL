"""Rounds 4 to 6 for drop with the loops and failures as the feedback, as
``../both_distances/both.py again`` does for the other domains: the corrected prompt's rounds 1 to 3
are copied, and a run stops at the first round with a candidate that has no loop or failure from the
training states in which a plan begins drop. At most 15 Haiku calls, unusable answers included
(Nick, January 1, 11:24 UTC).

    export LOOP_CAUSE=1 GRID_SAMPLED=1 PYTHONHASHSEED=0 WITH=taxifuel OMP_NUM_THREADS=1
    python results/studies/taxi_fuel/no_loop_rounds.py show RUN    # the prompt of round 4, no call
    python results/studies/taxi_fuel/no_loop_rounds.py ask [jobs]  # can be started again
"""

import fcntl
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from reprel.rddl import prompt_ablation as pa
from reprel.rddl import same_main as sm
from reprel.rddl import same_no_feedback as nf

nl, MOST, D, OP = sm.nl, 15, "taxifuel", "drop"
HOME = Path("results/studies/taxi_fuel")
OLD, NEW, NAME = HOME / "fixed_prompt", HOME / "no_loop_rounds", pa.tag(D, OP)


def ask(text: str, rd: Path) -> dict:
    """One answer. Every call counts, also one without a usable answer."""
    for attempt in range(1, 5):
        with (NEW / "calls.txt").open("a+") as h:
            fcntl.flock(h, fcntl.LOCK_EX)
            h.seek(0)
            if len(h.readlines()) >= MOST:
                raise RuntimeError(f"{MOST} calls are used")
            h.write(f"{rd.relative_to(NEW)} {attempt}\n")
        with tempfile.TemporaryDirectory() as empty:
            try:
                p = subprocess.run([*pa.ASK, "--output-format", "json"], input=text, text=True,
                                   capture_output=True, cwd=empty, timeout=900)
                (rd / f"reply_{NAME}_a{attempt}.json").write_text(p.stdout or p.stderr)
                return pa.parse(json.loads(p.stdout)["result"])
            except (ValueError, KeyError, SyntaxError, TypeError, AttributeError,
                    subprocess.TimeoutExpired) as e:
                print(f"{rd} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    raise RuntimeError("no usable answer in 4 calls")


def copy(n: int) -> Path:
    run = NEW / D / OP / "through" / f"run{n}"
    for r in ("r1", "r2", "r3"):
        if not (run / r).exists():
            shutil.copytree(OLD / D / OP / "through" / f"run{n}" / r, run / r,
                            ignore=shutil.ignore_patterns("reply_*", "no_loops_*"))
    return run


def chain(n: int) -> str:
    try:
        run, found = copy(n), []
        for r in range(4, 7):
            rd = run / f"r{r}"
            f = rd / f"answer_{NAME}.json"
            if not f.exists():
                text = nl.prompt(D, OP, run)
                rd.mkdir(parents=True, exist_ok=True)
                (rd / f"prompt_{NAME}.txt").write_text(text)
                f.write_text(json.dumps(ask(text, rd), indent=1))
            cands = json.loads(f.read_text())["candidates"]
            res = [nf.score(D, OP, c) for c in cands]
            (rd / f"scores_{NAME}.json").write_text(json.dumps(res, indent=1, default=list))
            found.append([None if "error" in x else round(sm._loops(  # noqa: SLF001
                ("feedback", D, n, OP, {"cand": c, "round": r, "index": i}))[1]["starts"], 4)
                for i, (c, x) in enumerate(zip(cands, res, strict=True))])
            if 0 in found[-1]:
                return f"FOUND run {n} in round {r}: {found}"
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"FAILED run {n}: {type(e).__name__}: {str(e)[:300]}"
    return f"NONE run {n}: {found}"


if __name__ == "__main__":
    nf.sr.use("through")
    nl.sd.setup(D)
    nf.ready(D, OP)
    nl.data(D, OP)
    if sys.argv[1] == "show":
        NEW = Path(tempfile.mkdtemp())
        print(nl.prompt(D, OP, copy(int(sys.argv[2]))))
    else:
        NEW.mkdir(parents=True, exist_ok=True)
        with mp.get_context("fork").Pool(int((sys.argv[2:] or [2])[0]), maxtasksperchild=1) as pool:
            for line in pool.imap_unordered(chain, range(5)):
                print(line, flush=True)
        print(len((NEW / "calls.txt").read_text().splitlines()), "calls", flush=True)
