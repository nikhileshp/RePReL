"""The abstraction each of the five proposal runs of Taxi and Box World ends with.

    python -m reprel.rddl.proposal_picks        # writes results/<domain>/proposals/rule/picks.json

One rule for every domain (``taxi_propose.plain_rank``): the safe candidate with the fewest
abstract states; without a safe one, the candidate with the smallest share of training states
without a shared optimal action. EXCLUDED candidates solve the problem (Nick, Dec 22).
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable
from pathlib import Path

from . import bw_propose as bp
from . import taxi_propose as tp
from .bw_exact import OUT as BW
from .taxi_exact import OUT as TAXI

OPS = {"pickup": TAXI, "drop": TAXI, "pick_key": BW, "unlock": BW}
RUNS = range(5)
# the picks used: those after 3 rounds; to compare, "6", and either with
# "_error" (``error_rank``) or "_least" (``least_rank``)
ROUNDS = os.environ.get("ROUNDS", "3")
EXCLUDED: set[tuple[str, int, int, int]] = set()  # operator, run, round, index


def folder(op: str) -> Path:
    return OPS[op] / "proposals/rule"


def error_rank(h: dict) -> tuple:
    """Nick's rule of Dec 21: a safe candidate whose mean Q* error is at most DEV_MAX comes first,
    then the other safe ones, each by abstract states; without a safe one as ``plain_rank``."""
    tier, value = tp.plain_rank(h)
    return (tier, tier == 0 and h["result"]["mean_dev"] > tp.DEV_MAX, value)


def least_rank(h: dict) -> tuple:
    """Nick's rule of Dec 24: the safe candidate with the smallest mean Q* error, then the fewest
    abstract states; without a safe one as ``plain_rank``."""
    tier, value = tp.plain_rank(h)
    return (tier, value) if tier else (tier, round(h["result"]["mean_dev"], 6), value)


def pick(op: str, run: int, rounds: int, rows: tuple, rank: Callable = tp.plain_rank) -> dict:
    module = tp if OPS[op] == TAXI else bp
    hist = [h for h in tp.history(folder(op) / op / f"run{run}", op, lambda h: (h["round"],))
            if h["round"] <= rounds and "error" not in h["result"]
            and (op, run, h["round"], h["index"]) not in EXCLUDED]
    for h in hist:  # the Dec 22 runs of pick_key were scored before the share was added
        if "uncovered_share" not in h["result"]:
            h["result"] = module.score(op, h["cand"], *rows)
    best = min(hist, key=rank)
    return {**best, "result": {k: v for k, v in best["result"].items() if k != "examples"}}


@functools.cache
def picks(domain: str) -> dict:
    out = TAXI if domain == "taxi" else BW
    got = json.loads((out / "proposals/rule/picks.json").read_text())
    # pick_key was run for 3 rounds only
    return {n: got["3" + n[1:]] | ops for n, ops in got.items()}


def main() -> int:
    better = 0
    for out in (TAXI, BW):
        found: dict = {}
        for op in (o for o, f in OPS.items() if f == out):
            rows = (tp if out == TAXI else bp).load_rows(op)
            last = max(int(f.name[1:]) for f in (folder(op) / op / "run0").glob("r*"))
            for rounds in sorted({3, last}):
                for name, rank in (("", tp.plain_rank), ("_error", error_rank),
                                   ("_least", least_rank)):
                    got = [pick(op, n, rounds, rows, rank) for n in RUNS]
                    found.setdefault(f"{rounds}{name}", {})[op] = got
                    print(op, "after round", f"{rounds}{name}", *(
                        f"r{h['round']}c{h['index']} {h['result']['abstract_states']} states "
                        f"{h['result']['uncovered_share']:.2%} {h['result']['mean_dev']:.3f};"
                        for h in got), flush=True)
            if last > 3:
                for a, b in zip(found["3"][op], found[str(last)][op], strict=True):
                    x, y = a["result"]["uncovered_share"], b["result"]["uncovered_share"]
                    better += x > 0 and y <= x / 2
        (out / "proposals/rule/picks.json").write_text(json.dumps(found, indent=1, default=list))
    print("clearly better after the last round than after round 3:", better, "of 15 runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
