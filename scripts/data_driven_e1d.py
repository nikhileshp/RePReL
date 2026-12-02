"""Experiment E1d: the waiting loop of E1c, unchanged, on the stored rows of new seeds.

Domain type: deterministic (checked on the new rows by ``scripts/data_driven_e1b_rows.py``
before this script is run). The loop is ``run_waiting_loop`` as E1c ran it; this script only
feeds it the new logs and puts E1c's numbers next to the new ones.

    uv run python scripts/data_driven_e1d.py [--out results/data_driven/e1d] \
        [--e1c results/data_driven/e1c] [--seed-list 1000 ... 1009] [--workers 11]

Reads ``<out>/raw/`` and ``<e1c>/loop.json``; writes ``<out>/loop.json`` and ``<out>/loop.md``.
Exit code 1 if a prediction fails.
"""

# ruff: noqa: E501  (table rows and verdicts are kept on one line each)
from __future__ import annotations

import argparse
import json
import multiprocessing
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# The other scripts lie next to this one; running a script puts its folder on the import path.
from data_driven_e1 import P_AT
from data_driven_e1b import STARTS, spread, table_md
from data_driven_e1c import answer, loop_task

from reprel.data_driven.rows import OTHERS_ON_CELL
from reprel.logging.runlog import _git_hash, note, run_log, traced

PASSENGERS = (2, 3)


def numbers(found: list[dict[str, Any]], start: str, failing: bool) -> dict[str, Any]:
    """The numbers of one setting over its seeds."""
    right = set(answer(start, failing))
    firsts = [float(x["additions"][0]["step"]) for x in found if x["additions"]]
    hows = Counter(a["how"] for x in found for a in x["additions"])
    waits: Counter[str] = Counter()
    for x in found:
        waits.update(x["waits"])
    return {
        "first": spread(firsts, 0) if firsts else "none", "added_in": sum(bool(x["additions"]) for x in found),
        "direct": hows.get("direct", 0), "tested": hows.get("tested", 0),
        "wrong": [a["variable"] for x in found for a in x["additions"] if a["variable"] not in right],
        "left": sum(x["conflicts_left"] > 0 for x in found), "left_two": sum(x["conflicts_left_support_two"] > 0 for x in found),
        "final": sum(sorted(x["final"]) == sorted(answer(start, failing)) for x in found),
        "first_conflict": spread([float(x["first_conflict_support_two"]) for x in found if x["first_conflict_support_two"] is not None], 0) or "none",
        "waits": sum(waits.values()), "wait_reasons": "; ".join(f"{k}: {v}" for k, v in sorted(waits.items())) or "none",
    }  # fmt: skip


@traced
def run(out: Path, e1c: Path, seeds: list[int], workers: int) -> int:
    """Run the 180 loops on the new seeds and write the table with E1c's values in brackets."""
    started = time.monotonic()
    tasks = [
        (str(out), source, n, failing, seed)
        for source in ("b", "a")
        for n in PASSENGERS
        for failing in (True, False)
        for seed in seeds
    ]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        records = pool.map(loop_task, tasks, chunksize=1)
    (out / "loop.json").write_text(
        json.dumps({"git_hash": _git_hash(), "seeds": seeds, "records": records})
    )
    old = json.loads((e1c / "loop.json").read_text())["records"]
    lines = ["# E1d: the waiting loop of E1c on new seeds", "",
             f"Git hash `{_git_hash()}`; `uv run python scripts/data_driven_e1d.py {' '.join(sys.argv[1:])}`; seeds {seeds}. Domain type: deterministic. Verdicts come from the conflict rule; a blame marked \"tested\" was chosen by the test among several variables.", "",
             "E1c's values (seeds 0 to 9) are in brackets. `x/10` counts seeds.", ""]  # fmt: skip
    rows = []
    held = {k: True for k in ("w1", "w2", "w3", "w4", "w5", "w6")}
    wrong_total = 0
    for source in ("b", "a"):
        for n_pass in PASSENGERS:
            for failing in (True, False):
                for start in STARTS:
                    new = [
                        r["loops"][start]
                        for r in records
                        if (r["source"], r["passengers"], r["failure"]) == (source, n_pass, failing)
                    ]
                    before = [
                        r["loops"][start]
                        for r in old
                        if (r["source"], r["passengers"], r["failure"]) == (source, n_pass, failing)
                    ]
                    now, was = numbers(new, start, failing), numbers(before, start, failing)
                    wrong_total += len(now["wrong"])
                    rows.append([
                        "learner" if source == "b" else "random, cap 50", str(n_pass), "on" if failing else "off", start,
                        f"{now['added_in']}/10 [{was['added_in']}/10]", f"{now['first_conflict']} [{was['first_conflict']}]", f"{now['first']} [{was['first']}]",
                        f"{now['direct']} / {now['tested']} [{was['direct']} / {was['tested']}]",
                        f"{len(now['wrong'])} [{len(was['wrong'])}]" + (f": {', '.join(now['wrong'])}" if now["wrong"] else ""),
                        f"{now['left']}/10, {now['left_two']}/10 [{was['left']}/10, {was['left_two']}/10]", f"{now['final']}/10 [{was['final']}/10]",
                        f"{now['waits']} [{was['waits']}]: {now['wait_reasons']}",
                    ])  # fmt: skip
                    names = [[a["variable"] for a in x["additions"]] for x in new]
                    hows = [[a["how"] for a in x["additions"]] for x in new]
                    clean = all(x["conflicts_left"] == 0 for x in new) and now["final"] == len(new)
                    if start == "H" and failing:
                        good = (
                            all(
                                v == [OTHERS_ON_CELL] and h == ["direct"]
                                for v, h in zip(names, hows, strict=True)
                            )
                            and clean
                        )
                        key = "w1" if source == "b" else "w5"
                    elif start == "H":
                        good, key = all(not v for v in names), "w2" if source == "b" else "w5"
                    elif start == "N2":
                        good, key = all(not v for v in names), "w3"
                    else:
                        good, key = (
                            all(P_AT in v for v in names)
                            and not now["wrong"]
                            and now["final"] == len(new),
                            "w4",
                        )
                    held[key] &= good
                    held["w6"] &= not now["wrong"]
    lines += table_md(["source", "passengers", "failure", "start", "seeds with an addition", "step of the first conflict with support two", "step of the first addition", "additions: direct / tested",
                       "wrong variables added", "seeds with a cell with two outcomes left: any support, support two", "final set = known answer", "checks at which the loop waited (all seeds), by reason"], rows)  # fmt: skip
    lines += ["## Per seed: learner's log, failure on, start H (Claim A)", ""]
    rows = []
    for r in sorted(
        (r for r in records if r["source"] == "b" and r["failure"]),
        key=lambda r: (r["passengers"], r["seed"]),
    ):
        loop = r["loops"]["H"]
        first = (loop["additions"] or [None])[0]
        rows.append([str(r["passengers"]), str(r["seed"]), str(loop["first_conflict_support_two"]), str(first["step"]) if first else "none",
                     f"{first['variable']} ({first['how']}, support {first['support']})" if first else "none",
                     "; ".join(f"{a['variable']} at {a['step']} ({a['how']})" for a in loop["additions"][1:]) or "none", str(sum(loop["waits"].values())),
                     f"{loop['conflicts_left']} / {loop['conflicts_left_support_two']}", "yes" if sorted(loop["final"]) == sorted(answer("H", True)) else "no"])  # fmt: skip
    lines += table_md(["passengers", "seed", "step of the first conflict with support two", "step of the first addition", "blamed (how, support)", "later additions",
                       "checks at which the loop waited", "cells with two outcomes left, any / support two", "final set = known answer"], rows)  # fmt: skip
    tested = [[("learner" if r["source"] == "b" else "random"), str(r["passengers"]), "on" if r["failure"] else "off", str(r["seed"]), start, a["variable"], str(a["step"]), str(a["rows_tested"])]
              for r in records for start, loop in r["loops"].items() for a in loop["additions"] if a["how"] == "tested"]  # fmt: skip
    lines += ["## Every addition chosen by the test", ""] + table_md(
        [
            "source",
            "passengers",
            "failure",
            "seed",
            "start",
            "variable",
            "step",
            "rows the test ran on",
        ],
        tested or [["none", "", "", "", "", "", "", ""]],
    )
    texts = {
        "w1": "learner, failure on, start H: others:on_agent_cell by a direct blame, nothing else, no conflict left, final set = answer, in every seed",
        "w2": "learner, failure off, start H: nothing added", "w3": "start N2: nothing added, learner and random logs",
        "w4": "start positive control: at(P,Location) added, no wrong variable, final set = answer, learner and random logs",
        "w5": "random logs at cap 50, start H: as w1 with failure on and as w2 with failure off", "w6": f"no wrong variable in any of the {len(records) * len(STARTS)} loops ({wrong_total} added)",
    }  # fmt: skip
    for key, ok in held.items():
        line = f"Prediction {key} {'HELD' if ok else 'FAILED'}: {texts[key]}."
        lines.append(f"- {line}")
        note(line)
        print(line)
    seconds = [x["seconds"] for r in records for x in r["loops"].values()]
    lines += [
        "",
        f"Time per loop: mean {statistics.mean(seconds):.1f} s, largest {max(seconds):.1f} s. Wall time {time.monotonic() - started:.0f} s.",
        "",
    ]
    (out / "loop.md").write_text("\n".join(lines) + "\n")
    return 0 if all(held.values()) else 1


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e1d")
    parser.add_argument("--e1c", default="results/data_driven/e1c")
    parser.add_argument("--seed-list", type=int, nargs="*", default=list(range(1000, 1010)))
    parser.add_argument("--workers", type=int, default=11)
    args = parser.parse_args(argv)
    with run_log("data_driven_e1d", args.out, argv):
        return run(Path(args.out), Path(args.e1c), args.seed_list, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
