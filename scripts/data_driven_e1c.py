"""Experiment E1c: the loop of E1b part e again, with the waiting rule; and one cell's rows.

Domain type: deterministic (checked in E1b step 0 on the same stored rows). No new
environment data: the stored rows of E1b are read.

    uv run python scripts/data_driven_e1c.py --what loop|cell \
        [--out results/data_driven/e1c] [--e1b results/data_driven/e1b] [--workers 11]

``loop`` writes ``<out>/loop.json`` and ``<out>/loop.md``; ``cell`` writes ``<out>/cell.md``
and ``<out>/cell.json``.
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

import numpy as np

# The other scripts lie next to this one; running a script puts its folder on the import path.
from data_driven_e1 import OPERATOR, P_AT, P_IN, TAXI_AT
from data_driven_e1b import ANSWER_ON, STARTS, lifted, spread, table_md

from reprel.data_driven.coded_check import View
from reprel.data_driven.loop import cell_codes, run_waiting_loop
from reprel.data_driven.rows import OTHERS_ON_CELL
from reprel.data_driven.stored import load_rows
from reprel.logging.runlog import _git_hash, note, run_log, traced

SEEDS = range(10)
PASSENGERS = (2, 3)
ANSWER_OFF = (TAXI_AT, P_AT, P_IN)
CELL = ("l_7_0", "l_0_0")


def log_name(source: str, passengers: int, failing: bool, seed: int) -> str:
    """File name of a stored log."""
    label = "on" if failing else "off"
    return (
        f"a_{passengers}_50_{seed}_{label}"
        if source == "a"
        else f"b_{passengers}_{str(failing).lower()}_{seed}"
    )


def loop_task(task: tuple[str, str, int, bool, int]) -> dict[str, Any]:
    """The waiting loop from the three starts on the in-scope rows of one log."""
    e1b, source, passengers, failing, seed = task
    table, arrays, _ = load_rows(Path(e1b) / "raw" / log_name(source, passengers, failing, seed))
    record: dict[str, Any] = {
        "source": source,
        "passengers": passengers,
        "failure": failing,
        "seed": seed,
        "loops": {},
    }
    base = [4, int(source == "b"), passengers, int(failing), seed]
    for position, (start, kept) in enumerate(STARTS.items()):
        started = time.monotonic()
        record["loops"][start] = run_waiting_loop(
            table, arrays, arrays["scope"], kept, lifted(table), OPERATOR, [*base, position]
        )
        record["loops"][start]["seconds"] = round(time.monotonic() - started, 1)
    return record


def answer(start: str, failing: bool) -> list[str]:
    """The known answer of a setting (from N2 the set stays N2)."""
    return list(ANSWER_ON) if failing or start == "N2" else list(ANSWER_OFF)


def loops(out: Path, e1b: Path, workers: int) -> list[str]:
    """Run the 180 loops and compare with E1b part e."""
    tasks = [
        (str(e1b), source, n, failing, seed)
        for source in ("b", "a")
        for n in PASSENGERS
        for failing in (True, False)
        for seed in SEEDS
    ]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        records = pool.map(loop_task, tasks, chunksize=1)
    old = {
        (r["source"], r["passengers"], r["failure"], r["seed"]): r
        for r in json.loads((e1b / "part_e.json").read_text())["records"]
    }
    (out / "loop.json").write_text(json.dumps({"git_hash": _git_hash(), "records": records}))
    lines = ["# E1c: the waiting loop on the stored rows", "",
             f"Git hash `{_git_hash()}`; `uv run python scripts/data_driven_e1c.py {' '.join(sys.argv[1:])}`. Domain type: deterministic. Verdicts come from the conflict rule; a blame marked \"tested\" was chosen by the test among several variables.", "",
             "E1b values are in brackets. Delay = step of the first addition in E1c minus that step in E1b, per seed, where both added something.", ""]  # fmt: skip
    rows = []
    held = {k: True for k in ("w1", "w2", "w3", "w4", "w5", "w6")}
    wrong_total = 0
    for source in ("b", "a"):
        for n_pass in PASSENGERS:
            for failing in (True, False):
                recs = sorted(
                    (
                        r
                        for r in records
                        if (r["source"], r["passengers"], r["failure"]) == (source, n_pass, failing)
                    ),
                    key=lambda r: r["seed"],
                )
                for start in STARTS:
                    new = [r["loops"][start] for r in recs]
                    before = [
                        old[(source, n_pass, failing, r["seed"])]["loops"][start] for r in recs
                    ]
                    right = set(answer(start, failing))

                    def summary(
                        found: list[dict[str, Any]],
                        right: set[str] = right,
                        start: str = start,
                        failing: bool = failing,
                    ) -> dict[str, Any]:
                        """The numbers of one loop version for this setting."""
                        firsts = [float(x["additions"][0]["step"]) for x in found if x["additions"]]
                        hows = Counter(a["how"] for x in found for a in x["additions"])
                        wrong = [
                            a["variable"]
                            for x in found
                            for a in x["additions"]
                            if a["variable"] not in right
                        ]
                        return {
                            "first": spread(firsts, 0) if firsts else "none", "added_in": sum(bool(x["additions"]) for x in found),
                            "direct": hows.get("direct", 0), "tested": hows.get("tested", 0), "wrong": wrong,
                            "left": sum(x["conflicts_left"] > 0 for x in found), "left_two": sum(x["conflicts_left_support_two"] > 0 for x in found),
                            "final": sum(sorted(x["final"]) == sorted(answer(start, failing)) for x in found),
                        }  # fmt: skip

                    now, was = summary(new), summary(before)
                    delays = [
                        float(x["additions"][0]["step"] - y["additions"][0]["step"])
                        for x, y in zip(new, before, strict=True)
                        if x["additions"] and y["additions"]
                    ]
                    waits: Counter[str] = Counter()
                    for x in new:
                        waits.update(x["waits"])
                    wrong_total += len(now["wrong"])
                    rows.append([
                        f"({source})", str(n_pass), "on" if failing else "off", start,
                        f"{now['added_in']}/10 [{was['added_in']}/10]", f"{now['first']} [{was['first']}]",
                        spread(delays, 0) if delays else "n/a", f"{now['direct']} / {now['tested']} [{was['direct']} / {was['tested']}]",
                        f"{len(now['wrong'])} [{len(was['wrong'])}]" + (f": {', '.join(now['wrong'])}" if now["wrong"] else ""),
                        f"{now['left']}/10, {now['left_two']}/10 [{was['left']}/10, {was['left_two']}/10]", f"{now['final']}/10 [{was['final']}/10]",
                        "; ".join(f"{k}: {v}" for k, v in sorted(waits.items())) or "none",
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
    lines += table_md(["source", "passengers", "failure", "start", "seeds with an addition", "step of the first addition", "delay against E1b (steps)", "additions: direct / tested",
                       "wrong variables added", "seeds with a cell with two outcomes left: any support, support two", "final set = known answer", "checks at which the loop waited, by reason (all seeds)"], rows)  # fmt: skip
    # Claim A per seed.
    lines += ["## Per seed: learner's log, failure on, start H (Claim A)", ""]
    rows = []
    for r in sorted(
        (r for r in records if r["source"] == "b" and r["failure"]),
        key=lambda r: (r["passengers"], r["seed"]),
    ):
        new, before = r["loops"]["H"], old[("b", r["passengers"], True, r["seed"])]["loops"]["H"]
        first, was = (new["additions"] or [None])[0], (before["additions"] or [None])[0]
        rows.append([str(r["passengers"]), str(r["seed"]), str(new["first_conflict_support_two"]),
                     f"{first['step']} [{was['step'] if was else 'none'}]" if first else f"none [{was['step'] if was else 'none'}]",
                     str(first["step"] - was["step"]) if first and was else "n/a",
                     (f"{first['variable']} ({first['how']}, support {first['support']})" if first else "none") + (f" [{was['variable']} ({was['how']})]" if was else ""),
                     "; ".join(f"{a['variable']} at {a['step']}" for a in new["additions"][1:]) or "none", str(sum(new["waits"].values())),
                     f"{new['conflicts_left']} / {new['conflicts_left_support_two']}", "yes" if sorted(new["final"]) == sorted(ANSWER_ON) else "no"])  # fmt: skip
    lines += table_md(["passengers", "seed", "step of the first conflict with support two", "step of the first addition [E1b]", "delay", "blamed (how, support) [E1b]",
                       "later additions", "checks at which the loop waited", "cells with two outcomes left, any / support two", "final set = known answer"], rows)  # fmt: skip
    texts = {
        "w1": "learner, failure on, start H: others:on_agent_cell by a direct blame, nothing else, no conflict left, final set = answer, in every seed",
        "w2": "learner, failure off, start H: nothing added", "w3": "start N2: nothing added, learner and random logs",
        "w4": "start positive control: at(P,Location) added, no wrong variable, final set = answer, learner and random logs",
        "w5": "random logs at cap 50, start H: as w1 with failure on and as w2 with failure off", "w6": f"no wrong variable in any of the 180 loops ({wrong_total} added)",
    }  # fmt: skip
    for key, ok in held.items():
        line = f"Prediction {key} {'HELD' if ok else 'FAILED'}: {texts[key]}."
        lines.append(f"- {line}")
        note(line)
        print(line)
    seconds = [x["seconds"] for r in records for x in r["loops"].values()]
    lines += [
        "",
        f"Time per loop: mean {statistics.mean(seconds):.1f} s, largest {max(seconds):.1f} s.",
        "",
    ]
    return lines


def cell_rows(out: Path, e1b: Path) -> list[str]:
    """Every row of the rarer outcome of one cell, learner's log, failure on, 2 passengers."""
    lines = ["# The cell that 2 passengers never back twice: taxi on `l_7_0`, P at `l_0_0`, action `pickup`", "",
             f"Git hash `{_git_hash()}`; `uv run python scripts/data_driven_e1c.py --what cell`. Stored rows of the learner, failure on, 2 passengers, in-scope rows. Domain type: deterministic. Nothing was run.", ""]  # fmt: skip
    rows: list[list[str]] = []
    summary: list[list[str]] = []
    payload: list[dict[str, Any]] = []
    for seed in SEEDS:
        table, arrays, extra = load_rows(e1b / "raw" / log_name("b", 2, True, seed))
        view = View(table, arrays, arrays["scope"], lifted(table))
        index = np.flatnonzero(arrays["scope"])
        cell, outcome = cell_codes(view, ANSWER_OFF)
        values = list(table.values)
        positions = [table.columns.index(c) for c in (TAXI_AT, P_AT)]
        pickup = table.actions.index("pickup")
        wanted = np.array(
            [tuple(v[p] for p in positions) == (((CELL[0],),), ((CELL[1],),)) for v in values]
        )
        inside = wanted[view.now] & (view.action == pickup)
        _ = cell
        kinds, counts = np.unique(outcome[inside], return_counts=True)
        order = np.argsort(-counts, kind="stable")
        endings, rewards = list(table.endings), list(table.rewards)
        described = []
        for rank, k in enumerate(kinds[order]):
            chosen = np.flatnonzero(inside & (outcome == k))
            first = chosen[0]
            described.append(
                f"{endings[int(view.done[first])]} (reward {rewards[int(view.reward[first])]}): {len(chosen)} rows in {len(np.unique(view.trajectory[chosen]))} trajectories"
            )
            if rank == 0:
                continue
            for at in chosen:
                now = dict(zip(table.columns, values[int(view.now[at])], strict=True))
                call = extra["calls"][int(arrays["call"][index[at]])]
                entry: dict[str, Any] = {
                    "seed": seed, "step": int(view.step[at]), "trajectory": int(view.trajectory[at]), "instance": f"pickup({','.join(call[0])})",
                    "outcome": endings[int(view.done[at])], "reward": rewards[int(view.reward[at])],
                    "values": {c: repr(v) for c, v in now.items() if c not in (TAXI_AT, P_AT)},
                }  # fmt: skip
                payload.append(entry)
                shown = ", ".join(
                    f"{c} = {v}"
                    for c, v in entry["values"].items()
                    if c.startswith(("others:", "dest"))
                )
                rows.append(
                    [
                        str(seed),
                        str(entry["step"]),
                        str(entry["trajectory"]),
                        entry["instance"],
                        f"{entry['outcome']} ({entry['reward']})",
                        shown,
                    ]
                )
        summary.append([str(seed), str(int(inside.sum())), "; ".join(described) or "no row"])
    lines += ["## Rows of the cell per seed, by outcome", ""] + table_md(
        ["seed", "rows in the cell", "outcomes (most frequent first)"], summary
    )
    lines += ["## Every row of the rarer outcome", ""] + table_md(
        [
            "seed",
            "step",
            "trajectory (episode)",
            "instance",
            "outcome (reward)",
            "lifted values of the row",
        ],
        rows or [["none", "", "", "", "", ""]],
    )
    (out / "cell.json").write_text(json.dumps(payload, indent=1))
    return lines


@traced
def run(out: Path, e1b: Path, what: str, workers: int) -> int:
    """Run one of the two jobs and write its tables."""
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    lines = loops(out, e1b, workers) if what == "loop" else cell_rows(out, e1b)
    lines.append(f"Wall time {time.monotonic() - started:.0f} s.")
    (out / f"{what}.md").write_text("\n".join(lines) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--what", required=True, choices=("loop", "cell"))
    parser.add_argument("--out", default="results/data_driven/e1c")
    parser.add_argument("--e1b", default="results/data_driven/e1b")
    parser.add_argument("--workers", type=int, default=11)
    args = parser.parse_args(argv)
    with run_log(f"data_driven_e1c_{args.what}", args.out, argv):
        return run(Path(args.out), Path(args.e1b), args.what, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
