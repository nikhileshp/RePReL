"""Tables and verdicts of E2 from the record files (no log is read here).

Domain type: deterministic. Reads ``runs.json`` (collection), ``stored.json``, ``exact.json``
and ``new.json`` in ``--out``; writes ``part_a.md``, ``part_b.md``, ``part_c.md`` and
``verdicts.json``.

    uv run python scripts/summarise_data_driven_e2.py [--out results/data_driven/e2] [--parts a b c]
"""

# ruff: noqa: E501  (table rows and verdicts are kept on one line each)
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

# The other scripts lie next to this one; running a script puts its folder on the import path.
from data_driven_e1b import spread, table_md

from reprel.data_driven.rows import OTHERS_ON_CELL
from reprel.data_driven.taxi import OTHERS_IN_TAXI
from reprel.logging.runlog import _git_hash

DEST, DELIVERED = "dest(P,Location)", "delivered(P)"
COUNTS = (10_000, 30_000, 100_000, 300_000, 1_000_000)
LINE, REACH_LIMIT, RATIO_LIMIT, LEVEL = 300, 0.8, 1.2, 0.90
FLOORS = (0.01, 0.05, 0.2)
SETTINGS = [(2, True), (2, False), (3, True), (3, False)]
Verdict = tuple[str, str, bool, str]


def fmt(n: int) -> str:
    """A step count with thousands separators."""
    return f"{n:,}"


def onoff(failing: bool) -> str:
    """Failure termination as a word."""
    return "on" if failing else "off"


def mean(values: list[float]) -> float:
    """Mean, or NaN for no values."""
    return statistics.mean(values) if values else float("nan")


def of(records: list[dict[str, Any]], **want: Any) -> list[dict[str, Any]]:
    """The records with the given field values, by seed."""
    found = [r for r in records if all(r[k] == v for k, v in want.items())]
    return sorted(found, key=lambda r: r["seed"])


def verdict_lines(verdicts: list[Verdict]) -> list[str]:
    """The predictions table."""
    return table_md(
        ["id", "prediction", "result", "number"],
        [[i, text, "held" if ok else "**failed**", number] for i, text, ok, number in verdicts],
    )


# ---------------------------------------------------------------------- part a
def part_a(stored: dict[str, Any]) -> tuple[list[str], list[Verdict]]:
    """Coverage curves from the stored rows."""
    records = stored["records"]
    lines = [
        "# E2 part a: how often each hidden variable was compared (stored rows of E1b and E1d)", "",
        f"Git hash `{_git_hash()}`; records by `{stored['command']}` at `{stored['git_hash']}` ({stored['wall_seconds']} s). Domain type: deterministic.", "",
        "In-scope rows of the learner's logs, after dropping the rows of calls that started with the precondition false. Mean over the 10 seeds of a group.",
        "A cell of the tables reads **comparisons** (old coverage / only-difference pairs) `[seeds at or above 300]`. The first step count at which the mean of the comparisons is at or above 300 is in bold.",
        "`others:in_taxi` is a control variable, not one of the eight lifted variables.", "",
    ]  # fmt: skip
    verdicts: list[Verdict] = []

    def values(group: str, n: int, failing: bool, kept: str, name: str, count: int, which: int, source: str = "b") -> list[float]:
        return [float(r["measures"][kept][name][str(count)][which]) for r in of(records, group=group, passengers=n, failure=failing, source=source) if str(count) in r["measures"][kept][name]]  # fmt: skip

    groups = [(g, n, f) for g in ("E1b", "E1d") for n, f in SETTINGS]
    for kept in ("H", "N2"):
        names = list(records[0]["measures"][kept])
        lines += [f"## Kept set {kept}", ""]
        rows = []
        for g, n, f in groups:
            for name in names:
                row = [g, str(n), onoff(f), f"`{name}`"]
                crossed = False
                for count in COUNTS:
                    comp = values(g, n, f, kept, name, count, 1)
                    text = f"{mean(comp):.0f} ({mean(values(g, n, f, kept, name, count, 0)):.0f} / {mean(values(g, n, f, kept, name, count, 2)):.0f}) [{sum(c >= LINE for c in comp)}/{len(comp)}]"
                    if not crossed and mean(comp) >= LINE:
                        text, crossed = f"**{text}**", True
                    row.append(text)
                rows.append(row)
        lines += table_md(["seeds", "passengers", "failure", "variable", *(fmt(c) for c in COUNTS)], rows)
    # Random logs at cap 50, for reference (100,000 steps).
    lines += ["## Reference: random logs at cap 50 (kept set H; stored length 100,000 steps)", ""]
    rows = []
    for g, n, f in groups:
        for name in list(records[0]["measures"]["H"]):
            row = [g, str(n), onoff(f), f"`{name}`"]
            for count in COUNTS[:3]:
                comp = values(g, n, f, "H", name, count, 1, "a")
                row.append(f"{mean(comp):.0f} ({mean(values(g, n, f, 'H', name, count, 0, 'a')):.0f} / {mean(values(g, n, f, 'H', name, count, 2, 'a')):.0f}) [{sum(c >= LINE for c in comp)}/{len(comp)}]")
            rows.append(row)
    lines += table_md(["seeds", "passengers", "failure", "variable", *(fmt(c) for c in COUNTS[:3])], rows)

    # Predictions.
    def seeds_at(g: str, n: int, f: bool, name: str, count: int, which: int, test: Any) -> int:
        return sum(test(v) for v in values(g, n, f, "H", name, count, which))

    a1 = [seeds_at(g, n, f, DEST, 30_000, 1, lambda v: v >= LINE) for g, n, f in groups]
    verdicts.append(("a1", "`dest(P,Location)` under H: comparisons at or above 300 by 30,000 steps in 10/10 seeds, all 8 groups", all(x == 10 for x in a1), f"seeds per group: {a1}"))
    three = [(g, n, f) for g, n, f in groups if n == 3]
    two = [(g, n, f) for g, n, f in groups if n == 2]
    a2 = [seeds_at(g, n, f, OTHERS_ON_CELL, 1_000_000, 1, lambda v: v >= LINE) for g, n, f in three]
    verdicts.append(("a2", "`others:on_agent_cell` under H, 3 passengers: comparisons at or above 300 at 1,000,000 steps in at least 9/10 seeds (4 groups)", all(x >= 9 for x in a2), f"seeds per group: {a2}"))
    a3a = [seeds_at(g, n, f, OTHERS_ON_CELL, 100_000, 1, lambda v: v < LINE) for g, n, f in two]
    a3b = [seeds_at(g, n, f, OTHERS_ON_CELL, 1_000_000, 1, lambda v: v < LINE) for g, n, f in two]
    verdicts.append(("a3", "`others:on_agent_cell` under H, 2 passengers: below 300 at 100,000 steps in at least 9/10 seeds and at 1,000,000 steps in at least 6/10 (4 groups)", all(x >= 9 for x in a3a) and all(x >= 6 for x in a3b), f"seeds below 300 at 100,000: {a3a}; at 1,000,000: {a3b}"))
    a4a = [seeds_at(g, n, f, OTHERS_ON_CELL, 1_000_000, 2, lambda v: v >= 2) for g, n, f in groups]
    a4b = [seeds_at(g, n, f, OTHERS_ON_CELL, 1_000_000, 2, lambda v: v < LINE) for g, n, f in two]
    verdicts.append(("a4", "only-difference pairs of `others:on_agent_cell` under H at 1,000,000 steps: at least 2 in 10/10 seeds in every group; below 300 in 10/10 seeds with 2 passengers", all(x == 10 for x in a4a) and all(x == 10 for x in a4b), f"seeds with at least 2: {a4a}; seeds below 300 (2 passengers): {a4b}"))
    worse = [(r["log"], kept, name) for r in records if r["source"] == "b" for kept in ("H", "N2") for name, m in r["measures"][kept].items() if m["1000000"][2] > m["1000000"][1]]
    checked = sum(len(r["measures"][kept]) for r in records if r["source"] == "b" for kept in ("H", "N2"))
    verdicts.append(("a5", "comparisons are at least the only-difference pairs, every hidden variable and log, at 1,000,000 steps", not worse, f"{len(worse)} of {checked} (log, kept set, variable) have more only-difference pairs than comparisons" + (f"; variables: {sorted({w[2] for w in worse})}" if worse else "")))
    return [*lines, "## Predictions of part a", "", *verdict_lines(verdicts)], verdicts


# ---------------------------------------------------------------------- part b
def part_b(stored: dict[str, Any], exact: dict[str, Any]) -> tuple[list[str], list[Verdict]]:
    """Which variables are never tested, and what the exact table varies."""
    records = [r for r in stored["records"] if r["source"] == "b"]
    lines = [
        "# E2 part b: variables that are never tested, and why", "",
        f"Git hash `{_git_hash()}`; learner logs of E1b and E1d ({len(records)} logs), in scope. Domain type: deterministic. The exact table sets state (`{exact['command']}`, {exact['wall_seconds']} s); the logs do not.", "",
        "\"Constant in scope\": one value in all in-scope rows of every log. \"Varying but not within any cell\": more than one value in some log, and 0 comparisons in every cell of every log at 1,000,000 steps.", "",
    ]  # fmt: skip
    verdicts: list[Verdict] = []
    status: dict[tuple[str, str], str] = {}
    for kept in ("H", "N2"):
        rows = []
        for name in list(records[0]["measures"][kept]):
            distinct = [r["values_in_scope"][name] for r in records]
            comp = [r["measures"][kept][name]["1000000"][1] for r in records]
            if max(distinct) == 1:
                state = "never tested: constant in scope"
            elif max(comp) == 0:
                state = "never tested: varying but not within any cell"
            elif min(comp) == 0:
                state = f"tested in {sum(c > 0 for c in comp)}/{len(comp)} logs"
            else:
                state = "tested in every log"
            status[(kept, name)] = state
            rows.append([f"`{name}`", f"{min(distinct)} to {max(distinct)}", f"{sum(d == 1 for d in distinct)}/{len(distinct)}", f"{min(comp)} to {max(comp)}", state])
        lines += [f"## Kept set {kept}", "", *table_md(["hidden variable", "distinct values in scope (per log)", "logs where it is constant", "comparisons at 1,000,000 steps (per log)", "status"], rows)]
    constant = [name for name in (DELIVERED, OTHERS_IN_TAXI) if status[("H", name)].endswith("constant in scope")]
    verdicts.append(("b1", "`delivered(P)` and the control variable `others:in_taxi` are constant in scope in all 80 learner logs", len(constant) == 2, f"constant in all {len(records)} logs: {constant}"))
    others = [n for n in records[0]["measures"]["H"] if n not in (DELIVERED, OTHERS_IN_TAXI)]
    low = {n: sum(r["measures"]["H"][n]["1000000"][1] == 0 for r in records) for n in others}
    verdicts.append(("b2", "no hidden variable is \"varying but not within any cell\": the four others have comparisons above 0 at 1,000,000 steps in every log, under H", all(v == 0 for v in low.values()), f"logs with 0 comparisons: {low}"))
    # Exact table against the logs.
    lines += ["## The exact table against the logs", "",
              "Per passenger count: distinct values of the variable over all in-scope states (exact), and the cells in which it takes at least two values: in the exact table, in at least one of the 20 learner logs of a setting (E1b and E1d seeds together), and per log.", ""]  # fmt: skip
    rows = []
    missing: list[str] = []
    for ex in exact["records"]:
        n = ex["passengers"]
        for kept in ("H", "N2"):
            for name, cells in ex["varying_cells"][kept].items():
                for failing in (True, False):
                    logs = of(records, passengers=n, failure=failing)
                    union: set[str] = set()
                    for r in logs:
                        union |= set(r["varying_cells"][kept][name])
                    never = set(cells) - union
                    extra = union - set(cells)
                    log_values = max(r["values_in_scope"][name] for r in logs)
                    if ex["values_in_scope"][name] > 1 and (log_values == 1 or (cells and not union)):
                        missing.append(f"{name} ({n} passengers, failure {onoff(failing)}, {kept})")
                    rows.append([str(n), onoff(failing), kept, f"`{name}`", str(ex["values_in_scope"][name]), str(log_values), str(len(cells)), str(len(union)), f"{mean([float(len(r['varying_cells'][kept][name])) for r in logs]):.0f}", str(len(never)), str(len(extra))])
    lines += table_md(["passengers", "failure", "kept set", "hidden variable", "values in scope, exact", "values in scope, logs (most)", "cells where it varies, exact", "in at least one of 20 logs", "per log (mean)", "exact cells never seen varying", "log cells not in the exact table"], rows)
    verdicts.append(("b3", "among in-scope states the exact table varies no hidden variable that the 20 logs of a setting never vary", not missing, f"variables the exact table varies and the logs never do: {missing or 'none'}"))
    return [*lines, "## Predictions of part b", "", *verdict_lines(verdicts)], verdicts


# ---------------------------------------------------------------------- part c
def steps_to_level(history: list[list[float]]) -> float:
    """Step count of the first evaluation at or above 0.90 that stays there for the next two."""
    success = [h[3] for h in history]
    for i in range(len(success) - 2):
        if min(success[i : i + 3]) >= LEVEL:
            return float(history[i][0])
    return math.inf


def median_ratio(base: list[float], other: list[float]) -> tuple[float, float, float]:
    """Ratio of the medians and its bootstrap 95% interval (the same seeds drawn for both)."""
    rng = np.random.default_rng(0)
    a, b = np.array(base), np.array(other)

    def ratio(x: np.ndarray, y: np.ndarray) -> float:
        top, bottom = float(np.median(y)), float(np.median(x))
        return math.inf if math.isinf(top) or math.isinf(bottom) else top / bottom

    picks = rng.integers(len(a), size=(10_000, len(a)))
    drawn = sorted(ratio(a[p], b[p]) for p in picks)
    return ratio(a, b), drawn[int(0.025 * len(drawn))], drawn[int(0.975 * len(drawn)) - 1]


def number(x: float, digits: int = 2) -> str:
    """A number, or "infinite"."""
    return "infinite" if math.isinf(x) else f"{x:.{digits}f}"


def part_c(runs: dict[str, Any], new: dict[str, Any]) -> tuple[list[str], list[Verdict]]:
    """The three floors: reach, success and cost."""
    records = new["records"]
    learner = {(r["floor"], r["passengers"], r["failure"], r["seed"]): r for r in runs["records"] if r["source"] == "b"}
    lines = [
        "# E2 part c: three floors of random actions (new runs, seeds 2000 to 2009)", "",
        f"Git hash `{_git_hash()}`. Collection: `{runs['command']}` at `{runs['git_hash']}`, {runs['wall_seconds']} s. Measures: `{new['command']}` at `{new['git_hash']}`, {new['wall_seconds']} s. Domain type: deterministic.", "",
        f"**Determinism check:** {runs['logs_with_two_outcomes']} of {len(runs['records'])} logs have a (ground state, action) with two outcomes ({runs['raw_steps']:,} raw steps, {runs['groups']:,} groups summed over the logs). Errors: {len(runs['errors'])}.", "",
        "REACH = share of the 12 known cells with at least two independent pairs of rows that differ in `others:on_agent_cell`. Mean [bootstrap 95% interval] (min-max) over 10 seeds.", "",
    ]  # fmt: skip
    verdicts: list[Verdict] = []

    def group(floor: float | None) -> str:
        return "random" if floor is None else f"floor {floor}"

    def reach(floor: float | None, n: int, f: bool, count: int, key: str = "reach") -> list[float]:
        found = of(records, group=group(floor), passengers=n, failure=f)
        return [mean([float(c >= 2) for c in r[key][str(count)]]) for r in found if key in r and str(count) in r[key]]

    def to_level(floor: float, n: int, f: bool) -> list[float]:
        return [steps_to_level(learner[(floor, n, f, r["seed"])]["history"]) for r in of(records, group=group(floor), passengers=n, failure=f)]

    def cost(floor: float, n: int, f: bool, part: str, which: int) -> list[float]:
        return [float(learner[(floor, n, f, r["seed"])]["training"][part][which]) for r in of(records, group=group(floor), passengers=n, failure=f)]

    # Dropped calls.
    rows = []
    for floor in FLOORS:
        for n, f in SETTINGS:
            found = of(records, group=group(floor), passengers=n, failure=f)
            rows.append([str(floor), str(n), onoff(f), f"{sum(r['dropped_calls'] > 0 for r in found)}/{len(found)}", spread([float(r["dropped_calls"]) for r in found], 1), spread([float(r["dropped_rows"]) for r in found], 0), spread([100 * r["dropped_rows"] / r["rows"] for r in found], 2)])
    dropped = table_md(["floor", "passengers", "failure", "runs with a dropped call", "dropped calls per run", "dropped rows per run", "share of all `pickup` rows (%)"], rows)

    # Gate table.
    gate_rows, passes = [], {}
    ratios: dict[tuple[float, int, bool], tuple[float, float, float]] = {}
    for floor in FLOORS:
        ok_all = True
        for n, f in SETTINGS:
            whole, early = reach(floor, n, f, 1_000_000), reach(floor, n, f, 100_000)
            mine, base = to_level(floor, n, f), to_level(0.01, n, f)
            ratio = median_ratio(base, mine)
            ratios[(floor, n, f)] = ratio
            reach_ok, ratio_ok = mean(whole) >= REACH_LIMIT, ratio[0] <= RATIO_LIMIT
            ok_all &= reach_ok and ratio_ok
            inside = "yes" if ratio[1] <= RATIO_LIMIT <= ratio[2] else "no"
            gate_rows.append([str(floor), str(n), onoff(f), spread(whole), f"{sum(v >= REACH_LIMIT for v in whole)}/{len(whole)}", f"{mean(early):.2f}", number(statistics.median(mine), 0), f"{sum(math.isinf(v) for v in mine)}/{len(mine)}",
                              f"{number(ratio[0])} [{number(ratio[1])}, {number(ratio[2])}]", inside, "yes" if reach_ok else "**no**", "yes" if ratio_ok else "**no**"])  # fmt: skip
        passes[floor] = ok_all
    lines += ["## Gate", "",
              "Gate: a floor with mean REACH at 1,000,000 steps at or above 0.8 in all four settings, and a ratio of median steps to 90% success (against floor 0.01) of at most 1.2 in all four.", "",
              *table_md(["floor", "passengers", "failure", "REACH, whole log", "seeds at or above 0.8", "REACH at 100,000 steps (mean)", "median steps to 90% success", "runs that never reach it", "ratio to floor 0.01 [interval]", "interval contains 1.2", "REACH at or above 0.8", "ratio at most 1.2"], gate_rows),
              "- " + "; ".join(f"floor {floor}: gate {'PASSED' if ok else 'not passed'}" for floor, ok in passes.items()) + ".", ""]  # fmt: skip

    # Cost while learning.
    rows = []
    for floor in FLOORS:
        for n, f in SETTINGS:
            rows.append([str(floor), str(n), onoff(f), spread(cost(floor, n, f, "whole", 0), 1), spread(cost(floor, n, f, "whole", 1), 3), spread(cost(floor, n, f, "last_third", 0), 1), spread(cost(floor, n, f, "last_third", 1), 3),
                         spread([float(learner[(floor, n, f, r["seed"])]["episodes"]) for r in of(records, group=group(floor), passengers=n, failure=f)], 0)])  # fmt: skip
    lines += ["## Cost while learning (training episodes; not gated)", "",
              "Environment return and success rate of the training episodes (random actions included), mean over the episodes of a run.", "",
              *table_md(["floor", "passengers", "failure", "return, whole run", "success, whole run", "return, last third", "success, last third", "training episodes"], rows)]  # fmt: skip

    # Success at evaluation.
    rows = []
    for floor in FLOORS:
        for n, f in SETTINGS:
            mine = to_level(floor, n, f)
            reached = [v for v in mine if not math.isinf(v)]
            final = [float(learner[(floor, n, f, r["seed"])]["history"][-1][3]) for r in of(records, group=group(floor), passengers=n, failure=f)]
            last10 = [mean([h[3] for h in learner[(floor, n, f, r["seed"])]["history"][-10:]]) for r in of(records, group=group(floor), passengers=n, failure=f)]
            rows.append([str(floor), str(n), onoff(f), number(statistics.median(mine), 0), spread(reached, 0) if reached else "none", f"{len(reached)}/{len(mine)}", spread(final), spread(last10)])
    lines += ["## Success at evaluation (share 0.01, 100 episodes every 10,000 steps)", "",
              *table_md(["floor", "passengers", "failure", "median steps to 90%", "steps to 90%, runs that reach it", "runs that reach it", "final success (last evaluation)", "mean success of the last 10 evaluations"], rows)]  # fmt: skip

    # REACH by step count, with recall.
    rows = []
    for floor in (*FLOORS, None):
        for n, f in SETTINGS:
            rows.append([group(floor), str(n), onoff(f), *(f"{mean(reach(floor, n, f, c)):.2f}" if reach(floor, n, f, c) else "" for c in COUNTS),
                         (f"{mean(reach(floor, n, f, 1_000_000 if floor is not None else 100_000, 'recall')):.2f}" if f else "")])  # fmt: skip
    lines += ["## REACH by step count (mean over seeds)", "",
              "Random logs have 100,000 steps. Last column: recall as in E1 (two outcomes with support two under H), failure on, at the end of the log.", "",
              *table_md(["log", "passengers", "failure", *(fmt(c) for c in COUNTS), "recall at the end"], rows)]  # fmt: skip
    disagree, compared, unequal = 0, 0, 0
    for r in records:
        if "recall" not in r:
            continue
        for c in r["step_counts"]:
            for a, b in zip(r["reach"][str(c)], r["recall"][str(c)], strict=True):
                compared += 1
                disagree += (a >= 2) != (b >= 2)
                unequal += a != b
    outside = sum(sum(r["conflicts_outside"].values()) for r in records if "conflicts_outside" in r)
    lines += [f"- REACH against recall, failure on: {disagree} disagreements in {compared} (log, step count, cell) comparisons; the two pair counts differ in {unequal}. Cells with two outcomes outside the 12 known cells: {outside}.", ""]

    # Coverage of others:on_agent_cell under H, per floor.
    rows = []
    for floor in (*FLOORS, None):
        for n, f in SETTINGS:
            found = of(records, group=group(floor), passengers=n, failure=f)
            end = "1000000" if floor is not None else "100000"
            cells = []
            for c in COUNTS:
                vals = [float(r["measures"]["H"][OTHERS_ON_CELL][str(c)][1]) for r in found if str(c) in r["measures"]["H"][OTHERS_ON_CELL]]
                cells.append(f"{mean(vals):.0f} [{sum(v >= LINE for v in vals)}/{len(vals)}]" if vals else "")
            rows.append([group(floor), str(n), onoff(f), *cells, f"{mean([float(r['measures']['H'][OTHERS_ON_CELL][end][0]) for r in found]):.0f}", f"{mean([float(r['measures']['H'][OTHERS_ON_CELL][end][2]) for r in found]):.0f}"])
    lines += ["## Coverage of `others:on_agent_cell` under H", "",
              "Comparisons (mean) `[seeds at or above 300]` by step count; old coverage and only-difference pairs at the end of the log.", "",
              *table_md(["log", "passengers", "failure", *(fmt(c) for c in COUNTS), "old coverage, end", "only-difference pairs, end"], rows)]  # fmt: skip
    rows = []
    for kept in ("H", "N2"):
        for name in list(records[0]["measures"][kept]):
            if name == OTHERS_ON_CELL:
                continue
            for n, f in SETTINGS:
                row = [kept, f"`{name}`", str(n), onoff(f)]
                for floor in FLOORS:
                    m = [r["measures"][kept][name]["1000000"] for r in of(records, group=group(floor), passengers=n, failure=f)]
                    row.append(f"{mean([float(x[1]) for x in m]):.0f} ({mean([float(x[0]) for x in m]):.0f} / {mean([float(x[2]) for x in m]):.0f})")
                rows.append(row)
    lines += ["## Coverage of the other hidden variables at 1,000,000 steps", "",
              "Comparisons (old coverage / only-difference pairs), mean over seeds.", "",
              *table_md(["kept set", "hidden variable", "passengers", "failure", *(f"floor {x}" for x in FLOORS)], rows)]  # fmt: skip

    # The 4 all-rows cells.
    rows = []
    for floor in FLOORS:
        for n in (2, 3):
            whole, early = reach(floor, n, False, 1_000_000, "reach_all"), reach(floor, n, False, 100_000, "reach_all")
            rows.append([str(floor), str(n), spread(whole), f"{sum(v == 1 for v in whole)}/{len(whole)}", f"{mean(early):.2f}"])
    lines += ["## The 4 cells of the table of all rows (failure off; not in the gate)", "",
              "REACH with `others:in_taxi` in place of `others:on_agent_cell`, on all rows that are left after the dropping rule. Random logs hold in-scope rows only, where `others:in_taxi` is always false: not applicable.", "",
              *table_md(["floor", "passengers", "REACH on `others:in_taxi`, whole log", "seeds with all 4 cells", "at 100,000 steps (mean)"], rows),
              "## Calls dropped by the standing rule", "", *dropped]  # fmt: skip

    # Predictions.
    def m(floor: float | None, n: int, f: bool, count: int = 1_000_000, key: str = "reach") -> float:
        return mean(reach(floor, n, f, count, key))

    c1 = {(n, f): reach(None, n, f, 100_000) for n, f in SETTINGS}
    c1r = {n: reach(None, n, True, 100_000, "recall") for n in (2, 3)}
    verdicts.append(("c1", "control that must pass: random logs at cap 50 reach REACH 1.00 and (failure on) recall 1.00 at 100,000 steps in 10/10 seeds", all(min(v) == 1 for v in c1.values()) and all(min(v) == 1 for v in c1r.values()), "seeds at 1.00, REACH: " + ", ".join(f"{n} passengers failure {onoff(f)} {sum(x == 1 for x in v)}/{len(v)}" for (n, f), v in c1.items()) + "; recall: " + ", ".join(f"{n} passengers {sum(x == 1 for x in v)}/{len(v)}" for n, v in c1r.items())))
    c2 = reach(0.01, 2, True, 1_000_000, "recall")
    verdicts.append(("c2", "control that must fail: floor 0.01, 2 passengers, failure on: mean recall between 0.45 and 0.65, at most 1/10 seeds reach 0.8", 0.45 <= mean(c2) <= 0.65 and sum(v >= 0.8 for v in c2) <= 1, f"{spread(c2)}; {sum(v >= 0.8 for v in c2)}/10 seeds at or above 0.8"))
    verdicts.append(("c3", "REACH and recall agree in every cell of every failure-on run", disagree == 0, f"{disagree} disagreements in {compared} comparisons (learner and random logs, every step count)"))
    verdicts.append(("c4", "floor 0.01: mean REACH below 0.8 for 2 passengers with failure off; at least 0.95 for 3 passengers, failure on and off", m(0.01, 2, False) < 0.8 and m(0.01, 3, True) >= 0.95 and m(0.01, 3, False) >= 0.95, f"2 passengers off {m(0.01, 2, False):.2f}; 3 passengers on {m(0.01, 3, True):.2f}, off {m(0.01, 3, False):.2f}"))
    verdicts.append(("c5", "floor 0.05, 2 passengers: mean REACH higher than at floor 0.01 and below 0.8, failure on and off", all(m(0.01, 2, f) < m(0.05, 2, f) < 0.8 for f in (True, False)), "; ".join(f"failure {onoff(f)}: {m(0.01, 2, f):.2f} at 0.01, {m(0.05, 2, f):.2f} at 0.05" for f in (True, False))))
    verdicts.append(("c6", "floor 0.2: mean REACH at least 0.8 in all four settings", all(m(0.2, n, f) >= 0.8 for n, f in SETTINGS), "; ".join(f"{n} passengers {onoff(f)}: {m(0.2, n, f):.2f}" for n, f in SETTINGS)))
    gaps = {(n, f): max(m(x, n, f, 100_000) for x in FLOORS) - min(m(x, n, f, 100_000) for x in FLOORS) for n, f in SETTINGS}
    verdicts.append(("c7", "at 100,000 steps the mean REACH of the three floors differs by less than 0.15 in every setting", all(g < 0.15 for g in gaps.values()), "largest difference: " + "; ".join(f"{n} passengers {onoff(f)}: {g:.2f}" for (n, f), g in gaps.items())))
    finals = {(floor, n, f): mean([float(learner[(floor, n, f, r["seed"])]["history"][-1][3]) for r in of(records, group=group(floor), passengers=n, failure=f)]) for floor in FLOORS for n, f in SETTINGS}
    ratio_ok = all(ratios[(floor, n, f)][0] <= RATIO_LIMIT for floor in (0.05, 0.2) for n, f in SETTINGS)
    verdicts.append(("c8", "steps to 90%: ratio to floor 0.01 at most 1.2 for floors 0.05 and 0.2 in all four settings; final success at least 0.95 (mean) at every floor", ratio_ok and all(v >= 0.95 for v in finals.values()),
                     "ratios: " + "; ".join(f"floor {floor}, {n} passengers {onoff(f)}: {number(ratios[(floor, n, f)][0])}" for floor in (0.05, 0.2) for n, f in SETTINGS) + f". Final success: lowest mean {min(finals.values()):.2f} (floor {min(finals, key=lambda k: finals[k])[0]}), {sum(v >= 0.95 for v in finals.values())}/12 settings at or above 0.95"))  # fmt: skip
    falls = {(n, f): [mean(cost(x, n, f, "last_third", 0)) for x in FLOORS] for n, f in SETTINGS}
    train_ok = {(n, f): mean(cost(0.2, n, f, "last_third", 1)) for n, f in SETTINGS}
    verdicts.append(("c9", "the mean return of training episodes in the last third falls as the floor rises, all four settings; training success in the last third at least 0.9 at floor 0.2", all(v[0] > v[1] > v[2] for v in falls.values()) and all(v >= 0.9 for v in train_ok.values()),
                     "return at 0.01 / 0.05 / 0.2: " + "; ".join(f"{n} passengers {onoff(f)}: {v[0]:.1f} / {v[1]:.1f} / {v[2]:.1f}" for (n, f), v in falls.items()) + ". Success at 0.2: " + "; ".join(f"{n} {onoff(f)}: {v:.3f}" for (n, f), v in train_ok.items())))  # fmt: skip
    rises = {f: [mean([float(r["measures"]["H"][OTHERS_ON_CELL]["1000000"][1]) for r in of(records, group=group(x), passengers=2, failure=f)]) for x in FLOORS] for f in (True, False)}
    verdicts.append(("c10", "comparisons of `others:on_agent_cell` under H at 1,000,000 steps, 2 passengers: the mean rises with the floor, failure on and off", all(v[0] < v[1] < v[2] for v in rises.values()), "; ".join(f"failure {onoff(f)}: {v[0]:.0f} / {v[1]:.0f} / {v[2]:.0f}" for f, v in rises.items())))
    alls = {(floor, n): m(floor, n, False, 1_000_000, "reach_all") for floor in FLOORS for n in (2, 3)}
    verdicts.append(("c11", "the 4 all-rows cells, failure off, floor 0.01: mean REACH on `others:in_taxi` at least 0.9 for 2 and 3 passengers", all(alls[(0.01, n)] >= 0.9 for n in (2, 3)), f"2 passengers {alls[(0.01, 2)]:.2f}; 3 passengers {alls[(0.01, 3)]:.2f}"))
    verdicts.append(("c12", "the gate is passed by floor 0.2 and by no other floor", passes == {0.01: False, 0.05: False, 0.2: True}, "; ".join(f"floor {floor}: {'passed' if ok else 'not passed'}" for floor, ok in passes.items())))
    verdicts.append(("c13", "the 4 all-rows cells, floors 0.05 and 0.2: mean REACH on `others:in_taxi` at least 0.9 for 2 and 3 passengers", all(alls[(x, n)] >= 0.9 for x in (0.05, 0.2) for n in (2, 3)), "; ".join(f"floor {x}, {n} passengers: {alls[(x, n)]:.2f}" for x in (0.05, 0.2) for n in (2, 3))))
    return [*lines, "## Predictions of part c", "", *verdict_lines(verdicts)], verdicts


def main(argv: list[str] | None = None) -> int:
    """Write the tables of the chosen parts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e2")
    parser.add_argument("--parts", nargs="*", default=["a", "b", "c"])
    args = parser.parse_args(argv)
    out = Path(args.out)

    def load(name: str) -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads((out / f"{name}.json").read_text())
        return loaded

    done: dict[str, list[Verdict]] = {}
    if "a" in args.parts:
        lines, done["a"] = part_a(load("stored"))
        (out / "part_a.md").write_text("\n".join(lines) + "\n")
    if "b" in args.parts:
        lines, done["b"] = part_b(load("stored"), load("exact"))
        (out / "part_b.md").write_text("\n".join(lines) + "\n")
    if "c" in args.parts:
        lines, done["c"] = part_c(load("runs"), load("new"))
        (out / "part_c.md").write_text("\n".join(lines) + "\n")
    path = out / "verdicts.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update({k: [list(v) for v in vs] for k, vs in done.items()})
    path.write_text(json.dumps(old, indent=1))
    for part, vs in done.items():
        for i, _, ok, text in vs:
            print(f"{part} {i}: {'held' if ok else 'FAILED'} | {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
