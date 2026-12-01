"""Tables and verdicts of experiment E0 from the raw records.

Reads ``<out>/raw/*.json``, ``<out>/meta.json`` and ``<out>/truth/truth.json``; writes
``<out>/tables.md`` and ``<out>/examples.json`` (one example per failed prediction).

    uv run python scripts/summarise_data_driven_e0.py [--out results/data_driven/e0]
"""

# ruff: noqa: E501  (table headers and messages are kept on one line each)
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from reprel.data_driven.instrument import BLAMED, JOINT, UNEXPLAINED
from reprel.data_driven.stats import binomial_interval, bootstrap_interval
from reprel.logging.runlog import note, run_log, traced

Record = dict[str, Any]
# Prefix of a summary target (the next value of a summary column).
SUMMARY = "next:others:"
LEVEL = 0.05
DETERMINISTIC = ("switches", "grabber_distinct")


def is_summary(target: str) -> bool:
    """True for the next value of a summary column."""
    return target.startswith(SUMMARY)


def is_main(target: str) -> bool:
    """True for the two targets every candidate has: reward and done."""
    return target in ("reward", "done")


def conflicts(record: Record) -> list[tuple[str, str, str, int]]:
    """(target, kind, columns, count) for every sort of conflict in a record."""
    out = []
    for key, count in record["conflicts"].items():
        target, kind, columns = key.split("|")
        out.append((target, kind, columns, count))
    return out


def count(record: Record, want: Callable[[str, str, str], bool]) -> int:
    """Number of conflicts of a record that ``want(target, kind, columns)`` accepts."""
    return sum(n for t, k, c, n in conflicts(record) if want(t, k, c))


def blames_of(record: Record, column: str) -> int:
    """Conflicts of a record that blame ``column`` alone."""
    return sum(n for _, k, c, n in conflicts(record) if k == BLAMED and c == column)


def kind_on(record: Record, target: str, kind: str) -> int:
    """Conflicts of a record of ``kind`` on ``target``."""
    return sum(n for t, k, _, n in conflicts(record) if t == target and k == kind)


def spread(values: list[float], rng: np.random.Generator) -> str:
    """``mean [bootstrap 95% interval] (min-max)`` over seeds."""
    low, high = bootstrap_interval(values, rng)
    return f"{np.mean(values):.1f} [{low:.1f}, {high:.1f}] ({min(values):g}-{max(values):g})"


def rate(k: int, n: int) -> str:
    """``k/n = rate [exact 95% binomial interval] verdict`` for a rejection rate."""
    if n == 0:
        return "0/0 (no applicable test)"
    low, high = binomial_interval(k, n)
    verdict = "ABOVE 5%" if low > LEVEL else "conservative" if high < LEVEL else "ok"
    return f"{k}/{n} = {k / n:.3f} [{low:.3f}, {high:.3f}] {verdict}"


class Summary:
    """Builds the tables; ``failed`` collects every failed prediction with an example."""

    def __init__(self, out: Path) -> None:
        """Load the records, the answer key and the run's metadata."""
        self.out = out
        self.records: list[Record] = []
        for path in sorted((out / "raw").glob("*.json")):
            self.records += json.loads(path.read_text())
        self.truth = json.loads((out / "truth" / "truth.json").read_text())
        self.meta = json.loads((out / "meta.json").read_text())
        self.sizes: list[int] = self.meta["sizes"]
        self.seeds: int = self.meta["seeds"]
        self.rng = np.random.default_rng(0)
        self.lines: list[str] = []
        self.verdicts: list[str] = []
        self.failed: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    def select(self, **where: Any) -> list[Record]:
        """Records whose fields equal ``where``; seeds beyond the common ones are left out
        unless ``all_seeds`` is given."""
        all_seeds = where.pop("all_seeds", False)
        return [
            r
            for r in self.records
            if all(r[k] == v for k, v in where.items()) and (all_seeds or r["seed"] < self.seeds)
        ]

    def settings(self, domains: Iterable[str]) -> list[tuple[str, str, bool]]:
        """(domain, operator, failure) present in the records, in a fixed order."""
        found = {(r["domain"], r["operator"], r["failure"]) for r in self.records}
        return sorted(s for s in found if s[0] in domains)

    def constant(self, domain: str, operator: str, failure: bool) -> list[str]:
        """Columns that are constant in scope according to the answer key."""
        key = f"{domain}/{operator}/fail={failure}/in_scope"
        return list(self.truth[key]["constant"])

    def add(self, *lines: str) -> None:
        """Append lines to the tables file."""
        self.lines += lines

    def table(self, header: list[str], rows: list[list[str]]) -> None:
        """Append a Markdown table."""
        self.add("| " + " | ".join(header) + " |", "|" + "---|" * len(header))
        self.add(*("| " + " | ".join(row) + " |" for row in rows), "")

    def fail(self, prediction: str, text: str, record: Record | None = None) -> None:
        """Record a failed prediction with one example, if the record has one."""
        example = record["examples"][0] if record and record.get("examples") else None
        where = (
            {
                k: record[k]
                for k in ("domain", "operator", "failure", "n", "seed", "candidate", "column")
            }
            if record
            else None
        )
        self.failed.append(
            {"prediction": prediction, "what": text, "where": where, "example": example}
        )

    # ------------------------------------------------------------------ tables
    def rows_table(self) -> None:
        """Lifted rows and trajectories per log size."""
        self.add(
            "## Table 0. Lifted rows per log (true candidate, failure off; mean [95%] (min-max))",
            "",
        )
        rows = []
        for domain, operator, failure in self.settings(
            ("switches", "noisy", "grabber_distinct", "grabber_shared")
        ):
            if failure:
                continue
            for n in self.sizes:
                recs = self.select(
                    domain=domain, operator=operator, failure=False, n=n, candidate="true"
                )
                rows.append([
                    domain, operator, str(n),
                    spread([r["rows"] for r in recs], self.rng),
                    spread([r["trajectories"] for r in recs], self.rng),
                ])  # fmt: skip
        self.table(["domain", "operator", "n (ground steps)", "lifted rows", "trajectories"], rows)

    def p1a(self) -> None:
        """Conflicts on own targets under the true candidate, deterministic domains."""
        self.add("## Table 1. P1a: conflicts on own targets, true parents (deterministic)", "")
        rows, total = [], 0
        for domain, operator, failure in self.settings(DETERMINISTIC):
            for n in self.sizes:
                recs = self.select(
                    domain=domain, operator=operator, failure=failure, n=n, candidate="true"
                )
                counts = [count(r, lambda t, k, c: not is_summary(t)) for r in recs]
                total += sum(counts)
                for r, c in zip(recs, counts, strict=True):
                    if c:
                        self.fail("P1a", f"{c} conflicts on own targets", r)
                rows.append([
                    domain, operator, "on" if failure else "off", str(n),
                    spread([float(c) for c in counts], self.rng),
                    f"{sum(c > 0 for c in counts)}/{len(recs)}",
                ])  # fmt: skip
        self.table(
            ["domain", "operator", "failure", "n", "conflicts", "runs with a conflict"], rows
        )
        self.verdicts.append(
            f"P1a {'HELD' if total == 0 else 'FAILED'}: {total} conflicts on own targets in total."
        )

    def p1_noisy(self) -> None:
        """False-alarm rate of the independence tests under the true candidate."""
        self.add("## Table 2. P1 on Noisy: tests with p < 0.05, true parents, own targets", "")
        rows, hist_rows, bad = [], [], []
        edges = np.linspace(0.0, 1.0, 11)
        for failure in (False, True):
            for n in self.sizes:
                recs = self.select(
                    domain="noisy", failure=failure, n=n, candidate="true", all_seeds=True
                )
                tests = [t for r in recs for t in r["tests"] if not is_summary(t["target"])]
                cells = [str(len(recs)), str(len(tests))]
                for variant in ("p_thin", "p_plain"):
                    ps = [t[variant] for t in tests if t[variant] is not None]
                    k = sum(p < LEVEL for p in ps)
                    cells += [str(len(tests) - len(ps)), rate(k, len(ps))]
                    if variant == "p_thin":
                        if ps and binomial_interval(k, len(ps))[0] > LEVEL:
                            bad.append(f"failure {'on' if failure else 'off'}, n={n}")
                        hist = np.histogram(ps, bins=edges)[0] if ps else np.zeros(10, dtype=int)
                        hist_rows.append(["on" if failure else "off", str(n), *map(str, hist)])
                rows.append(["on" if failure else "off", str(n), *cells])
        self.table(
            ["failure", "n", "seeds", "tests", "not applicable (thinned)", "p<0.05 (thinned, primary)",
             "not applicable (not thinned)", "p<0.05 (not thinned)"],
            rows,
        )  # fmt: skip
        self.add("### P-value histogram, thinned test (counts per bin of width 0.1)", "")
        self.table(
            [
                "failure",
                "n",
                *(f"{a:.1f}-{b:.1f}" for a, b in zip(edges[:-1], edges[1:], strict=True)),
            ],
            hist_rows,
        )
        for text in bad:
            self.fail("P1 (Noisy)", f"false-alarm rate above 5% at {text}")
        self.verdicts.append(
            "P1 (Noisy) "
            + (
                "HELD: no setting has its interval above 5%."
                if not bad
                else f"FAILED at: {'; '.join(bad)}."
            )
        )

    def p2(self) -> None:
        """Detection of a removed parent and wrong blames, deterministic domains."""
        self.add("## Table 3. P2: one true parent removed (deterministic)", "",
                 "Detected = a `blamed` conflict whose only column is the removed parent. Cells: runs detected out of the seeds.", "")  # fmt: skip
        rows = []
        undetected, wrong = [], 0
        for domain, operator, failure in self.settings(DETERMINISTIC):
            removed = sorted(
                {
                    r["column"]
                    for r in self.select(
                        domain=domain, operator=operator, failure=failure, candidate="removed"
                    )
                }
            )
            for column in removed:
                cells, smallest = [], None
                wrong_own, wrong_summary, others = 0, 0, set()
                for n in self.sizes:
                    recs = self.select(
                        domain=domain,
                        operator=operator,
                        failure=failure,
                        n=n,
                        candidate="removed",
                        column=column,
                    )
                    hits = sum(blames_of(r, column) > 0 for r in recs)
                    cells.append(f"{hits}/{len(recs)}")
                    if smallest is None and hits == len(recs):
                        smallest = n
                    for r in recs:
                        for t, k, c, m in conflicts(r):
                            if k == BLAMED and c != column:
                                others.add(f"{c} for {t}")
                                if is_summary(t):
                                    wrong_summary += m
                                else:
                                    wrong_own += m
                                    self.fail(
                                        "P2",
                                        f"`{c}` blamed alone for {t} with `{column}` removed",
                                        r,
                                    )
                last = self.select(
                    domain=domain,
                    operator=operator,
                    failure=failure,
                    n=self.sizes[-1],
                    candidate="removed",
                    column=column,
                )
                if sum(blames_of(r, column) > 0 for r in last) < len(last):
                    undetected.append(
                        f"{domain} {operator} failure {'on' if failure else 'off'}: {column}"
                    )
                    self.fail(
                        "P2", f"`{column}` not detected in every run at n={self.sizes[-1]}", last[0]
                    )
                wrong += wrong_own
                rows.append([
                    domain, operator, "on" if failure else "off", f"`{column}`", *cells,
                    str(smallest) if smallest else "none", str(wrong_own), str(wrong_summary),
                    "; ".join(sorted(others)) or "-",
                ])  # fmt: skip
        self.table(
            ["domain", "operator", "failure", "removed", *(f"n={n}" for n in self.sizes), "smallest n with all",
             "wrong blames, own targets", "other blames, summary targets", "other columns blamed alone"],
            rows,
        )  # fmt: skip
        held = not undetected and wrong == 0
        self.verdicts.append(
            f"P2 (deterministic) {'HELD' if held else 'FAILED'}: not detected in every run at the largest n: "
            f"{undetected or 'none'}; wrong blames on own targets: {wrong}."
        )

    def p2_noisy(self) -> None:
        """Detection of ``locked(S)`` removed on Noisy and rejections of the other columns."""
        self.add("## Table 4. P2 on Noisy: `locked(S)` removed", "")
        rows, bad, missed = [], [], False
        for failure in (False, True):
            for n in self.sizes:
                recs = self.select(domain="noisy", failure=failure, n=n, candidate="removed")
                cells = []
                for variant in ("p_thin", "p_plain"):
                    hits = 0
                    for r in recs:
                        ps = [
                            t[variant]
                            for t in r["tests"]
                            if t["column"] == r["column"] and t["target"] in ("reward", "done")
                        ]
                        hits += any(p is not None and p < LEVEL for p in ps)
                    other = [
                        t[variant]
                        for r in recs
                        for t in r["tests"]
                        if t["column"] != r["column"] and not is_summary(t["target"])
                    ]
                    applicable = [p for p in other if p is not None]
                    k = sum(p < LEVEL for p in applicable)
                    cells += [f"{hits}/{len(recs)}", rate(k, len(applicable))]
                    if variant == "p_thin":
                        if applicable and binomial_interval(k, len(applicable))[0] > LEVEL:
                            bad.append(f"failure {'on' if failure else 'off'}, n={n}")
                        if n == self.sizes[-1] and hits < len(recs):
                            missed = True
                rows.append(["on" if failure else "off", str(n), *cells])
        self.table(
            ["failure", "n", "detected (thinned)", "other columns p<0.05 (thinned)", "detected (not thinned)",
             "other columns p<0.05 (not thinned)"],
            rows,
        )  # fmt: skip
        if missed:
            self.fail("P2 (Noisy)", "locked(S) not detected in every run at the largest n")
        for text in bad:
            self.fail("P2 (Noisy)", f"other columns reject above 5% at {text}")
        self.verdicts.append(
            f"P2 (Noisy): detection at the largest n {'in every run' if not missed else 'NOT in every run'}; "
            f"other columns above 5% at: {bad or 'none'}."
        )

    def p3(self) -> None:
        """Added non-parents by class: varying own column, constant column, summary column."""
        classes: dict[str, list[list[str]]] = {"A": [], "B": [], "C": []}
        own_conflicts = {"A": 0, "B": 0, "C": 0}
        zero_coverage = 0
        for domain, operator, failure in self.settings(DETERMINISTIC):
            constant = self.constant(domain, operator, failure)
            added = sorted(
                {
                    r["column"]
                    for r in self.select(
                        domain=domain, operator=operator, failure=failure, candidate="added"
                    )
                }
            )
            for column in added:
                cls = "B" if column in constant else "C" if column.startswith("others:") else "A"
                for n in self.sizes:
                    recs = self.select(
                        domain=domain,
                        operator=operator,
                        failure=failure,
                        n=n,
                        candidate="added",
                        column=column,
                    )
                    true = self.select(
                        domain=domain, operator=operator, failure=failure, n=n, candidate="true"
                    )
                    counts = [count(r, lambda t, k, c: not is_summary(t)) for r in recs]
                    own_conflicts[cls] += sum(counts)
                    for r, c in zip(recs, counts, strict=True):
                        if c:
                            self.fail(
                                f"P3 class {cls}",
                                f"{c} conflicts on own targets with `{column}` added",
                                r,
                            )
                    coverage = [r["coverage"][f"{column}|reward"] for r in true]
                    if cls == "A" and min(coverage) == 0:
                        zero_coverage += sum(c == 0 for c in coverage)
                        self.fail(
                            "P3 class A",
                            f"coverage 0 for `{column}` at n={n} in {sum(c == 0 for c in coverage)} runs",
                        )
                    classes[cls].append([
                        domain, operator, "on" if failure else "off", f"`{column}`", str(n),
                        f"{sum(counts)} ({sum(c > 0 for c in counts)}/{len(recs)} runs)",
                        spread([float(c) for c in coverage], self.rng),
                    ])  # fmt: skip
        header = [
            "domain",
            "operator",
            "failure",
            "added",
            "n",
            "conflicts on own targets (runs)",
            "coverage for reward, when masked",
        ]
        names = {
            "A": "own column that varies in scope",
            "B": "column constant in scope (see P4)",
            "C": "summary column (own next value: see P6)",
        }
        for cls, rows in classes.items():
            self.add(f"## Table 5{cls}. P3 class {cls}: {names[cls]} (deterministic)", "")
            self.table(header, rows)
        self.verdicts.append(
            f"P3 class A (deterministic) {'HELD' if own_conflicts['A'] == 0 and zero_coverage == 0 else 'FAILED'}: "
            f"{own_conflicts['A']} conflicts; runs with coverage 0: {zero_coverage}."
        )
        self.verdicts.append(
            f"P3 class C, own targets {'HELD' if own_conflicts['C'] == 0 else 'FAILED'}: {own_conflicts['C']} conflicts. "
            f"Class B, own targets: {own_conflicts['B']} conflicts."
        )

    def p3_noisy(self) -> None:
        """Added non-parents on Noisy: rejection rate of the remaining masked columns."""
        self.add(
            "## Table 6. P3 on Noisy: one non-parent added; rejections of the remaining masked columns",
            "",
        )
        rows = []
        constant = self.constant("noisy", "turn_on", False)
        bad = []
        for column in sorted({r["column"] for r in self.select(domain="noisy", candidate="added")}):
            cls = "B" if column in constant else "C" if column.startswith("others:") else "A"
            for failure in (False, True):
                for n in self.sizes:
                    recs = self.select(
                        domain="noisy", failure=failure, n=n, candidate="added", column=column
                    )
                    true = self.select(domain="noisy", failure=failure, n=n, candidate="true")
                    cells = []
                    for summary in (False, True):
                        ps = [
                            t["p_thin"]
                            for r in recs
                            for t in r["tests"]
                            if is_summary(t["target"]) == summary
                        ]
                        applicable = [p for p in ps if p is not None]
                        k = sum(p < LEVEL for p in applicable)
                        cells.append(rate(k, len(applicable)) if ps else "-")
                        if (
                            not summary
                            and applicable
                            and binomial_interval(k, len(applicable))[0] > LEVEL
                        ):
                            bad.append(f"{column}, failure {'on' if failure else 'off'}, n={n}")
                    coverage = [r["coverage"][f"{column}|reward"] for r in true]
                    rows.append([cls, f"`{column}`", "on" if failure else "off", str(n), *cells,
                                 f"{min(coverage)}-{max(coverage)}"])  # fmt: skip
        self.table(["class", "added", "failure", "n", "own targets p<0.05 (thinned)", "summary targets p<0.05 (thinned, no threshold)",
                    "coverage for reward when masked (min-max)"], rows)  # fmt: skip
        for text in bad:
            self.fail("P3 (Noisy)", f"own-target rejections above 5% with {text}")
        self.verdicts.append(f"P3 (Noisy), own targets: settings above 5%: {bad or 'none'}.")

    def p4(self) -> None:
        """Constant columns: coverage 0 and status ``untested`` wherever they are masked."""
        self.add("## Table 7. P4: columns constant in scope, wherever they are masked", "")
        rows, exceptions = [], 0
        for domain, operator, failure in self.settings((*DETERMINISTIC, "noisy")):
            for column in self.constant(domain, operator, failure):
                recs = [
                    r
                    for r in self.select(domain=domain, operator=operator, failure=failure)
                    if column in r["masked"]
                ]
                top = max(
                    max(v for k, v in r["coverage"].items() if k.startswith(column + "|"))
                    for r in recs
                )
                if domain == "noisy":
                    applicable = sum(
                        t["p_thin"] is not None or t["p_plain"] is not None
                        for r in recs
                        for t in r["tests"]
                        if t["column"] == column
                    )
                    status, wrong = f"applicable tests: {applicable}", applicable
                else:
                    statuses: dict[str, int] = defaultdict(int)
                    for r in recs:
                        statuses[r["status"][column]] += 1
                    status = ", ".join(f"{s}: {m}" for s, m in sorted(statuses.items()))
                    wrong = sum(m for s, m in statuses.items() if s != "untested")
                if top or wrong:
                    exceptions += 1
                    self.fail(
                        "P4", f"`{column}` in {domain} {operator}: largest coverage {top}; {status}"
                    )
                rows.append(
                    [
                        domain,
                        operator,
                        "on" if failure else "off",
                        f"`{column}`",
                        str(len(recs)),
                        str(top),
                        status,
                    ]
                )
        self.table(
            [
                "domain",
                "operator",
                "failure",
                "column",
                "checks",
                "largest coverage",
                "status counts",
            ],
            rows,
        )
        self.verdicts.append(
            f"P4 {'HELD' if exceptions == 0 else 'FAILED'}: {exceptions} columns with an exception."
        )

    def p5(self) -> None:
        """Grabber with shared cells: unexplained conflicts on reward and done, no blame."""
        self.add("## Table 8. P5: grabber_shared, true parents, conflicts on reward and done", "")
        rows, blames, short = [], 0, False
        for operator in ("get", "put"):
            for failure in (False, True):
                for n in self.sizes:
                    recs = self.select(
                        domain="grabber_shared",
                        operator=operator,
                        failure=failure,
                        n=n,
                        candidate="true",
                    )
                    unexplained = [
                        count(r, lambda t, k, c: is_main(t) and k == UNEXPLAINED) for r in recs
                    ]
                    alone = [count(r, lambda t, k, c: is_main(t) and k == BLAMED) for r in recs]
                    joint = [count(r, lambda t, k, c: is_main(t) and k == JOINT) for r in recs]
                    columns = sorted(
                        {
                            f"{c} ({k})"
                            for r in recs
                            for t, k, c, _ in conflicts(r)
                            if is_main(t) and k != UNEXPLAINED
                        }
                    )
                    if operator == "get":
                        blames += sum(alone) + sum(joint)
                        for r, a, j in zip(recs, alone, joint, strict=True):
                            if a + j:
                                self.fail(
                                    "P5",
                                    f"{a} blamed and {j} jointly blamed conflicts on reward or done",
                                    r,
                                )
                        if n == self.sizes[-1] and min(unexplained) == 0:
                            short = True
                    rows.append([
                        operator, "on" if failure else "off", str(n), spread([float(u) for u in unexplained], self.rng),
                        f"{sum(u > 0 for u in unexplained)}/{len(recs)}", str(sum(alone)), str(sum(joint)), "; ".join(columns) or "-",
                    ])  # fmt: skip
        self.table(
            [
                "operator",
                "failure",
                "n",
                "unexplained conflicts",
                "runs with one",
                "blamed (all runs)",
                "jointly blamed (all runs)",
                "columns blamed",
            ],
            rows,
        )
        if short:
            self.fail(
                "P5", "a run at the largest n has no unexplained conflict on reward or done for get"
            )
        self.verdicts.append(
            f"P5 {'HELD' if blames == 0 and not short else 'FAILED'}: blames on reward or done for get: {blames}; "
            f"unexplained conflicts in every run at the largest n: {'yes' if not short else 'no'}."
        )

    def p6(self) -> None:
        """Conflicts on summary targets, by kind, for true and added candidates."""
        self.add("## Table 9. P6: conflicts on the next value of a kept summary column", "",
                 "True and added candidates. Counts are summed over the seeds; in brackets the number of runs.", "")  # fmt: skip
        rows, blames = [], 0
        groups: dict[tuple[Any, ...], list[Record]] = defaultdict(list)
        for r in self.records:
            if r["domain"] in (*DETERMINISTIC, "grabber_shared") and r["candidate"] in (
                "true",
                "added",
            ):
                for target in r["targets"]:
                    if is_summary(target):
                        groups[
                            (
                                r["domain"],
                                r["operator"],
                                r["failure"],
                                r["candidate"],
                                r["column"],
                                target,
                                r["n"],
                            )
                        ].append(r)
        for key in sorted(groups):
            recs = groups[key]
            domain, operator, failure, candidate, column, target, n = key
            cells = []
            for kind in (UNEXPLAINED, BLAMED, JOINT):
                counts = [kind_on(r, target, kind) for r in recs]
                cells.append(f"{sum(counts)} ({sum(c > 0 for c in counts)}/{len(recs)})")
                if kind != UNEXPLAINED:
                    blames += sum(counts)
                    for r, c in zip(recs, counts, strict=True):
                        if c:
                            self.fail("P6", f"{c} {kind} conflicts on {target}", r)
            columns = sorted(
                {
                    f"{c} ({k})"
                    for r in recs
                    for t, k, c, _ in conflicts(r)
                    if t == target and k != UNEXPLAINED
                }
            )
            rows.append([domain, operator, "on" if failure else "off", candidate + (f" `{column}`" if column else ""),
                         f"`{target}`", str(n), *cells, "; ".join(columns) or "-"])  # fmt: skip
        self.table(
            [
                "domain",
                "operator",
                "failure",
                "candidate",
                "summary target",
                "n",
                "not explained",
                "blamed",
                "jointly blamed",
                "columns blamed",
            ],
            rows,
        )
        self.verdicts.append(
            f"P6 {'HELD' if blames == 0 else 'FAILED'}: {blames} blamed or jointly blamed conflicts on summary targets."
        )

    # ------------------------------------------------------------------ output
    @traced
    def write(self) -> None:
        """Build every table and write ``tables.md`` and ``examples.json``."""
        for step in (self.rows_table, self.p1a, self.p1_noisy, self.p2, self.p2_noisy, self.p3, self.p3_noisy,
                     self.p4, self.p5, self.p6):  # fmt: skip
            step()
        head = [
            "# E0 tables", "",
            f"Run: git hash `{self.meta['git_hash']}`; command `{self.meta['command']}`; seeds 0-{self.seeds - 1} "
            f"(Noisy P1: 0-{self.meta['noisy_seeds'] - 1}); sizes {self.sizes}; {self.meta['permutations']} permutations; "
            f"wall time {self.meta['wall_seconds']} s; stopped by time limit: {self.meta['stopped_by_time_limit']}.",
            f"Config: {json.dumps(self.meta['domains'])}; step cost {self.meta['step_cost']}, terminal reward "
            f"{self.meta['terminal_reward']}; log seed {self.meta['log_seed']}.", "",
            "## Verdicts", "", *(f"- {v}" for v in self.verdicts), "",
        ]  # fmt: skip
        (self.out / "tables.md").write_text("\n".join(head + self.lines) + "\n")
        # One example per (prediction, what): enough to show each failure once.
        unique: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in self.failed:
            # Numbers are blanked so that the same failure at another size or count is one entry.
            what = re.sub(r"\d+", "#", item["what"])
            domain = item["where"]["domain"] if item["where"] else ""
            unique.setdefault((item["prediction"], what, domain), item)
        (self.out / "examples.json").write_text(json.dumps(list(unique.values()), indent=1))
        note(f"{len(self.failed)} failed checks, {len(unique)} distinct")
        for verdict in self.verdicts:
            print(verdict)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the tables inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e0")
    args = parser.parse_args(argv)
    with run_log("summarise_data_driven_e0", args.out, argv):
        Summary(Path(args.out)).write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
