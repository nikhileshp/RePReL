"""Tables and verdicts of experiment E0b from the raw records.

Reads ``<out>/raw/*.json``, ``<out>/meta.json`` and ``<out>/truth/truth.json``; writes
``<out>/tables.md`` and ``<out>/examples.json``.

    uv run python scripts/summarise_data_driven_e0b.py [--out results/data_driven/e0b]
"""

# ruff: noqa: E501  (table headers and messages are kept on one line each)
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from reprel.data_driven.stats import binomial_interval, bootstrap_interval
from reprel.logging.runlog import note, run_log, traced

Record = dict[str, Any]
SUMMARY = "next:others:"
LEVEL = 0.05
VERSIONS = (("plain", "primary (all rows)"), ("thin", "thinned"), ("fallback", "fallback"))
MAIN = ("reward", "done")
TEST = "independence test"


def is_summary(target: str) -> bool:
    """True for the next value of a summary column."""
    return target.startswith(SUMMARY)


def rejects(test: dict[str, Any], version: str = "plain") -> bool:
    """Median p-value of ``version`` over the draws below the level (not applicable = 1)."""
    draws = test[version]
    return bool(draws) and statistics.median(1.0 if p is None else p for p in draws) < LEVEL


def onoff(failure: bool) -> str:
    """Failure setting as text."""
    return "on" if failure else "off"


def loop_blamed(report: dict[str, Any], target: str) -> list[str]:
    """Columns the loop added for ``target``."""
    rounds = report["rounds"].get(target, [])
    return list(rounds[-1]["added"]) if rounds else []


def exact_blames(report: dict[str, Any], minimum: int = 0) -> list[dict[str, Any]]:
    """Exact-rule blames with at least ``minimum`` supporting pairs."""
    return [b for b in report["blames"] if b["support"] >= minimum]


class Summary:
    """Builds the E0b tables."""

    def __init__(self, out: Path) -> None:
        """Load records, answer key and metadata."""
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
        self.examples: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    def select(self, **where: Any) -> list[Record]:
        """Records whose fields equal ``where`` (seeds beyond the common ones only with
        ``all_seeds``)."""
        all_seeds = where.pop("all_seeds", False)
        return [
            r
            for r in self.records
            if all(r[k] == v for k, v in where.items()) and (all_seeds or r["seed"] < self.seeds)
        ]

    def add(self, *lines: str) -> None:
        """Append lines to the tables file."""
        self.lines += lines

    def table(self, header: list[str], rows: list[list[str]]) -> None:
        """Append a Markdown table."""
        self.add("| " + " | ".join(header) + " |", "|" + "---|" * len(header))
        self.add(*("| " + " | ".join(row) + " |" for row in rows), "")

    def spread(self, values: list[float]) -> str:
        """``mean [bootstrap 95%] (min-max)`` over seeds."""
        low, high = bootstrap_interval(values, self.rng)
        return f"{np.mean(values):.1f} [{low:.1f}, {high:.1f}] ({min(values):g}-{max(values):g})"

    def keep_example(self, what: str, record: Record, variant: str = "e0b") -> None:
        """Store one example row pair for a failed check, if the record has one."""
        if record[variant]["examples"] and not any(e["what"] == what for e in self.examples):
            where = {
                k: record[k]
                for k in ("domain", "operator", "failure", "n", "seed", "candidate", "column")
            }
            self.examples.append(
                {"what": what, "where": where, "example": record[variant]["examples"][0]}
            )

    # ------------------------------------------------------------------ tables
    def key_table(self) -> None:
        """What the extended answer key changed."""
        self.add(
            "## Table 0. Extended answer key: group parents in scope, and the candidates they change",
            "",
        )
        rows = []
        for key, entry in sorted(self.truth.items()):
            if key.endswith("/in_scope"):
                for target, groups in entry.get("group_parents", {}).items():
                    for group in groups:
                        rows.append(
                            [
                                key.replace("/in_scope", ""),
                                f"`{target}`",
                                " & ".join(f"`{c}`" for c in group),
                            ]
                        )
        self.table(["setting", "target", "group parent"], rows or [["-", "-", "none"]])
        changed = Counter(
            (r["domain"], r["operator"], onoff(r["failure"]), r["candidate"], r["column"])
            for r in self.records
            if r["key_changed"]
        )
        self.table(
            ["domain", "operator", "failure", "candidate", "column", "logs"],
            [[*map(str, k[:4]), f"`{k[4]}`", str(v)] for k, v in sorted(changed.items())]
            or [["-"] * 6],
        )

    def rule_table(self) -> None:
        """Which rule each target got under the true parents."""
        self.add(
            "## Table 1. Rule used per target, true parents (runs with the independence test, of the seeds)",
            "",
        )
        rows = []
        for domain in ("switches", "grabber_distinct", "grabber_shared"):
            for operator, failure in sorted(
                {(r["operator"], r["failure"]) for r in self.select(domain=domain)}
            ):
                recs = self.select(
                    domain=domain, operator=operator, failure=failure, candidate="true"
                )
                for target in recs[0]["e0b"]["targets"]:
                    cells = []
                    for n in self.sizes:
                        at = [r for r in recs if r["n"] == n]
                        cells.append(
                            f"{sum(r['e0b']['rule'][target] == TEST for r in at)}/{len(at)}"
                        )
                    rows.append([domain, operator, onoff(failure), f"`{target}`", *cells])
        self.table(
            ["domain", "operator", "failure", "target", *(f"n={n}" for n in self.sizes)], rows
        )

    def q1(self) -> None:
        """Blames on the next value of others:required once the pair is a parent."""
        self.add(
            "## Table 2. Q1: `others:required` added, target `next:others:required` (Grabber `get`)",
            "",
        )
        rows, blames = [], 0
        target = "next:others:required"
        for domain in ("grabber_distinct", "grabber_shared"):
            for failure in (False, True):
                for n in self.sizes:
                    recs = self.select(
                        domain=domain,
                        operator="get",
                        failure=failure,
                        n=n,
                        candidate="added",
                        column="others:required",
                    )
                    exact = sum(
                        len([b for b in r["e0b"]["blames"] if b["target"] == target]) for r in recs
                    )
                    looped = Counter(c for r in recs for c in loop_blamed(r["e0b"], target))
                    old = sum(
                        b["conflicts"]
                        for r in recs
                        for b in r["e0"]["blames"]
                        if b["target"] == target
                    )
                    blames += exact + sum(looped.values())
                    for r in recs:
                        if [b for b in r["e0b"]["blames"] if b["target"] == target]:
                            self.keep_example("Q1: exact blame on next:others:required", r)
                    rows.append([
                        domain, onoff(failure), str(n),
                        f"{sum(r['e0b']['rule'][target] == TEST for r in recs)}/{len(recs)}",
                        self.spread([float(r["e0b"]["unexplained"][target]) for r in recs]),
                        str(exact), ", ".join(f"{c}: {m}" for c, m in sorted(looped.items())) or "0", str(old),
                    ])  # fmt: skip
        self.table(["domain", "failure", "n", "runs with the test rule", "unexplained conflicts", "exact blames (E0b)",
                    "blamed by the loop (runs)", "blamed conflicts, E0 rule on the same key"], rows)  # fmt: skip
        self.verdicts.append(
            f"Q1 {'HELD' if blames == 0 else 'FAILED'}: {blames} blames on next:others:required with the pair as parents."
        )

    def detected(self, record: Record, column: str, minimum: int, variant: str = "e0b") -> bool:
        """The removed column is blamed alone (exact, with enough support) or by the loop."""
        report = record[variant]
        if any(
            b["kind"] == "blamed" and b["columns"] == [column]
            for b in exact_blames(report, minimum)
        ):
            return True
        return any(column in loop_blamed(report, t) for t in report["targets"])

    def p2(self) -> None:
        """Detection of every removed parent; others:count separately (Q2)."""
        self.add("## Table 3. P2 again: one true parent removed (deterministic). Runs detected, of the seeds", "",
                 "Detected = blamed alone by the exact rule with at least the stated support, or blamed by the loop.", "")  # fmt: skip
        rows: list[list[str]] = []
        special: list[list[str]] = []
        wrong: Counter[Any] = Counter()
        q2: dict[int, int] = {}
        for domain in ("switches", "grabber_distinct"):
            for operator, failure, column in sorted(
                {
                    (r["operator"], r["failure"], r["column"])
                    for r in self.select(domain=domain, candidate="removed")
                }
            ):
                recs = self.select(
                    domain=domain,
                    operator=operator,
                    failure=failure,
                    candidate="removed",
                    column=column,
                )
                line = [domain, operator, onoff(failure), f"`{column}`"]
                for label, variant, minimum in (
                    ("E0 rule, any support", "e0", 0),
                    ("E0b, any support", "e0b", 0),
                    ("E0b, support >= 1", "e0b", 1),
                    ("E0b, support >= 2", "e0b", 2),
                ):
                    cells = []
                    for n in self.sizes:
                        at = [r for r in recs if r["n"] == n]
                        hits = sum(self.detected(r, column, minimum, variant) for r in at)
                        cells.append(f"{hits}/{len(at)}")
                        if column == "others:count" and label == "E0b, any support":
                            q2[n] = hits
                    (special if column == "others:count" else rows).append([*line, label, *cells])
                for r in recs:
                    report = r["e0b"]
                    for b in report["blames"]:
                        if (
                            b["kind"] == "blamed"
                            and b["columns"] != [column]
                            and not is_summary(b["target"])
                        ):
                            wrong[
                                (domain, operator, column, b["target"], b["columns"][0], "exact")
                            ] += 1
                    for t in report["targets"]:
                        for c in loop_blamed(report, t):
                            if c != column and not is_summary(t):
                                wrong[(domain, operator, column, t, c, "loop")] += 1
        header = [
            "domain",
            "operator",
            "failure",
            "removed",
            "rule",
            *(f"n={n}" for n in self.sizes),
        ]
        self.table(header, rows)
        self.add("### `others:count`: parent of a summary target only (Q2)", "")
        self.table(header, special)
        self.add(
            "### Other columns blamed on own targets with a parent removed (E0b rule, runs)", ""
        )
        self.table(["domain", "operator", "removed", "target", "blamed", "by", "runs"],
                   [[*map(str, k), str(v)] for k, v in sorted(wrong.items())] or [["-"] * 7])  # fmt: skip
        if q2:
            held = q2[self.sizes[-1]] >= q2[1000] if 1000 in q2 else False
            self.verdicts.append(
                f"Q2 {'HELD' if held else 'FAILED'}: others:count detected in {q2.get(1000)}/10 runs at n=1,000 and {q2[self.sizes[-1]]}/10 at n={self.sizes[-1]} (all n: {q2})."
            )
        self.verdicts.append(
            f"Other columns blamed on own targets with a parent removed (E0b rule): {sum(wrong.values())} runs."
        )

    def q3(self) -> None:
        """Support of the wrong blames on Switches."""
        self.add("## Table 4. Q3: blames on summary targets, Switches, a summary column added", "")
        rows = []
        verdict: dict[str, list[int]] = {"e0": [], "e0b": []}
        for variant, label in (("e0", "E0 rule"), ("e0b", "E0b rule")):
            for n in self.sizes:
                recs = [
                    r
                    for r in self.select(domain="switches", n=n, candidate="added")
                    if r["column"].startswith("others:")
                ]
                supports = [
                    b["support"]
                    for r in recs
                    for b in r[variant]["blames"]
                    if is_summary(b["target"])
                ]
                looped = Counter(
                    c
                    for r in recs
                    for t in r[variant]["targets"]
                    if is_summary(t)
                    for c in loop_blamed(r[variant], t)
                )
                if n == 100:
                    verdict[variant] = supports
                for r in recs:
                    if variant == "e0" and [
                        b for b in r["e0"]["blames"] if is_summary(b["target"])
                    ]:
                        self.keep_example("Q3: wrong blame on Switches (E0 rule)", r, "e0")
                rows.append([
                    label, str(n), str(len(recs)), str(len(supports)), ", ".join(map(str, sorted(supports))) or "-",
                    str(sum(s >= 2 for s in supports)), ", ".join(f"{c}: {m}" for c, m in sorted(looped.items())) or "0",
                ])  # fmt: skip
        self.table(
            [
                "rule",
                "n",
                "checks",
                "exact blames",
                "their supporting pairs",
                "blames with support >= 2",
                "blamed by the loop (target-runs)",
            ],
            rows,
        )
        s = verdict["e0"]
        held = all(x == 1 for x in s) and sum(x >= 2 for x in s) == 0
        self.verdicts.append(
            f"Q3 {'HELD' if held else 'FAILED'}: E0-rule wrong blames at n=100 have supports {sorted(s)}; with a minimum of two: {sum(x >= 2 for x in s)}."
        )

    def q4(self) -> None:
        """What held in E0, under the E0b rule."""
        self.add("## Table 5. Q4: P1a, P3 class A, P4, P5 under the E0b rule", "")
        # P1a
        bad = 0
        rows = []
        for domain in ("switches", "grabber_distinct"):
            for operator, failure in sorted(
                {(r["operator"], r["failure"]) for r in self.select(domain=domain)}
            ):
                recs = self.select(
                    domain=domain, operator=operator, failure=failure, candidate="true"
                )
                exact = sum(not is_summary(b["target"]) for r in recs for b in r["e0b"]["blames"])
                unexplained = sum(
                    v for r in recs for t, v in r["e0b"]["unexplained"].items() if not is_summary(t)
                )
                looped = sum(
                    len(loop_blamed(r["e0b"], t))
                    for r in recs
                    for t in r["e0b"]["targets"]
                    if not is_summary(t)
                )
                bad += exact + unexplained + looped
                rows.append(
                    [
                        domain,
                        operator,
                        onoff(failure),
                        str(len(recs)),
                        str(exact),
                        str(unexplained),
                        str(looped),
                    ]
                )
        self.add("### P1a: true parents, own targets", "")
        self.table(
            [
                "domain",
                "operator",
                "failure",
                "checks",
                "exact blames",
                "unexplained conflicts",
                "blamed by the loop",
            ],
            rows,
        )
        self.verdicts.append(
            f"Q4/P1a {'HELD' if bad == 0 else 'FAILED'}: {bad} blames or unexplained conflicts on own targets."
        )
        # P3 class A
        recs = self.select(domain="switches", candidate="added", column="dusty(S)")
        blames = sum(
            len(r["e0b"]["blames"])
            + sum(len(loop_blamed(r["e0b"], t)) for t in r["e0b"]["targets"])
            for r in recs
        )
        self.add(
            f"### P3 class A: `dusty(S)` added on Switches: {blames} blames in {len(recs)} checks",
            "",
        )
        self.verdicts.append(
            f"Q4/P3 class A {'HELD' if blames == 0 else 'FAILED'}: {blames} blames."
        )
        # P4
        rows, exceptions = [], 0
        for domain in ("switches", "grabber_distinct"):
            for operator, failure in sorted(
                {(r["operator"], r["failure"]) for r in self.select(domain=domain)}
            ):
                for column in self.truth[f"{domain}/{operator}/fail={failure}/in_scope"][
                    "constant"
                ]:
                    recs = [
                        r
                        for r in self.select(domain=domain, operator=operator, failure=failure)
                        if column in r["e0b"]["masked"]
                    ]
                    top = max(
                        max(
                            v for k, v in r["e0b"]["coverage"].items() if k.startswith(column + "|")
                        )
                        for r in recs
                    )
                    statuses = Counter(r["e0b"]["status"][column] for r in recs)
                    exceptions += top > 0 or set(statuses) != {"untested"}
                    rows.append(
                        [
                            domain,
                            operator,
                            onoff(failure),
                            f"`{column}`",
                            str(len(recs)),
                            str(top),
                            ", ".join(f"{s}: {m}" for s, m in statuses.items()),
                        ]
                    )
        self.add("### P4: columns constant in scope", "")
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
            f"Q4/P4 {'HELD' if exceptions == 0 else 'FAILED'}: {exceptions} columns with an exception."
        )
        # P5
        rows, blamed, short = [], 0, False
        for failure in (False, True):
            for n in self.sizes:
                recs = self.select(
                    domain="grabber_shared", operator="get", failure=failure, n=n, candidate="true"
                )
                unexplained = [float(sum(r["e0b"]["unexplained"][t] for t in MAIN)) for r in recs]
                exact = sum(b["target"] in MAIN for r in recs for b in r["e0b"]["blames"])
                tie_blames = Counter(
                    f"{c} for {t}" for r in recs for t in MAIN for c in loop_blamed(r["e0b"], t)
                )
                first: Counter[Any] = Counter()
                for r in recs:
                    for t in MAIN:
                        for test in (r["e0b"]["rounds"].get(t) or [{"tests": []}])[0]["tests"]:
                            for version, _ in VERSIONS:
                                first[(test["column"], version)] += rejects(test, version)
                blamed += exact + sum(tie_blames.values())
                short |= n == self.sizes[-1] and min(unexplained) == 0
                rows.append([
                    onoff(failure), str(n), self.spread(unexplained), f"{sum(u > 0 for u in unexplained)}/{len(recs)}", str(exact),
                    "; ".join(f"{k}: {v}" for k, v in sorted(tie_blames.items())) or "0",
                    "; ".join(f"{c} {v}: {m}" for (c, v), m in sorted(first.items()) if m) or "0",
                ])  # fmt: skip
        self.add("### P5: grabber_shared `get`, true parents, reward and done", "")
        self.table(["failure", "n", "unexplained conflicts", "runs with one", "exact blames", "blamed by the loop (runs)",
                    "round-0 rejections by column and test (of 2 targets x seeds)"], rows)  # fmt: skip
        self.verdicts.append(
            f"Q4/P5 {'HELD' if blamed == 0 and not short else 'FAILED'}: {blamed} blames on reward or done; unexplained conflicts in every run at the largest n: {'yes' if not short else 'no'}."
        )

    def summary_targets(self) -> None:
        """Blames on summary targets under the E0b rule, true and added candidates."""
        self.add(
            "## Table 6. Blames on summary targets, E0b rule, true and added candidates (all seeds and n)",
            "",
        )
        exact: Counter[Any] = Counter()
        looped: Counter[Any] = Counter()
        checks: Counter[Any] = Counter()
        for r in self.records:
            if r["domain"] == "noisy" or r["candidate"] == "removed":
                continue
            who = r["candidate"] + (f" {r['column']}" if r["column"] else "")
            for t in r["e0b"]["targets"]:
                if is_summary(t):
                    checks[(r["domain"], r["operator"], who, t)] += 1
                    for c in loop_blamed(r["e0b"], t):
                        looped[(r["domain"], r["operator"], who, t, c)] += 1
            for b in r["e0b"]["blames"]:
                if is_summary(b["target"]):
                    exact[
                        (
                            r["domain"],
                            r["operator"],
                            who,
                            b["target"],
                            f"{' & '.join(b['columns'])} ({b['kind']})",
                        )
                    ] += 1
        rows = [
            [*map(str, k[:4]), k[4], "exact", f"{v}/{checks[k[:4]]}"]
            for k, v in sorted(exact.items())
        ]
        rows += [
            [*map(str, k[:4]), k[4], "loop", f"{v}/{checks[k[:4]]}"]
            for k, v in sorted(looped.items())
        ]
        self.table(
            ["domain", "operator", "candidate", "summary target", "blamed", "by", "checks with it"],
            rows or [["-"] * 7],
        )
        self.verdicts.append(
            f"Blames on summary targets (E0b rule, true and added): exact {sum(exact.values())}, loop {sum(looped.values())}, in {sum(checks.values())} target checks."
        )

    def q5(self) -> None:
        """False alarms of the three tests on Noisy with the true parents."""
        self.add("## Table 7. Q5: Noisy, true parents: share of applicable tests with p < 0.05, per draw", "",
                 "Cells: mean over the 5 draws (min-max); then the draw with the highest rate as k/N with its exact 95% interval.", "")  # fmt: skip
        rows, bad = [], []
        for failure in (False, True):
            for n in self.sizes:
                recs = self.select(
                    domain="noisy", failure=failure, n=n, candidate="true", all_seeds=True
                )
                tests = [
                    t
                    for r in recs
                    for rounds in r["e0b"]["rounds"].values()
                    for t in rounds[0]["tests"]
                ]
                cells = [onoff(failure), str(n), str(len(recs)), str(len(tests))]
                for version, _ in VERSIONS:
                    draws = len(tests[0][version])
                    per_draw = []
                    for d in range(draws):
                        ps = [t[version][d] for t in tests if t[version][d] is not None]
                        per_draw.append((sum(p < LEVEL for p in ps), len(ps)))
                    rates = [k / m if m else 0.0 for k, m in per_draw]
                    k, m = max(per_draw, key=lambda km: km[0] / km[1] if km[1] else 0.0)
                    low, high = binomial_interval(k, m) if m else (0.0, 1.0)
                    cells.append(
                        f"{np.mean(rates):.3f} ({min(rates):.3f}-{max(rates):.3f}); worst {k}/{m} [{low:.3f}, {high:.3f}]"
                    )
                    if version == "plain" and low > LEVEL:
                        bad.append(f"failure {onoff(failure)}, n={n}")
                rows.append(cells)
        self.table(["failure", "n", "seeds", "tests", *(label for _, label in VERSIONS)], rows)
        self.verdicts.append(
            "Q5 "
            + (
                "HELD: no setting and draw of the primary test has its interval above 5%."
                if not bad
                else f"FAILED at: {'; '.join(bad)}."
            )
        )

    def q6(self) -> None:
        """Detection of locked(S) removed on Noisy, the loop and the association."""
        self.add(
            "## Table 8. Q6 and the E0 gap: Noisy, `locked(S)` removed: runs in which it rejects on reward or done",
            "",
        )
        rows = []
        q6: dict[str, int] = {}
        for failure in (False, True):
            for n in self.sizes:
                recs = self.select(domain="noisy", failure=failure, n=n, candidate="removed")
                cells = [onoff(failure), str(n)]
                for version, _ in VERSIONS:
                    hits = 0
                    for r in recs:
                        tests = [
                            t
                            for target in MAIN
                            for t in r["e0b"]["rounds"][target][0]["tests"]
                            if t["column"] == "locked(S)"
                        ]
                        hits += any(rejects(t, version) for t in tests)
                    cells.append(f"{hits}/{len(recs)}")
                    if n == 100:
                        q6[version] = min(q6.get(version, 99), hits)
                rows.append(cells)
        self.table(["failure", "n", *(label for _, label in VERSIONS)], rows)
        if q6:
            self.verdicts.append(
                f"Q6: at n=100 (lower of the two failure settings) primary {q6['plain']}/10, thinned {q6['thin']}/10, fallback {q6['fallback']}/10. "
                f"Primary {'HELD' if q6['plain'] >= 1 else 'FAILED'}; fallback {'HELD' if q6['fallback'] >= 1 else 'FAILED'}."
            )
        # Cause: rejections of the other columns against their association with locked(S).
        self.add("## Table 9. Cause: other columns on Noisy with `locked(S)` removed (failure off and on pooled)", "",
                 "Rejections: of 40 (10 seeds, 2 targets, 2 failure settings). After the loop adds `locked(S)`: how many of the primary rejections remain.", "")  # fmt: skip
        rows = []
        agree = []
        for n in self.sizes:
            recs = self.select(domain="noisy", n=n, candidate="removed")
            order: dict[str, tuple[int, float]] = {}
            for column in ("dusty(S)", "others:required", "others:count"):
                counts = {version: 0 for version, _ in VERSIONS}
                stay = stopped = 0
                for r in recs:
                    for target in MAIN:
                        rounds = r["e0b"]["rounds"][target]
                        (test,) = [t for t in rounds[0]["tests"] if t["column"] == column]
                        for version, _ in VERSIONS:
                            counts[version] += rejects(test, version)
                        # The round right after locked(S) was added, if it was added first.
                        if (
                            rejects(test)
                            and len(rounds) > 1
                            and rounds[1]["added"] == ["locked(S)"]
                        ):
                            later = [t for t in rounds[1]["tests"] if t["column"] == column]
                            if later and rejects(later[0]):
                                stay += 1
                            else:
                                stopped += 1
                v = [r["association"][column]["cramers_v"] for r in recs if not r["failure"]]
                assoc = [r["association"][column]["p_plain"] for r in recs if not r["failure"]]
                share = sum(
                    statistics.median(1.0 if p is None else p for p in ps) < LEVEL for ps in assoc
                )
                order[column] = (counts["plain"], float(np.mean(v)))
                rows.append([str(n), f"`{column}`", *(f"{counts[v_]}/{2 * len(recs)}" for v_, _ in VERSIONS),
                             f"{np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})", f"{share}/{len(assoc)}", f"{stopped} stop, {stay} remain"])  # fmt: skip
            if n in (3000, 10000):
                names = list(order)
                ok = all(
                    order[a][0] == order[b][0] or (order[a][0] > order[b][0]) == (order[a][1] > order[b][1])
                    for i, a in enumerate(names) for b in names[i + 1:]
                )  # fmt: skip
                agree.append((n, ok))
        self.table(["n", "column", *(f"rejects, {label}" for _, label in VERSIONS), "Cramér's V with locked(S): mean (min-max)",
                    "seeds where its test against locked(S) rejects", "after locked(S) is added by the loop"], rows)  # fmt: skip
        first: Counter[Any] = Counter()
        for r in self.select(domain="noisy", candidate="removed"):
            for target in MAIN:
                added = loop_blamed(r["e0b"], target)
                first[(r["n"], added[0] if added else "nothing")] += 1
        self.add("### First column added by the loop (target-runs, of 40 per n)", "")
        self.table(
            ["n", "first added", "count"],
            [[str(n), c, str(v)] for (n, c), v in sorted(first.items())],
        )
        self.verdicts.append(
            "Cause (order by primary rejections equals order by Cramér's V): "
            + "; ".join(f"n={n}: {'HELD' if ok else 'FAILED'}" for n, ok in agree)
            + "."
        )

    # ------------------------------------------------------------------ output
    @traced
    def write(self) -> None:
        """Build every table and write ``tables.md`` and ``examples.json``."""
        for step in (
            self.key_table,
            self.rule_table,
            self.q1,
            self.p2,
            self.q3,
            self.q4,
            self.summary_targets,
            self.q5,
            self.q6,
        ):
            step()
        head = [
            "# E0b tables", "",
            f"Run: git hash `{self.meta['git_hash']}`; command `{self.meta['command']}`; seeds 0-{self.seeds - 1} "
            f"(Noisy true parents: 0-{self.meta['noisy_seeds'] - 1}); sizes {self.sizes}; {self.meta['permutations']} permutations; "
            f"{self.meta['draws']} draws per test; wall time {self.meta['wall_seconds']} s; stopped by time limit: {self.meta['stopped_by_time_limit']}.",
            f"Logs: {self.meta['log_seed']}. Tests: {self.meta['test_seed']}. Step cost {self.meta['step_cost']}, terminal reward {self.meta['terminal_reward']}.", "",
            "## Verdicts", "", *(f"- {v}" for v in self.verdicts), "",
        ]  # fmt: skip
        (self.out / "tables.md").write_text("\n".join(head + self.lines) + "\n")
        (self.out / "examples.json").write_text(json.dumps(self.examples, indent=1))
        note(f"{len(self.verdicts)} verdicts, {len(self.examples)} examples")
        for verdict in self.verdicts:
            print(verdict)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the tables inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e0b")
    args = parser.parse_args(argv)
    with run_log("summarise_data_driven_e0b", args.out, argv):
        Summary(Path(args.out)).write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
