"""Tables and verdicts of experiment E1 from the raw records.

Reads ``<out>/raw/*.json``, ``<out>/meta.json`` and ``<out>/truth/truth.json``; writes
``<out>/tables.md`` and ``<out>/examples.json``.

    uv run python scripts/summarise_data_driven_e1.py [--out results/data_driven/e1]
"""

# ruff: noqa: E501  (table rows and verdicts are kept on one line each)
from __future__ import annotations

import argparse
import ast
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from reprel.data_driven.stats import bootstrap_interval
from reprel.logging.runlog import note, run_log, traced

Record = dict[str, Any]
KEY_NAME = {
    "H": "hand (taxi.yaml)", "H-json": "hand (pickup.json)", "N": "hand + on_agent_cell",
    "N-out": "hand + others:in_taxi", "positive": "at(P) masked",
}  # fmt: skip
DEST, P_AT, P_IN = "dest(P,Location)", "at(P,Location)", "in(P,taxi)"
CONSTANT = "untested (constant in scope)"
THIRDS = ("third 1", "third 2", "third 3")
GRID_B = (10_000, 30_000, 100_000, 333_333, 666_666, 1_000_000)
THRESHOLD = 0.8


def onoff(failure: bool) -> str:
    """Failure setting as text."""
    return "on" if failure else "off"


class Summary:
    """Builds the E1 tables."""

    def __init__(self, out: Path) -> None:
        """Load records, answer key and metadata."""
        self.out = out
        self.records: list[Record] = [
            json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json"))
        ]
        self.truth = json.loads((out / "truth" / "truth.json").read_text())
        self.meta = json.loads((out / "meta.json").read_text())
        self.passengers: list[int] = sorted(self.meta["passengers"])
        self.caps: list[int] = self.meta["caps"]
        self.prefixes: list[int] = [n for n in self.meta["prefixes"] if n <= self.meta["steps_a"]]
        self.rng = np.random.default_rng(0)
        self.lines: list[str] = []
        self.verdicts: list[str] = []
        self.examples: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    def a(self, passengers: int, cap: int) -> list[Record]:
        """Records of source (a), by seed."""
        found = [
            r
            for r in self.records
            if r["source"] == "a" and (r["passengers"], r["cap"]) == (passengers, cap)
        ]
        return sorted(found, key=lambda r: r["seed"])

    def b(self, passengers: int, failure: bool) -> list[Record]:
        """Records of source (b), by seed."""
        found = [
            r
            for r in self.records
            if r["source"] == "b" and (r["passengers"], r["failure"]) == (passengers, failure)
        ]
        return sorted(found, key=lambda r: r["seed"])

    def vstar(
        self, name: str, passengers: int, failure: bool, everything: bool = False
    ) -> set[str]:
        """True violating cells of a kept set (new column rule, intrinsic reward)."""
        for r in self.truth["exact"]:
            if (r["passengers"], r["reward"], r["failure"], r["on_cell"]) == (
                passengers,
                "intrinsic",
                failure,
                "required",
            ):
                entry = r["sets"][KEY_NAME[name]]
                return set(
                    entry["violating_cells_all_reachable" if everything else "violating_cells"]
                )
        raise KeyError((name, passengers, failure))

    def add(self, *lines: str) -> None:
        """Append lines to the tables file."""
        self.lines += lines

    def table(self, header: list[str], rows: list[list[str]]) -> None:
        """Append a markdown table."""
        self.add("| " + " | ".join(header) + " |", "|" + "---|" * len(header))
        self.add(*("| " + " | ".join(r) + " |" for r in rows), "")

    def spread(self, values: list[float], digits: int = 2) -> str:
        """Mean [bootstrap 95% interval] (min-max) over the seeds."""
        if not values:
            return "n/a"
        low, high = bootstrap_interval(values, self.rng)
        return f"{statistics.mean(values):.{digits}f} [{low:.{digits}f}, {high:.{digits}f}] ({min(values):.{digits}f}-{max(values):.{digits}f})"

    def steps(self, values: list[int | None]) -> str:
        """Steps over the seeds that reached something, and how many did."""
        reached = [float(v) for v in values if v is not None]
        if not reached:
            return f"reached in 0/{len(values)}"
        return f"{self.spread(reached, 0)}; reached in {len(reached)}/{len(values)}"

    @staticmethod
    def firsts(cells: Record, wanted: set[str], field: str) -> list[int]:
        """Sorted first steps (``first`` or ``first_support_two``) of the wanted cells."""
        found = [
            c[field]
            for name, c in cells["conflicts"].items()
            if name in wanted and c[field] is not None
        ]
        return sorted(found)

    def recall(self, cells: Record, wanted: set[str], n: int, field: str) -> float:
        """Share of the wanted cells with a conflict among the first ``n`` steps."""
        return sum(step < n for step in self.firsts(cells, wanted, field)) / len(wanted)

    def reach(self, cells: Record, wanted: set[str], share: float, field: str) -> int | None:
        """Smallest n at which recall is at least ``share`` (``None`` if never)."""
        firsts = self.firsts(cells, wanted, field)
        need = int(np.ceil(share * len(wanted) - 1e-9))
        return firsts[need - 1] + 1 if len(firsts) >= need else None

    def keep(self, what: str, record: Record, detail: Any) -> None:
        """Store one example of a failed prediction."""
        if not any(e["prediction"] == what for e in self.examples):
            tag = {
                k: record[k]
                for k in ("source", "passengers", "cap", "failure", "seed")
                if k in record
            }
            self.examples.append({"prediction": what, "run": tag, "detail": detail})

    @staticmethod
    def short(name: str) -> tuple[Any, ...]:
        """A cell name reduced to (taxi cell, P's cell, action): `in(P,taxi)` left out."""
        key, action = ast.literal_eval(name)
        return (*key[:2], action)

    @staticmethod
    def own_blames(check: Record) -> list[Record]:
        """Exact blames on own targets."""
        return [b for b in check["blames"] if check["targets"][b["target"]]["own"]]

    @staticmethod
    def loop_added(check: Record) -> dict[str, list[str]]:
        """Own target -> columns added by the loop."""
        return {
            t: v["added_by_loop"]
            for t, v in check["targets"].items()
            if v.get("own") and v.get("added_by_loop")
        }

    # ------------------------------------------------------------------ source (a)
    def source_a_recall(self) -> None:
        """Recall curves, first conflicts and P1."""
        self.add("## Table 1. Source (a), failure on: recall(n) of the hand-written set H", "",
                 "V* = 12 cells. `any` = two outcomes seen; `two` = with support of at least two. Values at different n of one seed are not independent.", "")  # fmt: skip
        rows, first_rows = [], []
        for n_pass in self.passengers:
            wanted = self.vstar("H", n_pass, True)
            for cap in self.caps:
                recs = self.a(n_pass, cap)
                cells = [r["settings"]["on"]["whole"]["H"]["cells"] for r in recs]
                outside = sum(name not in wanted for c in cells for name in c["conflicts"])
                for n in self.prefixes:
                    rows.append([
                        str(n_pass), str(cap), f"{n:,}",
                        self.spread([self.recall(c, wanted, n, "first") for c in cells]),
                        self.spread([self.recall(c, wanted, n, "first_support_two") for c in cells]),
                        f"{sum(self.recall(c, wanted, n, 'first_support_two') >= THRESHOLD for c in cells)}/{len(cells)}",
                    ])  # fmt: skip
                first_rows.append([
                    str(n_pass), str(cap), self.spread([float(r["trajectories"]) for r in recs], 0),
                    self.steps([self.reach(c, wanted, 1 / len(wanted), "first") for c in cells]),
                    self.steps([self.reach(c, wanted, 1 / len(wanted), "first_support_two") for c in cells]),
                    self.steps([self.reach(c, wanted, THRESHOLD, "first_support_two") for c in cells]),
                    self.steps([self.reach(c, wanted, 1.0, "first_support_two") for c in cells]),
                    str(outside),
                ])  # fmt: skip
                missing = [
                    r
                    for r, c in zip(recs, cells, strict=True)
                    if self.reach(c, wanted, 1 / len(wanted), "first_support_two") is None
                ]
                self.verdicts.append(
                    f"P1 ({n_pass} passengers, cap {cap}) {'HELD' if not missing else 'FAILED'}: a V* cell with support two within {self.meta['steps_a']:,} steps in {len(recs) - len(missing)}/{len(recs)} seeds."
                )
                for r in missing:
                    self.keep(
                        f"P1 ({n_pass} passengers, cap {cap})",
                        r,
                        r["settings"]["on"]["whole"]["H"]["cells"]["conflicts"],
                    )
        self.table(
            [
                "passengers",
                "cap",
                "n",
                "recall, any",
                "recall, two",
                "seeds with recall (two) >= 0.8",
            ],
            rows,
        )
        self.add("## Table 2. Source (a), failure on: steps to first conflict", "")
        self.table(["passengers", "cap", "trajectories in 100,000 steps", "first conflict in a V* cell, any", "first with support two",
                    "steps to recall 0.8 (two)", "steps to recall 1 (two)", "conflicting cells outside V* (all seeds)"], first_rows)  # fmt: skip

    # ------------------------------------------------------------------ source (b)
    def source_b_recall(self) -> None:
        """Recall of the learner's own data, thirds, P2 and the gate."""
        self.add("## Table 3. Source (b), failure on: recall(n) of H over the training run", "",
                 "n counts every environment step of training. V* = 12 cells.", "")  # fmt: skip
        rows, third_rows, first_rows = [], [], []
        for n_pass in self.passengers:
            wanted = self.vstar("H", n_pass, True)
            recs = self.b(n_pass, True)
            whole = [r["in_scope"]["whole"]["H"]["cells"] for r in recs]
            for n in GRID_B:
                if n > self.meta["steps_b"]:
                    continue
                rows.append([
                    str(n_pass), f"{n:,}",
                    self.spread([self.recall(c, wanted, n, "first") for c in whole]),
                    self.spread([self.recall(c, wanted, n, "first_support_two") for c in whole]),
                    f"{sum(self.recall(c, wanted, n, 'first') >= THRESHOLD for c in whole)}/{len(whole)}",
                    f"{sum(self.recall(c, wanted, n, 'first_support_two') >= THRESHOLD for c in whole)}/{len(whole)}",
                ])  # fmt: skip
            outside = sum(name not in wanted for c in whole for name in c["conflicts"])
            first_rows.append([
                str(n_pass), self.spread([float(r["rows_in_scope"]) for r in recs], 0), self.spread([float(r["episodes"]) for r in recs], 0),
                self.steps([self.reach(c, wanted, 1 / len(wanted), "first") for c in whole]),
                self.steps([self.reach(c, wanted, 1 / len(wanted), "first_support_two") for c in whole]),
                self.steps([self.reach(c, wanted, THRESHOLD, "first_support_two") for c in whole]),
                str(outside),
            ])  # fmt: skip
            end = self.meta["steps_b"] + 10**9
            final_two = [self.recall(c, wanted, end, "first_support_two") for c in whole]
            final_any = [self.recall(c, wanted, end, "first") for c in whole]
            passed = statistics.mean(final_two) >= THRESHOLD
            self.verdicts.append(
                f"GATE ({n_pass} passengers) {'PASSED' if passed else 'NOT PASSED'}: source (b), failure on, recall with support two at the end of the run {self.spread(final_two)}; "
                f"with any support {self.spread(final_any)}; seeds reaching 0.8: {sum(v >= THRESHOLD for v in final_two)}/{len(final_two)} (two), {sum(v >= THRESHOLD for v in final_any)}/{len(final_any)} (any)."
            )
            if not passed:
                worst = min(zip(final_two, recs, strict=True), key=lambda p: p[0])[1]
                self.keep(
                    f"gate ({n_pass} passengers)",
                    worst,
                    worst["in_scope"]["whole"]["H"]["cells"]["conflicts"],
                )
            # Thirds.
            in_vstar: dict[str, list[float]] = {}
            early: list[float] = []
            for part in THIRDS:
                cells = [r["in_scope"][part]["H"]["cells"] for r in recs]
                rows_in = [
                    float(sum(sum(v) for k, v in c["rows_per_cell"].items() if k in wanted))
                    for c in cells
                ]
                in_vstar[part] = rows_in
                two = [self.recall(c, wanted, end, "first_support_two") for c in cells]
                if part == THIRDS[0]:
                    early = two
                third_rows.append([
                    str(n_pass), part, self.spread([float(c["rows"]) for c in cells], 0),
                    self.spread([self.recall(c, wanted, end, "first") for c in cells]), self.spread(two),
                    self.spread(rows_in, 1), f"{sum(rows_in):.0f}",
                ])  # fmt: skip
            first_sum, last_sum = sum(in_vstar[THIRDS[0]]), sum(in_vstar[THIRDS[2]])
            is_early = statistics.mean(early) >= THRESHOLD
            is_rare = last_sum <= first_sum / 10
            self.verdicts.append(
                f"P2 ({n_pass} passengers): early {'HELD' if is_early else 'FAILED'} (recall with support two from the first third alone {self.spread(early)}); "
                f"rarely late {'HELD' if is_rare else 'FAILED'} (rows in V* cells: first third {first_sum:.0f}, last third {last_sum:.0f}, summed over seeds)."
            )
            if not is_early:
                self.keep(
                    f"P2 early ({n_pass} passengers)",
                    recs[0],
                    recs[0]["in_scope"][THIRDS[0]]["H"]["cells"]["conflicts"],
                )
            if not is_rare:
                self.keep(
                    f"P2 rarely late ({n_pass} passengers)",
                    recs[0],
                    {
                        k: v
                        for k, v in recs[0]["in_scope"][THIRDS[2]]["H"]["cells"][
                            "rows_per_cell"
                        ].items()
                        if k in wanted
                    },
                )
        self.table(
            [
                "passengers",
                "n",
                "recall, any",
                "recall, two",
                "seeds >= 0.8 (any)",
                "seeds >= 0.8 (two)",
            ],
            rows,
        )
        self.add("## Table 4. Source (b), failure on: first conflict", "")
        self.table(["passengers", "in-scope rows of `pickup`", "episodes", "first conflict in a V* cell, any", "first with support two",
                    "steps to recall 0.8 (two)", "conflicting cells outside V* (all seeds)"], first_rows)  # fmt: skip
        self.add("## Table 5. Source (b), failure on: each third of training alone", "")
        self.table(["passengers", "third", "in-scope rows", "recall from this third, any", "recall from this third, two",
                    "rows in V* cells per seed", "rows in V* cells, all seeds"], third_rows)  # fmt: skip

    # ------------------------------------------------------------------ checks, flattened
    def checks(
        self, name: str, table: str = "in_scope"
    ) -> list[tuple[str, Record, Record, Record]]:
        """(setting label, record, cells, check) of a candidate, for every selection that has a check.

        Source (a): every prefix (cells are those of the whole log). Source (b): the whole run
        and every third, of the in-scope rows or of all rows.
        """
        found: list[tuple[str, Record, Record, Record]] = []
        for r in self.records:
            if r["source"] == "a" and table == "in_scope":
                for failure, setting in r["settings"].items():
                    for n, by_name in setting["prefixes"].items():
                        label = f"a, {r['passengers']} passengers, cap {r['cap']}, failure {failure}, n {int(n):,}"
                        found.append(
                            (label, r, setting["whole"][name]["cells"], by_name[name]["check"])
                        )
            elif r["source"] == "b":
                for part, by_name in r[table].items():
                    if name in by_name:
                        label = f"b, {r['passengers']} passengers, failure {onoff(r['failure'])}, {part}"
                        found.append((label, r, by_name[name]["cells"], by_name[name]["check"]))
        return found

    def controls(self) -> None:
        """Negative controls (P3, P5, all rows), dest(P) (P4) and the constant column (P6)."""
        self.add("## Table 6. Negative controls: cells with two outcomes and blames", "",
                 "A check is one (run, failure setting, prefix or third). Cells are counted once per run and failure setting.", "")  # fmt: skip
        rows = []
        for title, name, table, what in (
            ("P3, negative control N, in-scope rows", "N", "in_scope", None),
            ("P5, H with failure off, in-scope rows", "H", "in_scope", "off"),
            ("N-out, failure off, table of all rows (source (b))", "N-out", "all_rows", None),
        ):
            for source in ("a", "b"):
                found = [
                    c
                    for c in self.checks(name, table)
                    if c[0].startswith(source) and (what is None or f"failure {what}" in c[0])
                ]
                if not found:
                    continue
                cells_seen: dict[int, Record] = {}
                for _, _, cells, _ in found:
                    cells_seen[id(cells)] = cells
                conflicts = sum(len(c["conflicts"]) for c in cells_seen.values())
                blames = sum(len(self.own_blames(ch)) for _, _, _, ch in found)
                unexplained = sum(
                    v["unexplained_profiles"]
                    for _, _, _, ch in found
                    for v in ch["targets"].values()
                    if v.get("own") and v.get("groups")
                )
                with_dest = sum(DEST in b["columns"] for _, _, _, ch in found for b in ch["blames"])
                added = sum(len(v) for _, _, _, ch in found for v in self.loop_added(ch).values())
                kinds = Counter(
                    f"`{b['target']}` blames `{' & '.join(b['columns'])}`"
                    for _, _, _, ch in found
                    for b in self.own_blames(ch)
                )
                by_kind = "; ".join(f"{k}: {v}" for k, v in sorted(kinds.items())) or "none"
                rows.append(
                    [
                        title,
                        source,
                        str(len(found)),
                        str(conflicts),
                        str(blames),
                        str(unexplained),
                        str(added),
                        str(with_dest),
                        by_kind,
                    ]
                )
                failed = conflicts + (
                    0 if name == "H" else blames + unexplained + added + with_dest
                )
                key = f"{title}, source ({source})"
                self.verdicts.append(f"{key}: {'HELD' if failed == 0 else 'FAILED'} ({conflicts} cells with two outcomes"
                                     + ("" if name == "H" else f", {blames} blames, {unexplained} unexplained profiles, {added} loop additions on own targets, {with_dest} blames with dest(P)") + f"; {len(found)} checks)." + ("" if name == "H" or not blames else f" The blames: {by_kind}."))  # fmt: skip
                if failed:
                    for label, r, cells, ch in found:
                        if cells["conflicts"] or (name != "H" and self.own_blames(ch)):
                            self.keep(
                                key,
                                r,
                                {
                                    "where": label,
                                    "cells": cells["conflicts"],
                                    "blames": self.own_blames(ch)[:2],
                                },
                            )
                            break
        self.table(["control", "source", "checks", "cells with two outcomes", "exact blames on own targets", "unexplained profiles on own targets",
                    "loop additions on own targets", "blames that include dest(P)", "the blames, by target and column (checks)"], rows)  # fmt: skip
        # P4: dest(P) under H.
        self.add("## Table 7. P4: `dest(P,Location)` under H (in-scope rows, n >= 1,000)", "")
        rows = []
        failures = 0
        for source in ("a", "b"):
            for failure in ("on", "off"):
                found = [
                    c
                    for c in self.checks("H")
                    if c[0].startswith(source) and f"failure {failure}" in c[0]
                ]
                alone = [
                    (label, r, b)
                    for label, r, _, ch in found
                    for b in ch["blames"]
                    if b["columns"] == [DEST] and b["support"] >= 2
                ]
                once = sum(
                    b["columns"] == [DEST] and b["support"] < 2
                    for _, _, _, ch in found
                    for b in ch["blames"]
                )
                joint = sum(
                    DEST in b["columns"] and len(b["columns"]) > 1
                    for _, _, _, ch in found
                    for b in ch["blames"]
                )
                added = sum(
                    DEST in v for _, _, _, ch in found for v in self.loop_added(ch).values()
                )
                largest = [
                    c
                    for c in found
                    if c[0].endswith(f"n {self.prefixes[-1]:,}") or c[0].endswith("whole")
                ]
                coverage = [
                    float(ch["coverage"].get(f"{DEST}|reward", 0)) for _, _, _, ch in largest
                ]
                failures += len(alone) + added + sum(v == 0 for v in coverage)
                rows.append([source, failure, str(len(found)), str(len(alone)), str(once), str(joint), str(added),
                             self.spread(coverage, 0), f"{sum(v > 0 for v in coverage)}/{len(coverage)}"])  # fmt: skip
                for label, r, b in alone[:1]:
                    self.keep("P4 dest(P)", r, {"where": label, "blame": b})
        self.table(["source", "failure", "checks", "blamed alone, support >= 2", "blamed alone, seen once or less", "in a joint blame", "added by the loop",
                    "coverage for reward at the largest n", "runs with coverage > 0"], rows)  # fmt: skip
        self.verdicts.append(
            f"P4 (dest(P) under H) {'HELD' if failures == 0 else 'FAILED'}: {failures} exceptions (blamed alone with support two, added by the loop, or coverage 0 at the largest n)."
        )
        # P6: in(P,taxi).
        found = self.checks("H")
        constant = sum(ch["status"].get(P_IN) == CONSTANT for _, _, _, ch in found)
        other = Counter(
            ch["status"].get(P_IN) for _, _, _, ch in found if ch["status"].get(P_IN) != CONSTANT
        )
        self.verdicts.append(
            f"P6 (in(P,taxi) under H, in-scope rows) {'HELD' if constant == len(found) else 'FAILED'}: `{CONSTANT}` in {constant}/{len(found)} checks"
            + (f"; otherwise {dict(other)}" if other else "")
            + "."
        )

    def positive(self) -> None:
        """The positive control and P7."""
        self.add("## Table 8. Positive control (`at(P,Location)` masked), source (a), failure on", "",
                 "Found = one of its 4 true violating cells has two outcomes with support two. Blamed = the per-target check blames `at(P,Location)` alone with support of at least two on an own target, at that prefix.", "")  # fmt: skip
        rows = []
        for n_pass in self.passengers:
            wanted = self.vstar("positive", n_pass, True)
            for cap in self.caps:
                recs = self.a(n_pass, cap)
                cells = [r["settings"]["on"]["whole"]["positive"]["cells"] for r in recs]
                for n in self.prefixes:
                    found = [
                        bool(self.firsts(c, wanted, "first_support_two"))
                        and self.firsts(c, wanted, "first_support_two")[0] < n
                        for c in cells
                    ]
                    any_support = [
                        bool(self.firsts(c, wanted, "first"))
                        and self.firsts(c, wanted, "first")[0] < n
                        for c in cells
                    ]
                    blamed = []
                    for r in recs:
                        check = r["settings"]["on"]["prefixes"][str(n)]["positive"]["check"]
                        blamed.append(
                            any(
                                b["columns"] == [P_AT] and b["support"] >= 2
                                for b in self.own_blames(check)
                            )
                        )
                    rows.append(
                        [
                            str(n_pass),
                            str(cap),
                            f"{n:,}",
                            f"{sum(any_support)}/{len(recs)}",
                            f"{sum(found)}/{len(recs)}",
                            f"{sum(blamed)}/{len(recs)}",
                        ]
                    )
                    if cap == 50 and n == 10_000:
                        self.verdicts.append(
                            f"P3, positive control ({n_pass} passengers) {'HELD' if all(found) else 'FAILED'}: found with support two within 10,000 steps at cap 50 in {sum(found)}/{len(recs)} seeds."
                        )
                        for r, ok in zip(recs, found, strict=True):
                            if not ok:
                                self.keep(
                                    f"P3 positive control ({n_pass} passengers)",
                                    r,
                                    r["settings"]["on"]["whole"]["positive"]["cells"]["conflicts"],
                                )
                    if cap == 50 and n == self.prefixes[-1]:
                        self.verdicts.append(
                            f"P7 ({n_pass} passengers) {'HELD' if all(blamed) else 'FAILED'}: at(P,Location) blamed alone with support two at n = {n:,}, cap 50, in {sum(blamed)}/{len(recs)} seeds."
                        )
                        for r, ok in zip(recs, blamed, strict=True):
                            if not ok:
                                self.keep(
                                    f"P7 ({n_pass} passengers)",
                                    r,
                                    r["settings"]["on"]["prefixes"][str(n)]["positive"]["check"][
                                        "blames"
                                    ],
                                )
        self.table(
            [
                "passengers",
                "cap",
                "n",
                "seeds with a true cell found, any support",
                "found, support two",
                "`at(P,Location)` blamed alone, support two",
            ],
            rows,
        )

    def all_rows(self) -> None:
        """Failure off, table of all rows: the 4 cells of V*-all."""
        self.add(
            "## Table 9. Source (b), failure off, table of all rows: the 4 cells of V*-all (no threshold)",
            "",
        )
        rows = []
        for n_pass in self.passengers:
            wanted = self.vstar("H", n_pass, False, everything=True)
            recs = self.b(n_pass, False)
            for part in ("whole", *THIRDS):
                cells = [r["all_rows"][part]["H"]["cells"] for r in recs]
                any_support = [float(sum(name in wanted for name in c["conflicts"])) for c in cells]
                two = [
                    float(
                        sum(
                            name in wanted and v["first_support_two"] is not None
                            for name, v in c["conflicts"].items()
                        )
                    )
                    for c in cells
                ]
                outside = sum(name not in wanted for c in cells for name in c["conflicts"])
                out_rows = (
                    [float(r["rows"] - r["rows_in_scope"]) for r in recs] if part == "whole" else []
                )
                rows.append([str(n_pass), part, self.spread(any_support), self.spread(two), f"{sum(v == len(wanted) for v in two)}/{len(recs)}",
                             str(outside), self.spread(out_rows, 0) if out_rows else ""])  # fmt: skip
        self.table(["passengers", "part of training", "cells of the 4 found, any support", "found, support two", "seeds with all 4 (two)",
                    "conflicting cells outside V*-all (all seeds)", "rows outside the scope"], rows)  # fmt: skip
        # What the per-target check does on this table under H.
        self.add("### The per-target check of H on the table of all rows (whole run)", "")
        rows = []
        for n_pass in self.passengers:
            recs = self.b(n_pass, False)
            for target in (
                "reward",
                "done",
                "next:at(P,Location)",
                "next:at(taxi,Location)",
                "next:in(P,taxi)",
            ):
                entries = [
                    r["all_rows"]["whole"]["H"]["check"]["targets"].get(target, {}) for r in recs
                ]
                rules = Counter(e.get("rule", "no rows") for e in entries)
                added = Counter(
                    ", ".join(e.get("added_by_loop", [])) or "nothing"
                    for e in entries
                    if "rounds" in e
                )
                first: Counter[tuple[str, str, str | None]] = Counter()
                for e in entries:
                    for test in (e.get("rounds") or [{"tests": []}])[0]["tests"]:
                        first[(test["column"], test["result"], test["result_thin"])] += 1
                exact = Counter(
                    (b["kind"], " & ".join(b["columns"]), b["treated"])
                    for r in recs
                    for b in r["all_rows"]["whole"]["H"]["check"]["blames"]
                    if b["target"] == target
                )
                rows.append([str(n_pass), f"`{target}`", "; ".join(f"{k}: {v}" for k, v in rules.items()),
                             "; ".join(f"{k}: {v}" for k, v in sorted(added.items())) or "n/a",
                             "; ".join(f"{c} {res} (thinned: {thin}): {v}" for (c, res, thin), v in sorted(first.items()) if res != "n/a") or "n/a",
                             "; ".join(f"{kind} {cols} ({treated}): {v}" for (kind, cols, treated), v in sorted(exact.items())) or "none"])  # fmt: skip
        self.table(
            [
                "passengers",
                "target",
                "rule that fired (runs)",
                "columns added by the loop (runs)",
                "first round: column, primary test, thinned test (runs)",
                "exact blames (runs)",
            ],
            rows,
        )

    def blames(self) -> None:
        """Every blame of the per-target check, with the rule and its support."""
        self.add("## Table 10. Per-target check: every blame, the rule that fired and its support", "",
                 "In-scope rows, at the largest n (source (a): n = 100,000; source (b): the whole run). `runs` = seeds with that blame. The next value of a kept summary column is not certified.", "")  # fmt: skip
        rows, coverage_rows, summary_rows = [], [], []
        settings: list[tuple[str, list[Record], Any]] = []
        for n_pass in self.passengers:
            for cap in self.caps:
                for failure in ("on", "off"):
                    recs = self.a(n_pass, cap)
                    settings.append((f"a, {n_pass} passengers, cap {cap}, failure {failure}", recs,
                                     lambda r, name, f=failure: r["settings"][f]["prefixes"][str(self.prefixes[-1])][name]["check"]))  # fmt: skip
            for failing in (True, False):
                recs = self.b(n_pass, failing)
                settings.append(
                    (
                        f"b, {n_pass} passengers, failure {onoff(failing)}",
                        recs,
                        lambda r, name: r["in_scope"]["whole"][name]["check"],
                    )
                )
        for label, recs, get in settings:
            for name in ("H", "H-json", "N", "positive"):
                checks = [get(r, name) for r in recs]
                seen: dict[tuple[str, str, str, str], list[int]] = {}
                for check in checks:
                    for b in check["blames"]:
                        seen.setdefault(
                            (b["target"], b["rule"], b["kind"], " & ".join(b["columns"])), []
                        ).append(b["support"])
                    for target, added_cols in self.loop_added(check).items():
                        seen.setdefault(
                            (
                                target,
                                "independence test",
                                "added by the loop",
                                " & ".join(added_cols),
                            ),
                            [],
                        ).append(-1)
                for (target, rule, kind, cols), supports in sorted(seen.items()):
                    shown = (
                        "n/a"
                        if supports[0] < 0
                        else f"{min(supports)}-{statistics.median(supports):.0f}-{max(supports)}"
                    )
                    acted = (
                        "n/a"
                        if supports[0] < 0
                        else f"{sum(s >= 2 for s in supports)} / {sum(s == 1 for s in supports)} / {sum(s == 0 for s in supports)}"
                    )
                    rows.append(
                        [
                            label,
                            name,
                            f"`{target}`",
                            rule,
                            kind,
                            f"`{cols}`",
                            f"{len(supports)}/{len(checks)}",
                            shown,
                            acted,
                        ]
                    )
                if name in ("H", "N"):
                    masked = checks[0]["masked"] if checks else []
                    for column in masked:
                        values = [float(c["coverage"].get(f"{column}|reward", 0)) for c in checks]
                        status = Counter(c["status"].get(column) for c in checks)
                        coverage_rows.append(
                            [
                                label,
                                name,
                                f"`{column}`",
                                self.spread(values, 0),
                                "; ".join(f"{k}: {v}" for k, v in sorted(status.items())),
                            ]
                        )
                if name == "N":
                    for target in sorted(
                        {t for c in checks for t, v in c["targets"].items() if not v["own"]}
                    ):
                        entries = [
                            c["targets"][target]
                            for c in checks
                            if c["targets"][target].get("groups")
                        ]
                        share = [e["groups_with_mixed_outcomes"] / e["groups"] for e in entries]
                        summary_rows.append(
                            [
                                label,
                                f"`{target}`",
                                f"{sum(e['function_of_parents'] for e in entries)}/{len(entries)}",
                                self.spread(share, 3),
                                "not certified",
                            ]
                        )
        self.table(
            [
                "source and setting",
                "candidate",
                "target",
                "rule",
                "kind",
                "columns",
                "runs",
                "support: min-median-max",
                "acted on / seen once / no pair (runs)",
            ],
            rows,
        )
        self.add(
            "## Table 11. Coverage per masked column for reward, and status, at the largest n", ""
        )
        self.table(
            [
                "source and setting",
                "candidate",
                "masked column",
                "coverage for reward",
                "status (runs)",
            ],
            coverage_rows,
        )
        self.add("## Table 12. Summary target of N: reported only, not certified", "")
        self.table(
            [
                "source and setting",
                "target",
                "runs in which it is a function of its parents",
                "share of groups with mixed outcomes",
                "note",
            ],
            summary_rows,
        )

    def json_candidate(self) -> None:
        """H against H-json."""
        cell_runs = cell_differ = 0
        blame_differ: Counter[str] = Counter()
        checks_h, checks_j = self.checks("H"), self.checks("H-json")
        for (_, _, cells_h, check_h), (_, _, cells_j, check_j) in zip(
            checks_h, checks_j, strict=True
        ):
            cell_runs += 1
            strip = {
                self.short(k): (v["first"], v["first_support_two"])
                for k, v in cells_h["conflicts"].items()
            }
            plain = {
                self.short(k): (v["first"], v["first_support_two"])
                for k, v in cells_j["conflicts"].items()
            }
            cell_differ += strip != plain
            mine = Counter(
                (b["target"], b["kind"], tuple(b["columns"])) for b in self.own_blames(check_h)
            )
            theirs = Counter(
                (b["target"], b["kind"], tuple(b["columns"])) for b in self.own_blames(check_j)
            )
            for key in set(mine) ^ set(theirs):
                blame_differ[
                    f"{key[0]}: {key[1]} {' & '.join(key[2])} ({'H only' if key in mine else 'H-json only'})"
                ] += 1
        self.add("## Table 13. H (`taxi.yaml`) against H-json (`pickup.json`)", "",
                 f"Cells with two outcomes and their first steps differ in {cell_differ} of {cell_runs} checks (the constant column `in(P,taxi)` left out of the cell name).", "")  # fmt: skip
        self.table(
            ["blame present under one candidate only", "checks"],
            [[k, str(v)] for k, v in sorted(blame_differ.items())] or [["none", "0"]],
        )
        self.verdicts.append(
            f"H against H-json: cells and first steps differ in {cell_differ}/{cell_runs} checks; {len(blame_differ)} kinds of blame are present under one candidate only (Table 13)."
        )

    def simulator(self) -> None:
        """Logged conflicts against the simulator's counterexamples."""
        self.add("## Table 14. Logged conflicts and the simulator's counterexamples (failure on)", "",
                 "A logged conflict cell matches when a counterexample of the existing sampling verifier has the same abstract state and action. The blamed column is given on each side and need not be equal.", "")  # fmt: skip
        rows = []
        for n_pass in self.passengers:
            sims = [
                r for r in self.records if r["source"] == "simulator" and r["passengers"] == n_pass
            ]
            if not sims:
                rows.append([str(n_pass), "no record", "", "", "", "", ""])
                continue
            sim = sims[0]
            cells = {c["cell_a"] for c in sim["counterexamples"]}
            wanted = self.vstar("H", n_pass, True)
            responsible = Counter(" & ".join(c["responsible"]) for c in sim["counterexamples"])
            both = sum(c["cell_a"] == c["cell_b"] for c in sim["counterexamples"])
            for label, logs in (
                *(
                    (
                        f"a, cap {cap}, n = {self.prefixes[-1]:,}",
                        [r["settings"]["on"]["whole"]["H"]["cells"] for r in self.a(n_pass, cap)],
                    )
                    for cap in self.caps
                ),
                (
                    "b, whole run",
                    [r["in_scope"]["whole"]["H"]["cells"] for r in self.b(n_pass, True)],
                ),
            ):
                matched = [float(sum(name in cells for name in c["conflicts"])) for c in logs]
                rows.append([str(n_pass), f"{sim['violations']} violations in {sim['pairs_tested']} pairs; {sim['stored']} stored; {len(cells)} distinct cells, {len(cells & wanted)} in V*; same cell on both sides in {both}/{sim['stored']}",
                             "; ".join(f"{k}: {v}" for k, v in sorted(responsible.items())), label,
                             self.spread([float(len(c["conflicts"])) for c in logs]), self.spread(matched), f"of {len(cells)}"])  # fmt: skip
        self.table(
            [
                "passengers",
                "simulator",
                "nodes the simulator blames (counterexamples)",
                "log",
                "logged conflict cells",
                "of them matching a counterexample cell",
                "counterexample cells",
            ],
            rows,
        )
        self.add(
            "Columns the log blames for the same conflicts: Table 10, candidate H, targets `reward` and `done`.",
            "",
        )

    def final_policy(self) -> None:
        """Share of V* the final policy visits."""
        self.add("## Table 15. Final policy: 100 episodes at epsilon 0 after training", "")
        rows = []
        for n_pass in self.passengers:
            for failing in (True, False):
                recs = self.b(n_pass, failing)
                table = "in_scope" if failing else "all_rows"
                wanted = self.vstar("H", n_pass, failing, everything=not failing)
                share = [
                    sum(k in wanted for k in r["final_policy"][table]) / len(wanted) for r in recs
                ]
                rows_in = [
                    float(sum(sum(v) for k, v in r["final_policy"][table].items() if k in wanted))
                    for r in recs
                ]
                rows.append([str(n_pass), onoff(failing), "V* (12 cells), in-scope rows" if failing else "V*-all (4 cells), all rows",
                             self.spread(share), self.spread(rows_in, 1), self.spread([r["final_policy"]["success"] for r in recs]),
                             self.spread([float(r["final_policy"]["rows"]) for r in recs], 0)])  # fmt: skip
        self.table(
            [
                "passengers",
                "failure",
                "cells",
                "share of the cells visited",
                "rows in those cells",
                "episodes that succeed",
                "rows of `pickup`",
            ],
            rows,
        )

    def score(self) -> None:
        """P8: the score."""
        self.add("## Table 16. P8: the score (failure on, in-scope rows; lower is better)", "",
                 "Errors on own targets, held-out trajectories (20%). Size = kept columns not about P. Not part of the gate.", "")  # fmt: skip
        rows = []
        settings: list[tuple[str, list[Record]]] = []
        for n_pass in self.passengers:
            for cap in self.caps:
                settings.append(
                    (
                        f"a, {n_pass} passengers, cap {cap}, n = {self.meta['steps_a']:,}",
                        [r["settings"]["on"]["whole"] for r in self.a(n_pass, cap)],
                    )
                )
            settings.append(
                (
                    f"b, {n_pass} passengers, whole run",
                    [r["in_scope"]["whole"] for r in self.b(n_pass, True)],
                )
            )
        for label, wholes in settings:
            scores = {
                name: [w[name]["score"] for w in wholes]
                for name in ("H", "H-json", "N", "positive")
            }
            for name, values in scores.items():
                rows.append([label, name, self.spread([float(s["errors"]) for s in values], 1), str(values[0]["size"]),
                             self.spread([float(s["score"]) for s in values], 1), self.spread([float(s["unseen"]) for s in values], 0),
                             self.spread([float(s["held_out_rows"]) for s in values], 0), self.spread([float(s["errors_on_summary_targets"]) for s in values], 1)])  # fmt: skip
            mean = {
                name: statistics.mean(s["score"] for s in values) for name, values in scores.items()
            }
            better = sum(
                n["score"] < h["score"] for n, h in zip(scores["N"], scores["H"], strict=True)
            )
            worst = sum(
                p["score"] > max(n["score"], h["score"])
                for p, n, h in zip(scores["positive"], scores["N"], scores["H"], strict=True)
            )
            first, second = mean["N"] < mean["H"], mean["positive"] > max(mean["N"], mean["H"])
            self.verdicts.append(
                f"P8 ({label}): N better than H {'HELD' if first else 'FAILED'} (mean {mean['N']:.1f} against {mean['H']:.1f}; {better}/{len(wholes)} seeds); "
                f"positive control worst {'HELD' if second else 'FAILED'} (mean {mean['positive']:.1f}; {worst}/{len(wholes)} seeds)."
            )
        self.table(
            [
                "source and setting",
                "candidate",
                "errors",
                "size",
                "score",
                "unseen held-out rows",
                "held-out rows",
                "errors on summary targets (not in the score)",
            ],
            rows,
        )

    # ------------------------------------------------------------------ output
    @traced
    def write(self) -> None:
        """Build every table and write ``tables.md`` and ``examples.json``."""
        for step in (
            self.source_a_recall, self.source_b_recall, self.controls, self.positive, self.all_rows,
            self.blames, self.json_candidate, self.simulator, self.final_policy, self.score,
        ):  # fmt: skip
            step()
        counts = Counter(r["source"] for r in self.records)
        train = [r["train_seconds"] for r in self.records if r["source"] == "b"]
        head = [
            "# E1 tables", "",
            f"Run: git hash `{self.meta['git_hash']}`; command `{self.meta['command']}`; config `{self.meta['config']}`; seeds 0-{self.meta['seeds'] - 1}; "
            f"passengers {self.meta['passengers']}; source (a) {self.meta['steps_a']:,} steps at caps {self.meta['caps']}; source (b) {self.meta['steps_b']:,} steps; "
            f"{self.meta['permutations']} permutations, {self.meta['draws']} draws; wall time {self.meta['wall_seconds']} s; stopped by time limit: {self.meta['stopped_by_time_limit']}; "
            f"task errors: {len(self.meta['errors'])}.",
            f"Records: {dict(counts)}. Training runs took {min(train):.0f} to {max(train):.0f} s each." if train else f"Records: {dict(counts)}.",
            f"Logs: {self.meta['log_seed_a']}. Training: {self.meta['train_seed_b']}. Tests: {self.meta['test_seed']}.",
            f"Answer key: `truth/truth.json`, git hash `{self.truth['git_hash']}`.", "",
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
    parser.add_argument("--out", default="results/data_driven/e1")
    args = parser.parse_args(argv)
    with run_log("summarise_data_driven_e1", args.out, argv):
        Summary(Path(args.out)).write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
