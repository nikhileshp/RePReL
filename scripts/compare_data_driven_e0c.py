"""Verdicts of experiment E0c: the E0b Grabber checks under the new column rule.

Reads the records of the rerun under the new rule (``<out>/raw``), the records of a rerun of
E0b under the old rule (``<reference>/raw``) and the two answer keys; writes
``<out>/tables.md``.

    uv run python scripts/compare_data_driven_e0c.py --reference DIR \
        [--out results/data_driven/e0c] [--old-truth results/data_driven/e0b/truth/truth.json]
"""

# ruff: noqa: E501  (table rows are kept on one line each)
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from reprel.logging.runlog import note, run_log, traced

Record = dict[str, Any]
COLUMN = "others:on_agent_cell"
DOMAINS = ("grabber_distinct", "grabber_shared")
VARIANTS = ("e0", "e0b")
MAIN = ("reward", "done")
KEY_FIELDS = (
    "parents",
    "group_parents",
    "extended_parents",
    "constant",
    "not_a_function",
    "never_alone",
)


def key(record: Record) -> tuple[Any, ...]:
    """What identifies a check."""
    return tuple(
        record[k] for k in ("domain", "operator", "failure", "n", "seed", "candidate", "column")
    )


def added(report: Record, target: str) -> list[str]:
    """Columns the loop added for ``target``."""
    rounds = report["rounds"].get(target, [])
    return list(rounds[-1]["added"]) if rounds else []


def verdict(report: Record) -> dict[str, Any]:
    """The verdict of one check under one rule variant (see the README, section 4)."""
    return {
        "kept": report["kept"], "masked": report["masked"], "targets": report["targets"],
        "rule": report["rule"], "unexplained": report["unexplained"],
        "blames": sorted(
            (b["target"], b["kind"], tuple(b["columns"]), b["support"], b["conflicts"])
            for b in report["blames"]
        ),
        "added": {t: added(report, t) for t in report["targets"]},
        "coverage": report["coverage"], "status": report["status"],
    }  # fmt: skip


def load(folder: Path) -> dict[tuple[Any, ...], Record]:
    """Check -> record, for the two Grabber domains."""
    records: dict[tuple[Any, ...], Record] = {}
    for domain in DOMAINS:
        for record in json.loads((folder / "raw" / f"{domain}.json").read_text()):
            records[key(record)] = record
    return records


@traced
def run(out: Path, reference: Path, old_truth: Path) -> int:
    """Judge R1 to R3 and write the tables."""
    new, old = load(out), load(reference)
    truth_new = json.loads((out / "truth" / "truth.json").read_text())
    truth_old = json.loads(old_truth.read_text())
    meta = json.loads((out / "meta.json").read_text())
    lines: list[str] = []
    verdicts: list[str] = []

    def differing(domain: str, operator: str) -> tuple[int, int, int, Counter[str], int]:
        """(checks, checks only on one side, checks with another verdict, parts, unequal records)."""
        mine = {k for k in new if k[0] == domain and k[1] == operator}
        theirs = {k for k in old if k[0] == domain and k[1] == operator}
        parts: Counter[str] = Counter()
        other = unequal = 0
        for k in sorted(mine & theirs, key=repr):
            changed = False
            for variant in VARIANTS:
                a, b = verdict(new[k][variant]), verdict(old[k][variant])
                for part in a:
                    if a[part] != b[part]:
                        parts[f"{variant}: {part}"] += 1
                        changed = True
            other += changed
            unequal += new[k] != old[k]
        return len(mine | theirs), len(mine ^ theirs), other, parts, unequal

    # ---------------------------------------------------------------- answer keys
    lines += ["## Table 1. Answer key under the two rules (in scope)", "",
              "| setting | fields that differ | `others:on_agent_cell` constant (old / new) |", "|---|---|---|"]  # fmt: skip
    key_differences: dict[tuple[str, str], int] = {}
    for name in sorted(truth_new):
        if not name.endswith("/in_scope"):
            continue
        domain, operator = name.split("/")[:2]
        fields = [f for f in KEY_FIELDS if truth_new[name].get(f) != truth_old[name].get(f)]
        key_differences[(domain, operator)] = key_differences.get((domain, operator), 0) + len(
            fields
        )
        constant = " / ".join(
            "yes" if COLUMN in t[name]["constant"] else "no" for t in (truth_old, truth_new)
        )
        lines.append(f"| {name} | {', '.join(fields) or 'none'} | {constant} |")
    # ---------------------------------------------------------------- R1 and the other settings
    lines += ["", "## Table 2. Checks and verdicts against E0b (old rule, rerun on this machine)", "",
              "| domain | operator | checks | on one side only | other verdict | parts that differ (checks) | records not equal in every field |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for domain in DOMAINS:
        for operator in ("get", "put"):
            checks, one_side, other, parts, unequal = differing(domain, operator)
            shown = "; ".join(f"{p}: {c}" for p, c in sorted(parts.items())) or "none"
            lines.append(
                f"| {domain} | {operator} | {checks} | {one_side} | {other} | {shown} | {unequal} |"
            )
            if (domain, operator) == ("grabber_distinct", "get"):
                failed = one_side + other + key_differences[(domain, operator)]
                verdicts.append(
                    f"R1 {'HELD' if failed == 0 else 'FAILED'}: {checks} checks of distinct get; {one_side} on one side only, "
                    f"{other} with another verdict, {key_differences[(domain, operator)]} answer-key fields differ; "
                    f"{unequal} records differ in some field (p-values included)."
                )
    # ---------------------------------------------------------------- R2
    lines += ["", "## Table 3. R2: `others:on_agent_cell` in `put`", "",
              "| domain | checks | column masked | status `untested` | coverage 0 for every target | column kept | in a blame | run as added candidate | constant in the key |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    exceptions = 0
    for domain in DOMAINS:
        recs = [r for k, r in new.items() if k[0] == domain and k[1] == "put"]
        masked = untested = covered = kept = blamed = 0
        for r in recs:
            for variant in VARIANTS:
                rep = r[variant]
                kept += COLUMN in rep["kept"]
                if COLUMN in rep["masked"]:
                    masked += 1
                    untested += rep["status"][COLUMN] == "untested"
                    covered += all(
                        v == 0 for c, v in rep["coverage"].items() if c.split("|")[0] == COLUMN
                    )
                blamed += any(COLUMN in b["columns"] for b in rep["blames"])
                blamed += any(COLUMN in added(rep, t) for t in rep["targets"])
        as_candidate = sum(r["column"] == COLUMN for r in recs)
        is_constant = all(
            COLUMN in truth_new[f"{domain}/put/fail={f}/in_scope"]["constant"]
            for f in (False, True)
        )
        exceptions += (
            (masked - untested)
            + (masked - covered)
            + kept
            + blamed
            + as_candidate
            + (not is_constant)
        )
        lines.append(
            f"| {domain} | {len(recs)} x 2 variants | {masked} | {untested} | {covered} | {kept} | {blamed} | {as_candidate} | {'yes' if is_constant else 'no'} |"
        )
    verdicts.append(f"R2 {'HELD' if exceptions == 0 else 'FAILED'}: {exceptions} exceptions.")
    # ---------------------------------------------------------------- R3
    lines += ["", "## Table 4. R3: `grabber_shared` `get`, true parents, `E0b` rule", "",
              "| failure | n | runs | with unexplained conflicts on reward | on done | exact blames on reward or done | blamed by the loop for reward or done |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    blames, short = 0, False
    sizes = sorted({k[3] for k in new})
    for failure in (False, True):
        for n in sizes:
            recs = [
                r
                for k, r in new.items()
                if k[:6] == ("grabber_shared", "get", failure, n, k[4], "true")
            ]
            reward = sum(r["e0b"]["unexplained"]["reward"] > 0 for r in recs)
            done = sum(r["e0b"]["unexplained"]["done"] > 0 for r in recs)
            exact = sum(b["target"] in MAIN for r in recs for b in r["e0b"]["blames"])
            loop = sum(len(added(r["e0b"], t)) for r in recs for t in MAIN)
            blames += exact + loop
            short |= n == sizes[-1] and (reward < len(recs) or done < len(recs))
            lines.append(
                f"| {'on' if failure else 'off'} | {n} | {len(recs)} | {reward} | {done} | {exact} | {loop} |"
            )
    verdicts.append(
        f"R3 {'HELD' if blames == 0 and not short else 'FAILED'}: {blames} blames on reward or done; "
        f"unexplained conflicts on reward and on done in every run at n = {sizes[-1]}: {'no' if short else 'yes'}."
    )
    head = [
        "# E0c tables", "",
        f"Run under the new rule: git hash `{meta['git_hash']}`; `{meta['command']}`; seeds 0-{meta['seeds'] - 1}; sizes {meta['sizes']}; "
        f"{meta['permutations']} permutations; {meta['draws']} draws; wall time {meta['wall_seconds']} s. Reference (old rule): `{reference}`.", "",
        "## Verdicts", "", *(f"- {v}" for v in verdicts), "",
    ]  # fmt: skip
    (out / "tables.md").write_text("\n".join(head + lines) + "\n")
    for v in verdicts:
        note(v)
        print(v)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the tables inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e0c")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--old-truth", default="results/data_driven/e0b/truth/truth.json")
    args = parser.parse_args(argv)
    with run_log("compare_data_driven_e0c", args.out, argv):
        return run(Path(args.out), Path(args.reference), Path(args.old_truth))


if __name__ == "__main__":
    raise SystemExit(main())
