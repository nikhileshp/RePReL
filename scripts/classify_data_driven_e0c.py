"""E0c: the verdicts that differ from E0b, classified by target. Reads existing output only.

For every check present under both rules and both rule variants, the verdict is compared
target by target: the rule used, the number of unexplained profiles, the exact blames, the
columns added by the loop, and the coverage of every masked column. A target is an *own*
target (reward, done, next value of an own or global column) or a *summary* target (next
value of a summary column). Each difference on an own target is put in one class:

- ``column constant``: it is the coverage of ``others:on_agent_cell`` itself, or blames that
  become equal once ``others:on_agent_cell`` is taken out of the old blames (a joint blame
  with one column left becomes a blame of that column alone);
- ``other``: anything else.

    uv run python scripts/classify_data_driven_e0c.py --reference DIR [--out results/data_driven/e0c]

Writes ``<out>/by_target.md``. Exit code 1 if an own-target difference is in class ``other``.
"""

# ruff: noqa: E501  (table rows are kept on one line each)
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from compare_data_driven_e0c import COLUMN, DOMAINS, VARIANTS, added, load

from reprel.logging.runlog import _git_hash, note, run_log, traced

SUMMARY = "next:others:"
Blame = tuple[str, tuple[str, ...]]


def kind_of(target: str) -> str:
    """``own`` or ``summary``."""
    return "summary" if target.startswith(SUMMARY) else "own"


def blames(report: dict[str, Any], target: str, drop: bool) -> Counter[Blame]:
    """Blames of one target as (kind, columns); with ``drop`` the column is taken out first.

    Support and the number of groups are left out when ``drop`` is set: pairs that differed
    only in the dropped column no longer count, so these numbers may change with it.
    """
    out: Counter[Blame] = Counter()
    for b in report["blames"]:
        if b["target"] != target:
            continue
        columns = tuple(c for c in b["columns"] if not (drop and c == COLUMN))
        if not columns:
            continue
        kind = "blamed" if len(columns) == 1 else "jointly blamed"
        out[(kind if drop else b["kind"], columns)] += 1 if drop else 0
        if not drop:
            out[(b["kind"], columns, b["support"], b["conflicts"])] += 1  # type: ignore[index]
    return Counter(set(out)) if drop else out


@traced
def run(out: Path, reference: Path) -> int:
    """Classify and write the table."""
    new, old = load(out), load(reference)
    counts: Counter[tuple[str, str, str, str, str]] = Counter()
    checks: dict[tuple[str, str, str], set[Any]] = {}
    examples: dict[tuple[str, str, str, str, str], str] = {}
    for key in sorted(set(new) & set(old), key=repr):
        domain, operator = key[0], key[1]
        for variant in VARIANTS:
            a, b = new[key][variant], old[key][variant]
            for target in sorted(set(a["targets"]) | set(b["targets"])):
                which = kind_of(target)
                found: list[tuple[str, str]] = []
                if a["rule"].get(target) != b["rule"].get(target):
                    found.append(("rule", "other"))
                if a["unexplained"].get(target) != b["unexplained"].get(target):
                    found.append(("unexplained profiles", "other"))
                if added(a, target) != added(b, target):
                    found.append(("columns added by the loop", "other"))
                if blames(a, target, False) != blames(b, target, False):
                    same = set(blames(a, target, True)) == set(blames(b, target, True))
                    found.append(("exact blames", "column constant" if same else "other"))
                for column in sorted(
                    {
                        c.split("|")[0]
                        for c in (*a["coverage"], *b["coverage"])
                        if c.split("|")[1] == target
                    }
                ):
                    name = f"{column}|{target}"
                    if a["coverage"].get(name) != b["coverage"].get(name):
                        mine = column == COLUMN and a["coverage"].get(name) == 0
                        found.append(
                            (
                                f"coverage of {'the column' if column == COLUMN else 'another column'}",
                                "column constant" if mine else "other",
                            )
                        )
                for part, cls in found:
                    # The classes are for own targets only.
                    cls = cls if which == "own" else "n/a"
                    slot = (domain, operator, which, part, cls)
                    counts[slot] += 1
                    checks.setdefault((domain, operator, which), set()).add(key)
                    examples.setdefault(
                        slot,
                        f"{variant}, {target}, failure {key[2]}, n {key[3]}, seed {key[4]}, {key[5]} {key[6]}".strip(),
                    )
    lines = [
        "# E0c: verdicts that differ from E0b, by target", "",
        f"Git hash `{_git_hash()}`; `uv run python scripts/classify_data_driven_e0c.py --reference <old-rule rerun>`.",
        "Existing records only; nothing was run. A count is a (check, rule variant, target) with that difference.", "",
        "| domain | operator | target class | checks with a difference there | what differs | class | count | first example |", "|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    bad = 0
    for (domain, operator, which, part, cls), count in sorted(counts.items()):
        bad += count if (which == "own" and cls == "other") else 0
        lines.append(
            f"| {domain} | {operator} | {which} | {len(checks[(domain, operator, which)])} | {part} | {cls} | {count} | {examples[(domain, operator, which, part, cls)]} |"
        )
    lines += [
        "",
        "Status of a column is not per target and is not in this table (see `tables.md`, Table 2).",
        "",
    ]
    for domain in DOMAINS:
        for operator in ("get", "put"):
            own = len(checks.get((domain, operator, "own"), ()))
            summary = len(checks.get((domain, operator, "summary"), ()))
            lines.append(
                f"- {domain} `{operator}`: {own} checks differ on an own target, {summary} on a summary target."
            )
    lines += ["", f"Own-target differences in class `other`: {bad}.", ""]
    (out / "by_target.md").write_text("\n".join(lines))
    note(f"own-target differences of class other: {bad}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the table inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e0c")
    parser.add_argument("--reference", required=True)
    args = parser.parse_args(argv)
    with run_log("classify_data_driven_e0c", args.out, argv):
        return run(Path(args.out), Path(args.reference))


if __name__ == "__main__":
    raise SystemExit(main())
