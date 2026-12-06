"""Gate 0: the new evaluate and update on the stored rows, against the earlier loop.

Three things are written, each to its own file under ``<out>``:

``provenance.json``  For each of the 20 gate logs: the collection folder it is read from,
    and whether its files match the checksums stored with the earlier records. Where a log
    is in two folders the two copies are compared as well.
``reference_nodes.json``  The reference of the gate: the earlier loop (``run_waiting_loop``,
    unchanged) run again on the 20 logs with the addable variables restricted to the node
    variables of the stored table (its own columns; no summary variable).
``gate0.json``, ``gate0.md``  The new code with the frozen-loop settings on the same rows and
    the same variables, compared with that reference: the additions as (variable, step) in
    order, and what is left of the conflicts. As a check of the re-collected rows, the
    stored loops of the earlier experiment (which could add the summary variables) are
    replayed too and compared with their stored records.

No new environment data and no LLM call. The earlier loop may use a statistical test; the
new code does not.

    uv run python scripts/dynabs_gate0.py [--rows <folder> ...] \
        [--records results/data_driven/e1d/loop.json] [--out results/dynabs/stage0]
"""

# ruff: noqa: E501  (table headers are kept on one line each)

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from reprel.core.state import State
from reprel.data_driven.loop import run_waiting_loop
from reprel.data_driven.stored import load_rows
from reprel.dynabs.replay import additions, first_difference, replay
from reprel.dynabs.settings import FROZEN
from reprel.logging.runlog import _git_hash, note, run_log, traced

# The operator of the stored rows, and the stored variable the earlier loop could not add
# (its control variable). The name is the stored table's; the new code gives it no meaning.
OPERATOR = "pickup"
# The folders the rows were collected into again, in the order they are looked in.
ROW_FOLDERS = (
    "results/dynabs/stage0",
    "results/dynabs/stage0_p2",
    "results/dynabs/stage0_p3_1009",
)
NOT_ADDABLE = "others:in_taxi"
# The 20 runs of the gate: learner logs with the failure rule, from the hand-written start.
GATE_SOURCE, GATE_FAILURE, GATE_START = "b", True, "H"


def log_name(source: str, passengers: int, failing: bool, seed: int) -> str:
    """File name of a stored log (the naming of the collection script)."""
    if source == "a":
        return f"a_{passengers}_50_{seed}_{'on' if failing else 'off'}"
    return f"b_{passengers}_{str(failing).lower()}_{seed}"


def in_gate(record: dict[str, Any], start: str) -> bool:
    """True for the 20 loops the gate is about."""
    return (
        record["source"] == GATE_SOURCE
        and record["failure"] == GATE_FAILURE
        and start == GATE_START
    )


def name_of(record: dict[str, Any]) -> str:
    """File name of the log of a stored record."""
    return log_name(record["source"], record["passengers"], record["failure"], record["seed"])


def find(folders: list[Path], name: str) -> list[Path]:
    """The collection folders that hold both files of a log, in the order given."""
    return [
        f
        for f in folders
        if (f / "raw" / f"{name}.npz").exists() and (f / "raw" / f"{name}.pkl").exists()
    ]


def digest(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content_digest(path: Path) -> str:
    """SHA-256 of what ``load_rows`` reads from a log, written in a fixed order.

    The .pkl file holds example states, which are sets; the bytes of a pickled set depend
    on the process that wrote it. This digest sorts every set first, so two logs with the
    same content have the same digest whichever process wrote them.
    """
    table, arrays, extra = load_rows(path)
    sha = hashlib.sha256()
    for key in sorted(arrays):
        sha.update(key.encode())
        sha.update(np.ascontiguousarray(arrays[key]).tobytes())

    def fixed(value: Any) -> str:
        """A text form of ``value`` in which sets and states are sorted."""
        if isinstance(value, State):
            return f"State({sorted(map(str, value.atoms))},{sorted(map(str, value.objects))})"
        if isinstance(value, (set, frozenset)):
            return "{" + ",".join(sorted(fixed(v) for v in value)) + "}"
        if isinstance(value, dict):
            return "{" + ",".join(f"{fixed(k)}:{fixed(v)}" for k, v in value.items()) + "}"
        if isinstance(value, (tuple, list)):
            return "(" + ",".join(fixed(v) for v in value) + ")"
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return fixed(dataclasses.astuple(value))
        return repr(value)

    small = (
        table.columns, table.own_columns, table.actions, list(table.values),
        list(table.rewards), list(table.endings), table.examples, extra,
    )  # fmt: skip
    sha.update(fixed(small).encode())
    return sha.hexdigest()


@traced
def provenance(
    folders: list[Path], records: list[dict[str, Any]], stored: Path
) -> list[dict[str, Any]]:
    """Where each gate log comes from and whether it matches the stored checksums."""
    # Each line of the checksum file: "<digest>  <relative path>".
    wanted: dict[str, str] = {}
    for line in stored.read_text().splitlines():
        if line.strip():
            sha, name = line.split()
            wanted[name] = sha
    found: list[dict[str, Any]] = []
    for record in records:
        name = name_of(record)
        holders = find(folders, name)
        entry: dict[str, Any] = {"log": name, "folders": [str(f) for f in holders]}
        if holders:
            used = holders[0]
            entry["used"] = str(used)
            for suffix in ("npz", "pkl"):
                file = f"raw/{name}.{suffix}"
                entry[f"{suffix}_matches_stored"] = digest(used / file) == wanted.get(file)
            if len(holders) > 1:
                first, second = (f / "raw" / name for f in holders[:2])
                entry["copies_npz_identical"] = digest(first.with_suffix(".npz")) == digest(
                    second.with_suffix(".npz")
                )
                entry["copies_pkl_identical"] = digest(first.with_suffix(".pkl")) == digest(
                    second.with_suffix(".pkl")
                )
                entry["copies_content_identical"] = content_digest(first) == content_digest(second)
        found.append(entry)
        note(f"{name}: {entry}")
    return found


def node_variables(table: Any) -> list[str]:
    """The node variables of a stored table: its own columns (no summary variable)."""
    return list(table.own_columns)


@traced
def reference(folders: list[Path], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The earlier loop, unchanged, on the gate logs with only node variables addable."""
    found: list[dict[str, Any]] = []
    for record in records:
        name = name_of(record)
        holders = find(folders, name)
        if not holders:
            continue
        table, arrays, _ = load_rows(holders[0] / "raw" / name)
        # The seed of the earlier scripts: experiment, source, passengers, failure, seed,
        # and the position of the start (the hand-written start is the first).
        seed = [4, 1, record["passengers"], int(record["failure"]), record["seed"], 0]
        began = time.monotonic()
        loop = run_waiting_loop(
            table, arrays, arrays["scope"], record["loops"][GATE_START]["start"],
            node_variables(table), OPERATOR, seed,
        )  # fmt: skip
        loop["seconds"] = round(time.monotonic() - began, 1)
        found.append({"log": name, "addable": node_variables(table), "loop": loop})
        note(
            f"{name}: additions {[(a['variable'], a['step'], a['how']) for a in loop['additions']]}"
        )
    return found


def left(result: Any) -> dict[str, Any]:
    """What the new code leaves unexplained on the whole log, with support two."""
    conflicts = result.ledger.supported(FROZEN.min_support)
    return {
        "conflicts": len(conflicts),
        "by_status": dict(Counter(c.status for c in conflicts)),
        "by_target": dict(Counter(c.target for c in conflicts)),
        "open_ties": [[t.target, list(t.candidates)] for t in result.open_ties],
        "kept": list(result.ledger.kept),
    }


@traced
def gate(folders: list[Path], references: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The new code on the gate logs with the same variables, against the reference."""
    found: list[dict[str, Any]] = []
    for ref in references:
        name, old = ref["log"], ref["loop"]
        table, arrays, _ = load_rows(find(folders, name)[0] / "raw" / name)
        began = time.monotonic()
        result = replay(table, arrays, old["start"], ref["addable"], FROZEN, OPERATOR)
        stored = [(a["variable"], a["step"]) for a in old["additions"]]
        new = additions(result.state)
        found.append(
            {
                "log": name,
                "reference": stored,
                "reference_how": [a["how"] for a in old["additions"]],
                "reference_waits": old["waits"],
                "reference_conflicts_left": old["conflicts_left"],
                "reference_conflicts_left_support_two": old["conflicts_left_support_two"],
                "new": new,
                "difference": first_difference(stored, new),
                "new_changes": [
                    [c.action, c.parent, c.target, c.basis, c.support, c.step]
                    for c in result.state.changes
                ],
                "new_left": left(result),
                "seconds": round(time.monotonic() - began, 1),
            }
        )
        note(f"{name}: difference {found[-1]['difference']}")
    return found


@traced
def row_check(folders: list[Path], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replay every stored loop of the earlier experiment whose rows are present."""
    found: list[dict[str, Any]] = []
    for record in records:
        name = name_of(record)
        holders = find(folders, name)
        if not holders:
            continue
        table, arrays, _ = load_rows(holders[0] / "raw" / name)
        variables = [c for c in table.columns if c != NOT_ADDABLE]
        for start, old in record["loops"].items():
            result = replay(table, arrays, old["start"], variables, FROZEN, OPERATOR)
            stored = [(a["variable"], a["step"]) for a in old["additions"]]
            new = additions(result.state)
            found.append(
                {
                    "log": name,
                    "start": start,
                    "gate_log": in_gate(record, GATE_START),
                    "stored": stored,
                    "stored_how": [a["how"] for a in old["additions"]],
                    "new": new,
                    "difference": first_difference(stored, new),
                }
            )
        note(f"{name}: done")
    return found


def report(
    where: list[dict[str, Any]],
    gated: list[dict[str, Any]],
    checked: list[dict[str, Any]],
    argv: str,
) -> list[str]:
    """The gate as a short Markdown report."""
    same = sum(g["difference"] is None for g in gated)
    lines = [
        "# Gate 0: the new evaluate and update against the earlier loop on node variables", "",
        f"Git hash `{_git_hash()}`; `uv run python scripts/dynabs_gate0.py {argv}`.", "",
        f"Gate runs compared: {len(gated)} of {len(where)} (skipped {len(where) - len(gated)}). "
        f"Same additions in the same order at the same steps: {same}; different: {len(gated) - same}.", "",
        "## Where each gate log comes from", "",
        "| log | used from | also in | .npz matches stored checksum | .pkl matches stored checksum | two copies: .npz / .pkl bytes / content |",
        "|---|---|---|---|---|---|",
    ]  # fmt: skip
    for w in where:
        copies = (
            f"{w['copies_npz_identical']} / {w['copies_pkl_identical']} / {w['copies_content_identical']}"
            if "copies_npz_identical" in w
            else "one copy"
        )
        lines.append(
            f"| {w['log']} | {w.get('used', 'ABSENT')} | {w['folders'][1:]} | "
            f"{w.get('npz_matches_stored')} | {w.get('pkl_matches_stored')} | {copies} |"
        )
    lines += ["", "## The gate: reference (earlier loop, node variables only) and new code", "",
              "| log | reference additions (variable, step, how) | new additions (variable, step) | first difference | reference: waits | reference: conflicts left (all / support two) | new: conflicts left with support two, by status | new: by target | new: open ties |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for g in gated:
        ref = [(*pair, how) for pair, how in zip(g["reference"], g["reference_how"], strict=True)]
        lines.append(
            f"| {g['log']} | {ref} | {g['new']} | {g['difference'] or 'none'} | {g['reference_waits']} | "
            f"{g['reference_conflicts_left']} / {g['reference_conflicts_left_support_two']} | "
            f"{g['new_left']['by_status']} | {g['new_left']['by_target']} | {g['new_left']['open_ties']} |"
        )
    agree = sum(c["difference"] is None for c in checked)
    lines += ["", "## Check of the re-collected rows: the stored loops of the earlier experiment", "",
              f"Stored loops replayed (they could add the summary variables): {len(checked)}; "
              f"same additions: {agree}; different: {len(checked) - agree}.", "",
              "| log | start | stored (variable, step, how) | new (variable, step) | first difference |",
              "|---|---|---|---|---|"]  # fmt: skip
    for c in checked:
        if c["difference"] is not None:
            stored = [(*pair, how) for pair, how in zip(c["stored"], c["stored_how"], strict=True)]
            lines.append(
                f"| {c['log']} | {c['start']} | {stored} | {c['new']} | {c['difference']} |"
            )
    return lines


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", default=list(ROW_FOLDERS))
    parser.add_argument("--records", default="results/data_driven/e1d/loop.json")
    parser.add_argument("--out", default="results/dynabs/stage0")
    args = parser.parse_args(argv)
    out, folders, records = Path(args.out), [Path(r) for r in args.rows], Path(args.records)
    with run_log("dynabs_gate0", out, argv):
        stored = json.loads(records.read_text())["records"]
        gate_records = [r for r in stored if in_gate(r, GATE_START)]
        where = provenance(folders, gate_records, records.parent / "raw.sha256")
        (out / "provenance.json").write_text(json.dumps(where, indent=1))
        references = reference(folders, gate_records)
        (out / "reference_nodes.json").write_text(
            json.dumps({"git_hash": _git_hash(), "records": references}, indent=1)
        )
        gated = gate(folders, references)
        checked = row_check(folders, stored)
        (out / "gate0.json").write_text(
            json.dumps({"git_hash": _git_hash(), "gate": gated, "row_check": checked}, indent=1)
        )
        command = " ".join(sys.argv[1:] if argv is None else argv)
        (out / "gate0.md").write_text("\n".join(report(where, gated, checked, command)) + "\n")
        note(f"gate runs the same: {sum(g['difference'] is None for g in gated)}/{len(gated)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
