"""Gate 0: the new evaluate and update reproduce the earlier loop.

With support two, waiting on ties, no removal, no edge check and a check every 1,000 steps,
feeding the stored rows of a learner run to the new code must give the same additions, in
the same order and at the same steps, as the earlier loop. The 20 runs are the learner logs
with the failure rule (2 and 3 passengers, seeds 1000 to 1009), from the hand-written start.

The reference is ``results/dynabs/stage0/reference_nodes.json``: the earlier loop
(``run_waiting_loop``, unchanged) run again on those logs with the addable variables
restricted to the node variables of the stored table. ``scripts/dynabs_gate0.py`` writes it.
A second test replays the stored records of the earlier experiment, whose loop could also
add the summary variables; it checks the re-collected rows.

The stored rows are not in git (``scripts/data_driven_e1b_rows.py`` regenerates them); a
run whose rows are absent is skipped, and the gate counts only when none is. The 20 runs
take a few minutes, so they carry the ``acceptance`` mark:

    uv run pytest -m acceptance tests/test_dynabs_gate0.py -rs
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from reprel.data_driven.stored import load_rows
from reprel.dynabs.replay import additions, first_difference, replay
from reprel.dynabs.settings import FROZEN

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "results/data_driven/e1d/loop.json"
REFERENCE = ROOT / "results/dynabs/stage0/reference_nodes.json"
# Folders the rows may have been regenerated into.
ROW_DIRS = tuple(
    ROOT / "results/dynabs" / folder / "raw" for folder in ("stage0", "stage0_p2", "stage0_p3_1009")
)
START = "H"
# The stored table's control variable, which the earlier loop could not add.
NOT_ADDABLE = "others:in_taxi"
# How the earlier loop chose: by a single difference, or by a statistical test.
DIRECT = "direct"


def gate_records() -> list[dict[str, Any]]:
    """The 20 stored records of the gate (none when the record file is absent)."""
    if not RECORDS.exists():
        return []
    records = json.loads(RECORDS.read_text())["records"]
    return [r for r in records if r["source"] == "b" and r["failure"]]


def rows_of(record: dict[str, Any]) -> Path | None:
    """Path of the record's stored rows, without suffix, if they are on this machine."""
    name = f"b_{record['passengers']}_true_{record['seed']}"
    for folder in ROW_DIRS:
        if (folder / f"{name}.npz").exists() and (folder / f"{name}.pkl").exists():
            return folder / name
    return None


def test_the_gate_has_twenty_runs() -> None:
    records = gate_records()
    if not records:
        pytest.skip("the stored loop records are absent")
    assert len(records) == 20
    assert {r["passengers"] for r in records} == {2, 3}
    assert {r["seed"] for r in records} == set(range(1000, 1010))


def references() -> list[dict[str, Any]]:
    """The reference loops on node variables (none when the file is absent)."""
    if not REFERENCE.exists():
        return []
    found: list[dict[str, Any]] = json.loads(REFERENCE.read_text())["records"]
    return found


def rows_named(name: str) -> Path | None:
    """Path of a stored log, without suffix, if it is on this machine."""
    for folder in ROW_DIRS:
        if (folder / f"{name}.npz").exists() and (folder / f"{name}.pkl").exists():
            return folder / name
    return None


def test_the_reference_has_twenty_runs() -> None:
    found = references()
    if not found:
        pytest.skip("the reference file is absent")
    assert len(found) == 20
    # Only node variables were addable: no summary variable.
    assert all(":" not in name for ref in found for name in ref["addable"])


@pytest.mark.acceptance
@pytest.mark.parametrize("ref", references(), ids=lambda r: str(r["log"]))
def test_gate_same_additions_as_the_reference(ref: dict[str, Any]) -> None:
    path = rows_named(ref["log"])
    if path is None:
        pytest.skip("the stored rows of this run are not on this machine")
    old = ref["loop"]
    stored = [(a["variable"], a["step"]) for a in old["additions"]]
    table, arrays, _ = load_rows(path)
    result = replay(table, arrays, old["start"], ref["addable"], FROZEN, "pickup")
    assert first_difference(stored, additions(result.state)) is None


@pytest.mark.acceptance
@pytest.mark.parametrize(
    "record", gate_records(), ids=lambda r: f"{r['passengers']}_passengers_seed_{r['seed']}"
)
def test_stored_records_replay_on_the_recollected_rows(record: dict[str, Any]) -> None:
    path = rows_of(record)
    if path is None:
        pytest.skip("the stored rows of this run are not on this machine")
    old = record["loops"][START]
    stored = [(a["variable"], a["step"]) for a in old["additions"]]
    if any(a["how"] != DIRECT for a in old["additions"]):
        # The earlier loop let a statistical test choose among tied variables here. The
        # new code takes no decision from a test, so it cannot give this addition.
        pytest.xfail("the stored addition was chosen by a statistical test")
    table, arrays, _ = load_rows(path)
    variables = [c for c in table.columns if c != NOT_ADDABLE]
    result = replay(table, arrays, old["start"], variables, FROZEN, "pickup")
    assert first_difference(stored, additions(result.state)) is None
    # Nothing is left to explain once the additions are made.
    assert result.ledger.unresolved(FROZEN.min_support) == old["conflicts_left_support_two"]
