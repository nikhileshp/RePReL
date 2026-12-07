"""The reference rows also run on the toy domains (full ground state only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dynabs_exp1_reference as ref  # noqa: E402


def test_the_full_state_reference_on_switches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(ref.STEPS, "switches", 400)
    path = ref.reference(1, 3000, "none", tmp_path, domain="switches")
    assert path == tmp_path / "reference" / "none_switches_3000.json"
    record = json.loads(path.read_text())
    assert (record["domain"], record["steps"], record["abstraction"]) == ("switches", 400, "none")
    assert record["evaluations"]


def test_taxi_keeps_its_file_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ref.STEPS, "taxi", 200)
    assert ref.reference(2, 3000, "none", tmp_path).name == "none_taxi_p2_3000.json"


def test_the_dfoci_statements_exist_for_taxi_only() -> None:
    with pytest.raises(SystemExit):
        ref.main(["--domain", "switches", "--seed", "3000", "--abstraction", "dfoci"])


def test_the_tables_hold_reference_rows_of_several_domains(tmp_path: Path) -> None:
    import dynabs_exp1_analyse as analyse

    folder = tmp_path / "reference"
    folder.mkdir()
    for name, domain, passengers, op in (("none_switches_3000", "switches", 1, "turn_on"),
                                         ("none_taxi_p1_3000", "taxi", 1, "pickup")):  # fmt: skip
        record = {"abstraction": "none", "domain": domain, "passengers": passengers,
                  "steps_to_success_0.9": None, "final_success": 0.3, "final_return": -30.0,
                  "table_sizes": {op: 200}}  # fmt: skip
        (folder / f"{name}.json").write_text(json.dumps(record))
    # A record written before the domain was stored is Taxi.
    old = {"abstraction": "dfoci", "passengers": 2, "steps_to_success_0.9": 5000,
           "final_success": 0.9, "final_return": 10.0, "table_sizes": {"drop": 9}}  # fmt: skip
    (folder / "dfoci_taxi_p2_3000.json").write_text(json.dumps(old))
    rows = [line for line in analyse.tables([], tmp_path) if line.startswith("| none |")
            or line.startswith("| dfoci |")]  # fmt: skip
    assert [r.split(" | ")[1] for r in rows] == ["taxi_p2", "switches", "taxi_p1"]
