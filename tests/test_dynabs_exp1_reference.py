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
