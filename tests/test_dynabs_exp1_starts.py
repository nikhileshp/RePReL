"""The starting DBNs against the simulator check (``scripts/dynabs_exp1_starts.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dynabs_exp1_starts as starts  # noqa: E402

# A small key: x and y matter for the reward; z never changes and is not needed by anything.
KEY = {
    "variables": ["x", "y", "z"],
    "true_parents": {"reward": ["x"], "done": [], "next:x": ["x", "y"], "next:y": ["y"],
                     "next:z": ["z"]},
}  # fmt: skip


def test_the_kept_variables_are_the_unroll_closure() -> None:
    edges = {("x", "reward"), ("y", "x"), ("z", "z")}
    assert starts.kept_of(edges, {"x", "y", "z"}) == {"x", "y"}


def test_missing_and_spurious_edges() -> None:
    # Keeps x (reward's parent); misses x -> x; has a spurious z -> reward and action -> x.
    parents = {"reward": ["x", "z", "action"], "x": ["y", "action"]}
    found = starts.compare(parents, KEY)
    assert found["kept"] == ["x", "y", "z"]
    # Compared targets: reward, and the next value of kept x, y, z.
    assert found["missing_compared"] == [("x", "x"), ("y", "y"), ("z", "z")]
    assert found["missing_all"] == [("x", "x"), ("y", "y"), ("z", "z")]
    assert found["spurious"] == [("z", "reward")] and found["edges"] == 3


def test_identity_edges_of_unkept_variables_are_missing_only_in_all() -> None:
    parents = {"reward": ["x"], "x": ["x", "y"], "y": ["y"]}
    found = starts.compare(parents, KEY)
    assert found["missing_compared"] == [] and found["missing_all"] == [("z", "z")]
    assert found["spurious"] == []


def test_main_reports_a_stored_generation(tmp_path: Path) -> None:
    import dynabs_exp1_generate as gen

    from reprel.verification.reviser import EndpointConfig, RecordedReviser

    answer = "EDGES\nNow on(S) -> Next on(S)\nNow action -> Next on(S)\n\nRATIONALES\nnone\n"
    endpoint = EndpointConfig(base_url="http://none", model="scripted", temperature=0.7)
    gen.generate("switches", tmp_path, endpoint, 1, 0, inner=RecordedReviser([answer]))
    assert starts.main(["--out", str(tmp_path)]) == 0
    report = (tmp_path / "starts.md").read_text()
    assert "| switches | 0 | turn_on | candidate_0 |" in report
    assert "| switches g0 | turn_on | 0 | 0 |" in report
    # Nothing was written outside the given folder.
    assert (tmp_path / "starts.json").exists()
