"""Figures B to I of Experiment 1 run on a small stored result (no stored rows needed)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

# The experiment scripts are not a package; they import each other by bare name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dynabs_plots as plots  # noqa: E402
import dynabs_plots_figs as figs_of  # noqa: E402
from dynabs_plots_style import CHECKPOINT  # noqa: E402

from reprel.data_driven.rows import GroundStep, LiftedRow  # noqa: E402
from reprel.domains.taxi import TaxiDomain  # noqa: E402
from reprel.dynabs.rows import LiftedActionRows, view_of  # noqa: E402

STORED = Path(__file__).resolve().parents[1] / "results" / "dynabs" / "exp1"
SEEDS = (3000, 3001)
# A restored edge and one that was never exposed (condition 1e).
DROPPED = ("drop|at(taxi,Location)|at(taxi,Location)", "drop|at(taxi,Location)|at(P,Location)")


def small_result(folder: Path) -> Path:
    """Copy two seeds of every setting, and two edges of 1e, out of the stored result."""
    runs = json.loads((STORED / "summary.json").read_text())
    kept = [
        r for r in runs["runs"]
        if r["seed"] in SEEDS and (r["condition"] == "1a" or r["dropped_edge"] in DROPPED)
    ]  # fmt: skip
    (folder / "runs").mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({**runs, "runs": kept}))
    for run in kept:
        shutil.copy(STORED / "runs" / f"{run['run']}.json", folder / "runs")
    shutil.copytree(STORED / "keys", folder / "keys")
    (folder / "reference").mkdir()
    for path in sorted((STORED / "reference").glob("*.json")):
        if int(path.stem.rsplit("_", 1)[1]) in SEEDS:
            shutil.copy(path, folder / "reference")
    # The long Grabber rounds are one small file; the two figures drawn from it need no rows.
    if (STORED / "grabber_long.json").exists():
        shutil.copy(STORED / "grabber_long.json", folder)
    return folder


@pytest.mark.skipif(not (STORED / "summary.json").exists(), reason="no stored result")
def test_every_figure_is_drawn_from_a_small_stored_result(tmp_path: Path) -> None:
    out = small_result(tmp_path / "exp1")
    assert plots.main(["--figure", "all", "--out", str(out)]) == 0
    made = {p.stem for p in (out / "figs").glob("*.png")}
    # A and D need the stored rows, which the small result does not have: both are skipped
    # (and with D its long-round figure). E's second figure comes from grabber_long.json.
    assert made == {
        "B_dbn_1e_never_exposed", "B_dbn_1e_restored", "B_dbn_grabber_get", "B_dbn_grabber_put",
        "B_dbn_switches_turn_on", "C_detected_visited", "E_detected_per_pair",
        "F_success_over_steps", "G_table_size_return", "H_edges_restored", "I_mismatch_kinds",
        "E_grabber_same_place",
    }  # fmt: skip
    for name in made:
        assert (out / "figs" / f"{name}.pdf").stat().st_size > 0
    captions = (out / "figs" / "captions.md").read_text()
    # One caption line per figure file, and the counts of 1e are those of the small result.
    assert sum(line.startswith("- Figure") for line in captions.splitlines()) == len(made)
    assert "restored in 2 runs, never exposed in 2, exposed but not restored in 0" in captions
    log = max((out / "logs").glob("dynabs_plots-*.log")).read_text()
    assert "figure A skipped" in log and "figure D skipped" in log


def test_detection_curve_counts_pairs_by_their_first_mismatch() -> None:
    state = TaxiDomain(num_passengers=2, layout="eight").reset(np.random.default_rng(0))
    columns = ("a", "b")
    table = LiftedActionRows(columns, columns, ("go",))
    # (value of a, reward, step): x gets a second result at step 1500, y at step 2500,
    # z has one result only.
    specs = [("x", -1.0, 100), ("x", -2.0, 1500), ("y", -1.0, 200), ("y", -2.0, 2500),
             ("z", -1.0, 300), ("z", -1.0, 2900)]  # fmt: skip
    for value, reward, step in specs:
        now = (((value,),), ())
        ground = GroundStep(0, step, state, "go", state, reward, False)
        row = LiftedRow(0, step, "op", ("p1",), now, "go", now, reward, "continues", ground)
        table.add(row, True)
    view = view_of(table, table.arrays(), np.ones(len(table), dtype=bool), columns)
    names = [repr(((((v,),), ()), "go")) for v in ("x", "y", "z")]
    curve = figs_of.detection_curve(view, list(columns), "op", names)
    assert curve["steps"] == [CHECKPOINT, 2 * CHECKPOINT, 3 * CHECKPOINT]
    assert curve["detected"] == [0, 1, 2] and curve["violating"] == 3


def test_pair_names_and_places() -> None:
    name = "(((('l_7_5',),), (('l_0_0',),)), 'pickup')"
    assert figs_of.parts_of(name) == ["l_7_5", "l_0_0"]
    assert figs_of.place("l_7_5", "taxi_p2") == "B (7,5)"
    assert figs_of.place("l_3_3", "taxi_p2") == "(3,3)"
    assert figs_of.place("x2", "grabber") == "x2"


def test_long_grabber_round_figures_from_a_hand_made_result(tmp_path: Path) -> None:
    import dynabs_plots_grabber as grabber

    pairs = ["(((('x1',),), (('x1',),), ()), 'grab')", "(((('x1',),), (('x2',),), ()), 'grab')"]
    state = ["at(hand,x1)", "at(i1,x1)", "at(i2,x1)", "at(m1,x4)"]
    run = {
        "steps": [1000, 2000, 3000], "detected": [0, 1, 1], "violating": 2,
        "rows_per_violating_pair": {pairs[0]: 40, pairs[1]: 7}, "success": [[2000, 1.0]],
        "detected_pairs": [pairs[1]],
    }  # fmt: skip
    data = {
        "steps": 3000, "violating_pairs": pairs, "runs": {"1": run, "2": run},
        "diagonal_pair": pairs[0],
        "diagonal_results_in_simulator_check": [
            {"reward": 9.0, "ending": "completes", "ground_states": 9, "subtask": "get(i1)",
             "ground_state": state},
            {"reward": -11.0, "ending": "fails", "ground_states": 1, "subtask": "get(i2)",
             "ground_state": state},
        ],
    }  # fmt: skip
    (tmp_path / "grabber_long.json").write_text(json.dumps(data))
    figs = tmp_path / "figs"
    ((name, caption),) = grabber.figure_d_long(tmp_path, figs)
    assert name == "D_grabber_long_round" and (figs / f"{name}.png").exists()
    # Both runs end at 1 of 2 pairs, reached at step 2000; the same-place pair has 40 rows.
    assert "ends at 1 of 2 violating pairs and finds no new pair after step 2,000" in caption
    assert "each visited 40 to 40 times" in caption
    ((name, caption),) = grabber.figure_e_diagonal(tmp_path, figs)
    assert (figs / f"{name}.pdf").exists() and "get(i2)" in caption and "-11" in caption
    # Without the file both figures are left out.
    assert grabber.figure_d_long(tmp_path / "none", figs) == []


@pytest.mark.skipif(not (STORED / "summary.json").exists(), reason="no stored result")
def test_long_grabber_round_script_on_a_short_round(tmp_path: Path) -> None:
    import dynabs_grabber_long as long_script

    out = tmp_path / "exp1"
    (out / "runs").mkdir(parents=True)
    shutil.copy(STORED / "runs" / "1a_grabber_3000.json", out / "runs")
    shutil.copytree(STORED / "keys", out / "keys")
    assert long_script.main(["--seeds", "3000", "--steps", "3000", "--out", str(out)]) == 0
    result = json.loads((out / "grabber_long.json").read_text())
    run = result["runs"]["3000"]
    # The curve ends at the number of pairs stored by name, all of them violating pairs.
    assert run["detected"][-1] == len(run["detected_pairs"]) <= run["violating"] == 16
    assert set(run["detected_pairs"]) <= set(result["violating_pairs"])
    # The simulator check has two results for the same-place pair: one completes, one fails.
    endings = {r["ending"] for r in result["diagonal_results_in_simulator_check"]}
    assert endings == {"completes", "fails"}
