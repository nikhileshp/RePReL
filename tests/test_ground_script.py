"""Tests of the ``ground_check`` command and of ``refine --policy dominated``.

Both need a domain small enough for the exact solver, so they run on the made-up Grabber
domain, selected through an ordinary config file like any real domain.
"""

import json
from pathlib import Path

import tests.synthetic_domains  # noqa: F401  (registers the toy domains, planners, adapters)
from reprel.scripts import ground_check
from reprel.scripts import refine as refine_script
from tests.synthetic_domains import GRABBER_DBN

# Config for Grabber with two items on distinct positions. {path} is filled with the DBN
# folder; the doubled braces are literal braces for str.format. Failure on a broken
# precondition is on, as agreed for the experiments.
CFG = """
name: g
condition: reprel_dbn
domain: {{name: grabber, n_items: 2, distinct: true}}
abstraction: {{name: nodes, path: {path}}}
agent: {{gamma: 0.9, terminal_reward: 10.0}}
executor: {{fail_on_precondition_break: true}}
verification: {{pairs: 320, explore_episodes: 60}}
"""


def config(tmp_path: Path) -> Path:
    """Write the hand-written Grabber DBNs and a config pointing at them; return the config."""
    folder = tmp_path / "dbn"
    folder.mkdir()
    # one <operator>.json per operator (get and put); these DBNs keep facts about the hand
    # and the operator's own item only
    for operator, parents in GRABBER_DBN.items():
        (folder / f"{operator}.json").write_text(
            json.dumps({"operator": f"{operator}(X)", "parents": parents})
        )
    path = tmp_path / "cfg.yaml"
    path.write_text(CFG.format(path=folder))
    return path


def test_ground_check_writes_one_row_per_instance_and_setting(tmp_path: Path) -> None:
    """The command solves every operator instance under every subtask setting and saves it."""
    out = tmp_path / "out"
    # exit code 0: the run completed
    assert ground_check.main(["--config", str(config(tmp_path)), "--out", str(out)]) == 0
    rows = json.loads((out / "ground.json").read_text())["rows"]
    assert len(rows) == 2 * 2 * 4  # operators x instances x (reward mode x failure switch)
    # pick the row for get(i2) under the settings used in the experiments
    row = next(
        r for r in rows
        if r["instance"] == "get(i2)" and r["subtask_reward"] == "env"
        and r["fail_on_precondition_break"]
    )  # fmt: skip
    # get(i2) has unpredictable cells (a grab may take i1 instead), but no wrong-item grab
    # is ever a best action
    assert row["violating_cells"] > 0 and row["exception_pairs_optimal"] == 0
    # is True, not just truthy: the value must have been written as a JSON boolean
    assert row["policy_optimal_on_achievable"] is True
    # put stores whatever is held, so its outcome never depends on another item
    put = [r for r in rows if r["instance"].startswith("put")]
    assert all(r["violating_cells"] == 0 for r in put)


def test_refine_command_accepts_the_dominated_policy_on_an_enumerable_domain(
    tmp_path: Path,
) -> None:
    """``refine --policy dominated`` works end to end when the domain can list its states."""
    out = tmp_path / "out"
    # automatic refinement of get, starting from an empty kept set
    code = refine_script.main(
        ["--config", str(config(tmp_path)), "--operator", "get", "--start", "empty",
         "--policy", "dominated", "--out", str(out)]
    )  # fmt: skip
    # The run completes. Exit code 1 is allowed: this problem is so small that fewer distinct
    # pairs exist than the pass rule asks for, so some nodes stay "under_sampled".
    assert code in (0, 1)
    result = json.loads((out / "refine.json").read_text())["result"]
    # the loop ends at the two role nodes; the wrong-item exceptions were judged harmless
    # and are listed as residual instead of being fixed
    assert result["final"] == ["at(X,Pos)", "at(hand,Pos)"] and result["residual"]
    # the exact solver really ran: its simulator steps are in the cost counters
    assert result["counters"]["solve_steps"] > 0
