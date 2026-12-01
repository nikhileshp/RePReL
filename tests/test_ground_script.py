import json
from pathlib import Path

import tests.synthetic_domains  # noqa: F401  (registers the toy domains, planners, adapters)
from reprel.scripts import ground_check
from reprel.scripts import refine as refine_script
from tests.synthetic_domains import GRABBER_DBN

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
    folder = tmp_path / "dbn"
    folder.mkdir()
    for operator, parents in GRABBER_DBN.items():
        (folder / f"{operator}.json").write_text(
            json.dumps({"operator": f"{operator}(X)", "parents": parents})
        )
    path = tmp_path / "cfg.yaml"
    path.write_text(CFG.format(path=folder))
    return path


def test_ground_check_writes_one_row_per_instance_and_setting(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert ground_check.main(["--config", str(config(tmp_path)), "--out", str(out)]) == 0
    rows = json.loads((out / "ground.json").read_text())["rows"]
    assert len(rows) == 2 * 2 * 4  # operators x instances x (reward mode x failure switch)
    row = next(
        r for r in rows
        if r["instance"] == "get(i2)" and r["subtask_reward"] == "env"
        and r["fail_on_precondition_break"]
    )  # fmt: skip
    assert row["violating_cells"] > 0 and row["exception_pairs_optimal"] == 0
    assert row["policy_optimal_on_achievable"] is True
    put = [r for r in rows if r["instance"].startswith("put")]
    assert all(r["violating_cells"] == 0 for r in put)


def test_refine_command_accepts_the_dominated_policy_on_an_enumerable_domain(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    code = refine_script.main(
        ["--config", str(config(tmp_path)), "--operator", "get", "--start", "empty",
         "--policy", "dominated", "--out", str(out)]
    )  # fmt: skip
    assert code == 0
    result = json.loads((out / "refine.json").read_text())["result"]
    assert result["final"] == ["at(X,Pos)", "at(hand,Pos)"] and result["residual"]
    assert result["counters"]["solve_steps"] > 0
