import json
from pathlib import Path

import numpy as np
import pytest

from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.config import load_config
from reprel.execution import RePReLExecutor
from reprel.scripts.common import build_domain, build_runner

CFG = """
name: t
condition: reprel_dbn
domain: {{name: taxi, num_passengers: 2, layout: five, max_steps: 50}}
abstraction: {{name: nodes, path: {path}}}
agent: {{alpha: 0.1, gamma: 0.95, terminal_reward: 10.0}}
"""

PICKUP = {
    "reward": ["at(taxi,Location)", "at(P,Location)", "action"],
    "terminated": ["at(taxi,Location)", "at(P,Location)", "action"],
    "at(taxi,Location)": ["at(taxi,Location)", "wall(Location,Dir)", "action"],
}
DROP = {
    "reward": ["at(taxi,Location)", "in(P,taxi)", "dest(P,Location)", "action"],
    "terminated": ["at(taxi,Location)", "in(P,taxi)", "dest(P,Location)", "action"],
}


def write_dbns(tmp_path: Path, **parents: dict[str, list[str]]) -> Path:
    folder = tmp_path / "dbn"
    folder.mkdir()
    for operator, table in parents.items():
        (folder / f"{operator}.json").write_text(
            json.dumps({"operator": f"{operator}(P)", "parents": table})
        )
    return folder


def config_file(tmp_path: Path, folder: Path) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(CFG.format(path=folder))
    return path


def test_reprel_dbn_builds_a_node_abstraction_from_one_file_per_operator(tmp_path: Path) -> None:
    cfg = load_config(config_file(tmp_path, write_dbns(tmp_path, pickup=PICKUP, drop=DROP)))
    assert cfg.condition == "reprel_dbn"
    domain = build_domain(cfg)
    runner, _ = build_runner(cfg, domain)
    assert isinstance(runner, RePReLExecutor)
    assert isinstance(runner.abstraction, NodeAbstraction)
    assert runner.abstraction.kept == {
        "pickup": frozenset({"at(taxi,Location)", "at(P,Location)"}),
        "drop": frozenset({"at(taxi,Location)", "in(P,taxi)", "dest(P,Location)"}),
    }
    result = runner.run_episode(np.random.default_rng(0), epsilon=1.0, learn=True)
    assert result.env_steps == 50 or result.success


def test_missing_dbn_file_is_an_error_naming_the_operator(tmp_path: Path) -> None:
    cfg = load_config(config_file(tmp_path, write_dbns(tmp_path, pickup=PICKUP)))
    with pytest.raises(FileNotFoundError, match="drop"):
        build_runner(cfg, build_domain(cfg))


def test_nodes_abstraction_without_a_path_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text(CFG.format(path="x").replace(", path: x", ""))
    cfg = load_config(path)
    with pytest.raises(ValueError, match="path"):
        build_runner(cfg, build_domain(cfg))
