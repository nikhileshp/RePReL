"""Tests of the ``reprel_dbn`` condition in ``reprel/scripts/common.py``.

Under this condition the state key of each operator is the kept set derived from a DBN file,
one JSON file per operator in a folder named by the config.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.config import load_config
from reprel.execution import RePReLExecutor
from reprel.scripts.common import build_domain, build_runner

# Minimal run config for a small Taxi; {path} is filled with the DBN folder. The doubled
# braces are literal braces for str.format.
CFG = """
name: t
condition: reprel_dbn
domain: {{name: taxi, num_passengers: 2, layout: five, max_steps: 50}}
abstraction: {{name: nodes, path: {path}}}
agent: {{alpha: 0.1, gamma: 0.95, terminal_reward: 10.0}}
"""

# DBN of pickup(P) as Next node -> Now parents. Following the edges back from reward and
# terminated reaches the taxi's and the passenger's position; wall is static, so it is
# followed but is not part of the key.
PICKUP = {
    "reward": ["at(taxi,Location)", "at(P,Location)", "action"],
    "terminated": ["at(taxi,Location)", "at(P,Location)", "action"],
    "at(taxi,Location)": ["at(taxi,Location)", "wall(Location,Dir)", "action"],
}
# DBN of drop(P): position of the taxi, whether P is aboard, and P's destination.
DROP = {
    "reward": ["at(taxi,Location)", "in(P,taxi)", "dest(P,Location)", "action"],
    "terminated": ["at(taxi,Location)", "in(P,taxi)", "dest(P,Location)", "action"],
}


def write_dbns(tmp_path: Path, **parents: dict[str, list[str]]) -> Path:
    """Write one ``<operator>.json`` DBN file per keyword argument; return the folder."""
    folder = tmp_path / "dbn"
    folder.mkdir()
    for operator, table in parents.items():
        # the file format read by load_dbn: the operator with its role, and the parents table
        (folder / f"{operator}.json").write_text(
            json.dumps({"operator": f"{operator}(P)", "parents": table})
        )
    return folder


def config_file(tmp_path: Path, folder: Path) -> Path:
    """Write the run config pointing at the DBN ``folder``; return its path."""
    path = tmp_path / "cfg.yaml"
    path.write_text(CFG.format(path=folder))
    return path


def test_reprel_dbn_builds_a_node_abstraction_from_one_file_per_operator(tmp_path: Path) -> None:
    """The condition loads every operator's DBN and the resulting runner can play."""
    # a DBN file for each of Taxi's two operators
    cfg = load_config(config_file(tmp_path, write_dbns(tmp_path, pickup=PICKUP, drop=DROP)))
    assert cfg.condition == "reprel_dbn"
    domain = build_domain(cfg)
    runner, _ = build_runner(cfg, domain)
    # the planner-driven executor is used, with the kept-node abstraction as its key
    assert isinstance(runner, RePReLExecutor)
    assert isinstance(runner.abstraction, NodeAbstraction)
    # the kept set of each operator is the closure of its DBN: the action node and the
    # static wall node are followed but do not appear
    assert runner.abstraction.kept == {
        "pickup": frozenset({"at(taxi,Location)", "at(P,Location)"}),
        "drop": frozenset({"at(taxi,Location)", "in(P,taxi)", "dest(P,Location)"}),
    }
    # smoke run: one fully random learning episode goes through without an error and ends
    # either at the 50-step limit or in success
    result = runner.run_episode(np.random.default_rng(0), epsilon=1.0, learn=True)
    assert result.env_steps == 50 or result.success


def test_missing_dbn_file_is_an_error_naming_the_operator(tmp_path: Path) -> None:
    """An operator without a DBN file is reported by name instead of getting a default key."""
    # only pickup.json is written; drop.json is missing
    cfg = load_config(config_file(tmp_path, write_dbns(tmp_path, pickup=PICKUP)))
    with pytest.raises(FileNotFoundError, match="drop"):
        build_runner(cfg, build_domain(cfg))


def test_nodes_abstraction_without_a_path_is_an_error(tmp_path: Path) -> None:
    """``reprel_dbn`` without ``abstraction.path`` fails with a message naming the key."""
    path = tmp_path / "cfg.yaml"
    # the same config with the path entry cut out of the abstraction block
    path.write_text(CFG.format(path="x").replace(", path: x", ""))
    cfg = load_config(path)
    with pytest.raises(ValueError, match="path"):
        build_runner(cfg, build_domain(cfg))
