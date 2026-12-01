"""Tests of the ``verify`` command and of the planner registry it relies on.

The command reads a config, builds the abstraction it describes (here from a DBN file for
the made-up Switches domain) and verifies it. Its exit code is the verdict: 0 pass, 1 fail,
2 invalid input.
"""

import json
from pathlib import Path

import pytest

import tests.synthetic_domains  # noqa: F401  (registers the toy domains, planners, adapters)
from reprel.planning.registry import make_planner
from reprel.scripts import verify as verify_script
from tests.synthetic_domains import SWITCHES_DBN, SwitchesPlanner

# Config for Switches. {path} is the DBN folder and {extra} an optional extra line; the
# doubled braces are literal braces for str.format.
CFG = """
name: v
condition: reprel_dbn
domain: {{name: switches}}
abstraction: {{name: nodes, path: {path}}}
agent: {{terminal_reward: 10.0}}
verification: {{pairs: 1200, explore_episodes: 80}}
{extra}
"""


def setup(tmp_path: Path, parents: dict[str, list[str]], extra: str = "") -> Path:
    """Write a DBN for ``turn_on`` with the given ``parents`` and a config pointing at it."""
    folder = tmp_path / "dbn"
    # exist_ok because one test calls setup twice with the same folder
    folder.mkdir(exist_ok=True)
    (folder / "turn_on.json").write_text(json.dumps({"operator": "turn_on(S)", "parents": parents}))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CFG.format(path=folder, extra=extra))
    return cfg


def test_planner_registry_builds_a_registered_planner() -> None:
    """Planners of domains other than Taxi are looked up by the domain's name."""
    assert isinstance(make_planner("switches", terminal_reward=3.0), SwitchesPlanner)
    # an unknown name is an error that lists the registered ones
    with pytest.raises(KeyError, match=r"nowhere.*switches"):
        make_planner("nowhere", terminal_reward=1.0)


def test_passing_abstraction_exits_zero_and_writes_a_report(tmp_path: Path) -> None:
    """A correct DBN passes, and the report file documents the run."""
    out = tmp_path / "out"
    code = verify_script.main(["--config", str(setup(tmp_path, SWITCHES_DBN)), "--out", str(out)])
    assert code == 0
    data = json.loads((out / "report.json").read_text())
    # one report per operator
    report = data["reports"]["turn_on"]
    assert report["passed"] and report["violations"] == 0
    # the kept set was derived from the DBN
    assert report["kept"] == ["locked(S)", "on(S)"]
    # a second, held-out pass with another seed (seed + 10007) guards against a lucky
    # sample; it has to pass too
    assert data["held_out"]["turn_on"]["passed"] and data["seed"] == 0
    assert data["held_out_seed"] == 10_007
    # each pass uses its own verifier, so the first report shows a single call
    assert report["counters"]["verifier_calls"] == 1


def test_failing_abstraction_exits_one(tmp_path: Path) -> None:
    """A DBN without the edges from ``locked(S)`` fails, and the report names the cause."""
    # the correct DBN with locked(S) removed from the parents of reward, terminated and
    # on(S): its kept set is {on(S)}
    broken = {**SWITCHES_DBN, "reward": ["on(S)", "action"], "terminated": ["on(S)", "action"],
              "on(S)": ["on(S)", "action"]}  # fmt: skip
    out = tmp_path / "out"
    code = verify_script.main(["--config", str(setup(tmp_path, broken)), "--out", str(out)])
    assert code == 1
    report = json.loads((out / "report.json").read_text())["reports"]["turn_on"]
    # every violation is blamed on locked(S)
    assert not report["passed"] and report["blame"] == {"locked(S)": report["violations"]}


def test_invalid_config_or_dbn_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bad input gives exit code 2 and a message, not a traceback and not a "fail"."""
    # a misspelt top-level key in the config ("verificatoin")
    bad_key = setup(tmp_path, SWITCHES_DBN, extra="verificatoin: {pairs: 10}")
    assert verify_script.main(["--config", str(bad_key), "--out", str(tmp_path / "o1")]) == 2
    # a DBN that names a node that does not exist
    bad_dbn = setup(tmp_path, {"reward": ["fuel(S)"]})
    assert verify_script.main(["--config", str(bad_dbn), "--out", str(tmp_path / "o2")]) == 2
    # the message on stderr names the unknown node
    assert "fuel(S)" in capsys.readouterr().err
