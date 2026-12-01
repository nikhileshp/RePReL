import json
from pathlib import Path

import pytest

import tests.synthetic_domains  # noqa: F401  (registers the toy domains, planners, adapters)
from reprel.planning.registry import make_planner
from reprel.scripts import verify as verify_script
from tests.synthetic_domains import SWITCHES_DBN, SwitchesPlanner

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
    folder = tmp_path / "dbn"
    folder.mkdir(exist_ok=True)
    (folder / "turn_on.json").write_text(json.dumps({"operator": "turn_on(S)", "parents": parents}))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CFG.format(path=folder, extra=extra))
    return cfg


def test_planner_registry_builds_a_registered_planner() -> None:
    assert isinstance(make_planner("switches", terminal_reward=3.0), SwitchesPlanner)
    with pytest.raises(KeyError, match=r"nowhere.*switches"):
        make_planner("nowhere", terminal_reward=1.0)


def test_passing_abstraction_exits_zero_and_writes_a_report(tmp_path: Path) -> None:
    out = tmp_path / "out"
    code = verify_script.main(["--config", str(setup(tmp_path, SWITCHES_DBN)), "--out", str(out)])
    assert code == 0
    data = json.loads((out / "report.json").read_text())
    report = data["reports"]["turn_on"]
    assert report["passed"] and report["violations"] == 0
    assert report["kept"] == ["locked(S)", "on(S)"]
    assert data["held_out"]["turn_on"]["passed"] and data["seed"] == 0
    assert data["held_out_seed"] == 10_007
    assert report["counters"]["verifier_calls"] == 1


def test_failing_abstraction_exits_one(tmp_path: Path) -> None:
    broken = {**SWITCHES_DBN, "reward": ["on(S)", "action"], "terminated": ["on(S)", "action"],
              "on(S)": ["on(S)", "action"]}  # fmt: skip
    out = tmp_path / "out"
    code = verify_script.main(["--config", str(setup(tmp_path, broken)), "--out", str(out)])
    assert code == 1
    report = json.loads((out / "report.json").read_text())["reports"]["turn_on"]
    assert not report["passed"] and report["blame"] == {"locked(S)": report["violations"]}


def test_invalid_config_or_dbn_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_key = setup(tmp_path, SWITCHES_DBN, extra="verificatoin: {pairs: 10}")
    assert verify_script.main(["--config", str(bad_key), "--out", str(tmp_path / "o1")]) == 2
    bad_dbn = setup(tmp_path, {"reward": ["fuel(S)"]})
    assert verify_script.main(["--config", str(bad_dbn), "--out", str(tmp_path / "o2")]) == 2
    assert "fuel(S)" in capsys.readouterr().err
