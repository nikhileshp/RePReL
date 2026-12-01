import json
from pathlib import Path

import pytest
import yaml

import tests.synthetic_domains  # noqa: F401  (registers the toy domains, planners, adapters)
from reprel.scripts import refine as refine_script
from tests.synthetic_domains import SWITCHES_DBN

CFG = """
name: r
condition: reprel_dbn
domain: {name: switches}
agent: {terminal_reward: 10.0}
verification: {pairs: 320, explore_episodes: 60}
"""


def config(tmp_path: Path) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(CFG)
    return path


@pytest.mark.parametrize("start", ["empty", "all", "dbn"])
def test_each_start_ends_at_the_planted_minimal_set(tmp_path: Path, start: str) -> None:
    if start == "dbn":
        dbn = tmp_path / "turn_on.json"
        dbn.write_text(json.dumps({"operator": "turn_on(S)", "parents": SWITCHES_DBN}))
        start = str(dbn)
    out = tmp_path / "out"
    code = refine_script.main(
        ["--config", str(config(tmp_path)), "--operator", "turn_on", "--start", start,
         "--out", str(out)]
    )  # fmt: skip
    assert code == 0
    kept = yaml.safe_load((out / "turn_on.kept.yaml").read_text())
    assert kept == {"operator": "turn_on", "kept": ["locked(S)"]}
    data = json.loads((out / "refine.json").read_text())
    assert data["result"]["final"] == ["locked(S)"] and data["start"] == start
    assert data["policy"] == "never" and data["result"]["counters"]["verifier_calls"] > 0


def test_unknown_operator_is_an_error_naming_the_valid_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = refine_script.main(
        ["--config", str(config(tmp_path)), "--operator", "turn_off", "--start", "empty",
         "--out", str(tmp_path / "out")]
    )  # fmt: skip
    assert code == 2 and "turn_on" in capsys.readouterr().err
