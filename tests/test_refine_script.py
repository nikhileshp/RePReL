"""Tests of the ``refine`` command: the automatic add-and-prune loop run from a config file.

The command is run on the made-up Switches domain, where the right kept set for
``turn_on(S)`` is known to be ``{locked(S)}``.
"""

import json
from pathlib import Path

import pytest
import yaml

import tests.synthetic_domains  # noqa: F401  (registers the toy domains, planners, adapters)
from reprel.scripts import refine as refine_script
from tests.synthetic_domains import SWITCHES_DBN

# Minimal config: the Switches domain and a small verifier budget to keep the test fast.
CFG = """
name: r
condition: reprel_dbn
domain: {name: switches}
agent: {terminal_reward: 10.0}
verification: {pairs: 320, explore_episodes: 60}
"""


def config(tmp_path: Path) -> Path:
    """Write the config file and return its path."""
    path = tmp_path / "cfg.yaml"
    path.write_text(CFG)
    return path


# The three possible starting points: nothing kept, everything kept, or a DBN's kept set.
@pytest.mark.parametrize("start", ["empty", "all", "dbn"])
def test_each_start_ends_at_the_planted_minimal_set(tmp_path: Path, start: str) -> None:
    """Whatever the starting kept set, the command ends at the known answer and records it."""
    if start == "dbn":
        # for this case --start is the path of a DBN file; the hand-written Switches DBN
        # keeps on(S) and locked(S)
        dbn = tmp_path / "turn_on.json"
        dbn.write_text(json.dumps({"operator": "turn_on(S)", "parents": SWITCHES_DBN}))
        start = str(dbn)
    out = tmp_path / "out"
    code = refine_script.main(
        ["--config", str(config(tmp_path)), "--operator", "turn_on", "--start", start,
         "--out", str(out)]
    )  # fmt: skip
    assert code == 0
    # the kept set is written as a small YAML file that other tools can read
    kept = yaml.safe_load((out / "turn_on.kept.yaml").read_text())
    assert kept == {"operator": "turn_on", "kept": ["locked(S)"]}
    # refine.json holds the full record: the result, and how the run was started
    data = json.loads((out / "refine.json").read_text())
    assert data["result"]["final"] == ["locked(S)"] and data["start"] == start
    # the default exception policy was used, and the cost counters were filled
    assert data["policy"] == "never" and data["result"]["counters"]["verifier_calls"] > 0


def test_unknown_operator_is_an_error_naming_the_valid_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A wrong operator name gives exit code 2 and a message listing the real operators."""
    code = refine_script.main(
        ["--config", str(config(tmp_path)), "--operator", "turn_off", "--start", "empty",
         "--out", str(tmp_path / "out")]
    )  # fmt: skip
    # the planner of Switches has one operator, turn_on, which the message must offer
    assert code == 2 and "turn_on" in capsys.readouterr().err
