import json
from pathlib import Path

import pytest

import tests.synthetic_domains  # noqa: F401  (registers the toy domains, planners, adapters)
from reprel.abstraction.dbn import load_dbn
from reprel.abstraction.nodes import build_node_sets
from reprel.config import load_config
from reprel.scripts import llm_refine as script
from reprel.scripts.common import build_reviser
from reprel.verification.reviser import EndpointReviser, TranscriptReviser
from tests.synthetic_domains import Switches, SwitchesPlanner

CFG = """
name: l
condition: reprel_dbn
domain: {{name: switches}}
agent: {{terminal_reward: 10.0}}
verification: {{pairs: 320, explore_episodes: 60}}
llm: {{base_url: "http://localhost:9/v1", model: toy, prompt_dir: {prompts}, max_rounds: 3}}
"""
MISSING = {"reward": ["on(S)", "action"], "terminated": ["on(S)", "action"]}
GOOD = (
    "EDGES\nNow on(S) -> Next reward\nNow action -> Next reward\nNow on(S) -> Next terminated\n"
    "Now action -> Next terminated\nNow locked(S) -> Next terminated\nRATIONALES\n"
)


def setup(tmp_path: Path, operator_file: bool = True) -> Path:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "switches_rules.txt").write_text("A flip toggles a switch unless it is blocked.\n")
    if operator_file:
        (prompts / "switches_turn_on.txt").write_text("Ends when switch S is on.\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CFG.format(prompts=prompts))
    return cfg


def args(cfg: Path, rounds: Path, *extra: str) -> list[str]:
    return ["--config", str(cfg), "--operator", "turn_on", "--rounds", str(rounds),
            "--reviser", "file", *extra]  # fmt: skip


def test_manual_run_waits_for_the_response_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, rounds = setup(tmp_path), tmp_path / "rounds"
    assert script.main(args(cfg, rounds)) == 3
    call = rounds / "transcript" / "call_000"
    first_prompt = (call / "prompt.txt").read_text()
    assert "## Nodes" in first_prompt and "  locked(S)\n" in first_prompt
    assert str(call / "response.txt") in capsys.readouterr().err
    (call / "response.txt").write_text(GOOD)
    assert script.main(args(cfg, rounds)) == 0
    data = json.loads((rounds / "llm_refine.json").read_text())
    assert data["result"]["status"] == "passed" and data["result"]["llm_calls"] == 1
    assert data["hint"] == "diff" and data["model"] == "toy"
    assert (rounds / "first_prompt.txt").read_text() == first_prompt
    assert (rounds / "round_000" / "report.json").exists()
    nodes = build_node_sets(Switches(), SwitchesPlanner().operator_specs)["turn_on"]
    final = load_dbn(rounds / "final_dbn.json", nodes)
    assert final.kept() == {"on(S)", "locked(S)"}


def test_starting_dbn_is_refined_over_rounds(tmp_path: Path) -> None:
    cfg, rounds = setup(tmp_path), tmp_path / "rounds"
    start = tmp_path / "turn_on.json"
    start.write_text(json.dumps({"operator": "turn_on(S)", "parents": MISSING}))
    assert script.main(args(cfg, rounds, "--dbn", str(start), "--hint", "node")) == 3
    call = rounds / "transcript" / "call_000"
    prompt = (call / "prompt.txt").read_text()
    assert "## Current edges" in prompt and "responsible node: locked(S)" in prompt
    (call / "response.txt").write_text(GOOD)
    assert script.main(args(cfg, rounds, "--dbn", str(start), "--hint", "node")) == 0
    assert (rounds / "round_000" / "prompt.txt").read_text() == prompt
    assert (rounds / "round_000" / "response.txt").read_text() == GOOD
    assert json.loads((rounds / "round_000" / "dbn.json").read_text())["parents"]["reward"]
    assert (rounds / "round_001" / "report.json").exists()


def test_run_that_does_not_reach_a_pass_exits_one(tmp_path: Path) -> None:
    cfg, rounds = setup(tmp_path), tmp_path / "rounds"
    call = rounds / "transcript" / "call_000"
    call.mkdir(parents=True)
    unchanged = "EDGES\nNow on(S) -> Next reward\nRATIONALES\n"
    start = tmp_path / "turn_on.json"
    start.write_text(json.dumps({"operator": "turn_on(S)", "parents": MISSING}))
    assert script.main(args(cfg, rounds, "--dbn", str(start))) == 3
    (call / "response.txt").write_text(unchanged)
    assert script.main(args(cfg, rounds, "--dbn", str(start))) == 1
    assert json.loads((rounds / "llm_refine.json").read_text())["result"]["status"] == "no_change"


def test_missing_prompt_text_is_an_error_naming_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = setup(tmp_path, operator_file=False)
    assert script.main(args(cfg, tmp_path / "rounds")) == 2
    assert "switches_turn_on.txt" in capsys.readouterr().err


def test_endpoint_reviser_is_built_from_the_llm_block(tmp_path: Path) -> None:
    cfg = load_config(setup(tmp_path))
    reviser = build_reviser(cfg, "endpoint", tmp_path / "t")
    assert isinstance(reviser, TranscriptReviser) and isinstance(reviser.inner, EndpointReviser)
    assert reviser.inner.cfg.model == "toy" and reviser.inner.cfg.temperature == 0.0
    assert json.loads((tmp_path / "t" / "endpoint.json").read_text())["model"] == "toy"
    manual = build_reviser(cfg, "file", tmp_path / "m")
    assert isinstance(manual, TranscriptReviser) and manual.inner is None


def test_unknown_hint_in_the_config_is_rejected(tmp_path: Path) -> None:
    cfg = setup(tmp_path)
    cfg.write_text(cfg.read_text().replace("max_rounds: 3", "max_rounds: 3, hint: all"))
    with pytest.raises(ValueError, match="hint"):
        load_config(cfg)
