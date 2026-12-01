"""Tests of the ``llm_refine`` command line, run in manual mode (``--reviser file``).

In manual mode no LLM is contacted: the command writes the prompt to a file and exits with
code 3 until a response file is put beside it. The tests play the part of the person (or
LLM) by writing that response file and running the same command again.
"""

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

# Config for Switches. {prompts} is filled with the folder of prompt texts; the doubled
# braces are literal braces for str.format. The endpoint address is never contacted.
CFG = """
name: l
condition: reprel_dbn
domain: {{name: switches}}
agent: {{terminal_reward: 10.0}}
verification: {{pairs: 320, explore_episodes: 60}}
llm: {{base_url: "http://localhost:9/v1", model: toy, prompt_dir: {prompts}, max_rounds: 3}}
"""
# A starting DBN for turn_on(S) with a gap: no edge from locked(S), so the key is {on(S)}.
MISSING = {"reward": ["on(S)", "action"], "terminated": ["on(S)", "action"]}
# A response that repeats those four edges and adds the missing one from locked(S).
GOOD = (
    "EDGES\nNow on(S) -> Next reward\nNow action -> Next reward\nNow on(S) -> Next terminated\n"
    "Now action -> Next terminated\nNow locked(S) -> Next terminated\nRATIONALES\n"
)


def setup(tmp_path: Path, operator_file: bool = True) -> Path:
    """Write the prompt texts and the config; return the config path.

    ``operator_file=False`` leaves out the text describing the operator, to test the error.
    """
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    # file names follow <domain>_rules.txt and <domain>_<operator>.txt
    (prompts / "switches_rules.txt").write_text("A flip toggles a switch unless it is blocked.\n")
    if operator_file:
        (prompts / "switches_turn_on.txt").write_text("Ends when switch S is on.\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CFG.format(prompts=prompts))
    return cfg


def args(cfg: Path, rounds: Path, *extra: str) -> list[str]:
    """Command line for refining ``turn_on`` in manual mode, writing into ``rounds``."""
    return ["--config", str(cfg), "--operator", "turn_on", "--rounds", str(rounds),
            "--reviser", "file", *extra]  # fmt: skip


def test_manual_run_waits_for_the_response_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without ``--dbn``: the first prompt is written, the run waits, then finishes."""
    cfg, rounds = setup(tmp_path), tmp_path / "rounds"
    # first run: the prompt is written and the command stops with exit code 3 (pending)
    assert script.main(args(cfg, rounds)) == 3
    call = rounds / "transcript" / "call_000"
    first_prompt = (call / "prompt.txt").read_text()
    # it is the first prompt of the operator, listing the nodes
    assert "## Nodes" in first_prompt and "  locked(S)\n" in first_prompt
    # the message on stderr says where the response has to be put
    assert str(call / "response.txt") in capsys.readouterr().err
    # supply a correct answer and run the same command again: it resumes and passes
    (call / "response.txt").write_text(GOOD)
    assert script.main(args(cfg, rounds)) == 0
    data = json.loads((rounds / "llm_refine.json").read_text())
    # the stored call was replayed and counted as the run's single LLM call
    assert data["result"]["status"] == "passed" and data["result"]["llm_calls"] == 1
    # the settings of the run are recorded: the default hint and the model from the config
    assert data["hint"] == "diff" and data["model"] == "toy"
    # the output files: the first prompt, one folder per round, and the final DBN
    assert (rounds / "first_prompt.txt").read_text() == first_prompt
    assert (rounds / "round_000" / "report.json").exists()
    # the final DBN file can be loaded again and yields the correct kept set
    nodes = build_node_sets(Switches(), SwitchesPlanner().operator_specs)["turn_on"]
    final = load_dbn(rounds / "final_dbn.json", nodes)
    assert final.kept() == {"on(S)", "locked(S)"}


def test_starting_dbn_is_refined_over_rounds(tmp_path: Path) -> None:
    """With ``--dbn``: the first call already carries counterexamples for that DBN."""
    cfg, rounds = setup(tmp_path), tmp_path / "rounds"
    # the starting DBN with the gap, as a file
    start = tmp_path / "turn_on.json"
    start.write_text(json.dumps({"operator": "turn_on(S)", "parents": MISSING}))
    # first run stops, waiting for the response to the round-0 prompt
    assert script.main(args(cfg, rounds, "--dbn", str(start), "--hint", "node")) == 3
    call = rounds / "transcript" / "call_000"
    prompt = (call / "prompt.txt").read_text()
    # a round prompt: current edges, and (because of --hint node) the blamed node
    assert "## Current edges" in prompt and "responsible node: locked(S)" in prompt
    (call / "response.txt").write_text(GOOD)
    # second run replays the call and passes
    assert script.main(args(cfg, rounds, "--dbn", str(start), "--hint", "node")) == 0
    # round 0 stores exactly the texts exchanged and the DBN that was tested in it
    assert (rounds / "round_000" / "prompt.txt").read_text() == prompt
    assert (rounds / "round_000" / "response.txt").read_text() == GOOD
    assert json.loads((rounds / "round_000" / "dbn.json").read_text())["parents"]["reward"]
    # round 1 is the verification of the repaired DBN
    assert (rounds / "round_001" / "report.json").exists()


def test_run_that_does_not_reach_a_pass_exits_one(tmp_path: Path) -> None:
    """A run that ends with violations left exits with code 1, so scripts can tell."""
    cfg, rounds = setup(tmp_path), tmp_path / "rounds"
    # the folder of the first call, created ahead so the response can be written into it
    call = rounds / "transcript" / "call_000"
    call.mkdir(parents=True)
    # a response that only repeats an edge the DBN already has
    unchanged = "EDGES\nNow on(S) -> Next reward\nRATIONALES\n"
    start = tmp_path / "turn_on.json"
    start.write_text(json.dumps({"operator": "turn_on(S)", "parents": MISSING}))
    # first run: pending
    assert script.main(args(cfg, rounds, "--dbn", str(start))) == 3
    (call / "response.txt").write_text(unchanged)
    # second run: the answer adds nothing, the loop stops with status no_change, exit code 1
    assert script.main(args(cfg, rounds, "--dbn", str(start))) == 1
    assert json.loads((rounds / "llm_refine.json").read_text())["result"]["status"] == "no_change"


def test_missing_prompt_text_is_an_error_naming_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing hand-written prompt file gives exit code 2 and names the file to write."""
    cfg = setup(tmp_path, operator_file=False)
    assert script.main(args(cfg, tmp_path / "rounds")) == 2
    assert "switches_turn_on.txt" in capsys.readouterr().err


def test_endpoint_reviser_is_built_from_the_llm_block(tmp_path: Path) -> None:
    """``build_reviser`` wires the config's ``llm`` block into the reviser; no call is made."""
    cfg = load_config(setup(tmp_path))
    reviser = build_reviser(cfg, "endpoint", tmp_path / "t")
    # an endpoint call is always wrapped in a transcript, so every call is stored on disk
    assert isinstance(reviser, TranscriptReviser) and isinstance(reviser.inner, EndpointReviser)
    # model from the config; temperature at its default of 0 for repeatable answers
    assert reviser.inner.cfg.model == "toy" and reviser.inner.cfg.temperature == 0.0
    # the endpoint settings are written beside the transcript
    assert json.loads((tmp_path / "t" / "endpoint.json").read_text())["model"] == "toy"
    # "file" is the manual mode: a transcript with no inner reviser
    manual = build_reviser(cfg, "file", tmp_path / "m")
    assert isinstance(manual, TranscriptReviser) and manual.inner is None


def test_unknown_hint_in_the_config_is_rejected(tmp_path: Path) -> None:
    """A misspelt ``llm.hint`` is caught when the config is loaded, before anything runs."""
    cfg = setup(tmp_path)
    # add hint: all to the llm block; valid values are none, diff and node
    cfg.write_text(cfg.read_text().replace("max_rounds: 3", "max_rounds: 3, hint: all"))
    with pytest.raises(ValueError, match="hint"):
        load_config(cfg)
