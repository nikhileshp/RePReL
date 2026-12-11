"""LLM starts for the Fickle Taxi: prompt text, generation and the run's check of it.

No test calls an endpoint: every LLM answer is scripted (``RecordedReviser``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# The experiment scripts are not a package; they import each other by bare name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dynabs_exp1 as exp1  # noqa: E402
import dynabs_exp1_generate as gen  # noqa: E402
from dynabs_problems import EXP1_PROMPT_DIR, llm_problem, make_problem  # noqa: E402

from reprel.verification.reviser import EndpointConfig, RecordedReviser  # noqa: E402

FICKLE_DIR = Path("Generate/prompts/exp1_fickle")
ENDPOINT = EndpointConfig(base_url="http://none", model="scripted", temperature=0.7)
SERVER = {"context_length": 24576}
NOISE = {"slip_prob": 0.2, "fickle_prob": 0.3}
# One answer per operator, in the order the generator asks (pickup, then drop); the drop
# answer uses the Fickle Taxi's own variable.
PICKUP = "EDGES\nNow at(taxi,Location) -> Next in(P,taxi)\n\nRATIONALES\nnone\n"
DROP = "EDGES\nNow dest-fixed(P) -> Next dest(P,Location)\n\nRATIONALES\nnone\n"


def fickle_problem():  # type: ignore[no-untyped-def]
    return make_problem("taxi", 1, **NOISE)


def test_fickle_prompts_differ_only_where_the_domain_does() -> None:
    for operator in ("pickup", "drop"):
        # The operator text of Experiment 1 comes first; the Fickle files add guidance
        # about reward and termination after it.
        name = f"taxi_{operator}.txt"
        base = (EXP1_PROMPT_DIR / name).read_text().rstrip("\n")
        assert (FICKLE_DIR / name).read_text().startswith(base)
    rules = (FICKLE_DIR / "taxi_rules.txt").read_text()
    assert "never changes during an episode" not in rules
    assert "0.3" in rules and "0.8" in rules and "0.1" in rules
    assert "dest-fixed(X)" in (FICKLE_DIR / "taxi_predicates.txt").read_text()
    # The rewards line is that of Experiment 1.
    reward = [line for line in rules.split("\n") if line.startswith("Rewards:")]
    old = (EXP1_PROMPT_DIR / "taxi_rules.txt").read_text().split("\n")
    assert reward == [line for line in old if line.startswith("Rewards:")]


def test_the_fickle_prompt_offers_dest_fixed_as_a_node() -> None:
    plain = gen.problem_with_prompts("taxi", FICKLE_DIR)
    fickle = gen.problem_with_prompts("taxi", FICKLE_DIR, **NOISE)
    assert "dest-fixed(P)" not in {n.name for n in plain.node_sets()["drop"].state_nodes()}
    assert "dest-fixed(P)" in {n.name for n in fickle.node_sets()["drop"].state_nodes()}


def test_a_fickle_generation_is_read_with_its_prompt_folder_only(tmp_path: Path) -> None:
    path, complete = gen.generate(
        "taxi", tmp_path, ENDPOINT, 1, 0, inner=RecordedReviser([PICKUP, DROP]),
        server=SERVER, prompt_dir=FICKLE_DIR, **NOISE,
    )  # fmt: skip
    assert complete
    record = json.loads(path.read_text())
    assert record["taxi_noise"] == NOISE and record["prompt_dir"] == str(FICKLE_DIR)
    problem = fickle_problem()
    starts = exp1.starting(problem, "", "1d", tmp_path, 3000, FICKLE_DIR)
    assert ("dest-fixed(P)", "dest(P,Location)") in starts["drop"][0].edges()
    # The run checks the generation's rules against the prompt folder it is given.
    with pytest.raises(RuntimeError, match="rules text has changed"):
        exp1.starting(problem, "", "1d", tmp_path, 3000)
    assert llm_problem(problem, FICKLE_DIR).prompt_dir == FICKLE_DIR


def test_a_rerun_with_other_noise_is_refused(tmp_path: Path) -> None:
    gen.generate(
        "taxi", tmp_path, ENDPOINT, 1, 0, inner=RecordedReviser([PICKUP, DROP]),
        server=SERVER, prompt_dir=FICKLE_DIR, **NOISE,
    )  # fmt: skip
    # Without the fickle passenger the prompts list other nodes: their hashes differ.
    with pytest.raises(RuntimeError, match="another prompt_sha256"):
        gen.generate(
            "taxi", tmp_path, ENDPOINT, 1, 0, inner=RecordedReviser([]), server=SERVER,
            prompt_dir=FICKLE_DIR, slip_prob=0.2,
        )  # fmt: skip
