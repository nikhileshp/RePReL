"""Acceptance of the generic verifier and loops on Taxi (plan steps B1c N3, B1d, B1e).

These tests run the real loops on the small ``five`` layout and take a few minutes together,
so they carry the ``acceptance`` marker and are left out of the default ``pytest`` run:

    uv run pytest -m acceptance

Settings are those agreed for Taxi verification (see ``tests/taxi_helpers.py``): the subtask
fails when its precondition breaks, the terminal reward is 11 and its negative is paid on
failure, and passengers start at different depots.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reprel.abstraction.dbn import load_dbn
from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.llm_refine import llm_refine
from reprel.verification.refine import partitions_agree, refine
from reprel.verification.reviser import RecordedReviser
from tests.taxi_helpers import (
    ROLE_DROP,
    ROLE_PICKUP,
    dfoci,
    spec_of,
    taxi_refine,
    taxi_verifier,
)

# Every test in this file is an acceptance test (deselected by default, see pyproject.toml).
pytestmark = pytest.mark.acceptance

# The first LLM-built DBN for pickup(P), converted to the code's node names, and a
# hand-written DBN for drop(P); both live with the test data.
DBN_DIR = Path(__file__).parent / "data" / "taxi_dbn"


def same_partition_as_dfoci(operator: str, kept: frozenset[str], n: int = 2) -> bool:
    """True if ``kept`` groups the explored states of ``operator`` exactly as D-FOCI does."""
    v = taxi_verifier(n)
    ours = NodeAbstraction({operator: kept}, v.node_sets)
    return partitions_agree(v.bases(operator), [ours, dfoci(v)])


# ------------------------------------------------------------------ R1 to R3: policy never
def test_r1_from_nothing_pickup_ends_at_the_hand_written_abstraction() -> None:
    """Starting empty and leaving exceptions alone, the loop finds D-FOCI's partition."""
    result = taxi_refine("pickup", "empty", "never")
    assert result.final == ROLE_PICKUP  # taxi cell and P's cell; no other-passenger node
    assert same_partition_as_dfoci("pickup", result.final)


def test_r2_the_llm_built_dbn_needs_no_addition_and_leaves_only_exceptions() -> None:
    """The first LLM DBN already keeps what is needed; what is left is wrong-object steps."""
    v = taxi_verifier(2)
    kept = load_dbn(DBN_DIR / "pickup.json", v.node_sets["pickup"]).kept()
    result = refine(v, spec_of(v, "pickup"), kept)
    assert not [s for s in result.steps if s.action == "add"]
    assert result.residual and all(cx.in_exception_set for cx in result.residual)
    # with a single passenger there is no other passenger, hence nothing left over
    one = taxi_verifier(1)
    alone = refine(one, spec_of(one, "pickup"), kept)
    assert alone.residual == () and alone.report.violations == 0


def test_r3_from_everything_all_other_passenger_nodes_are_pruned() -> None:
    """Starting with every node, pruning removes everything about other passengers."""
    result = taxi_refine("pickup", "all", "never")
    assert result.final == ROLE_PICKUP
    assert result.partition_invariant
    assert same_partition_as_dfoci("pickup", result.final)


# ------------------------------------------------------------------ R4, R8: policy always
def test_r4_fixing_exceptions_adds_where_other_passengers_wait_and_little_else() -> None:
    """With failure termination, other passengers' cells matter; their destinations do not."""
    result = taxi_refine("pickup", "empty", "always")
    assert ROLE_PICKUP < result.final and "at(Q,Location)" in result.final
    assert "in(Q,taxi)" not in result.final and "dest(Q,Location)" not in result.final
    assert result.report.violations == 0 and result.residual == ()
    # the model-irrelevant key is larger than D-FOCI's; the factor is what the report records
    plain = taxi_refine("pickup", "empty", "never")
    assert result.report.abstract_states > plain.report.abstract_states


def test_r8_without_failure_termination_the_sampled_result_is_the_same() -> None:
    """Finding: switching failure termination off does not change what the loop keeps.

    The expectation was that more about other passengers would be needed, because the subtask
    then carries on with the wrong passenger aboard. The loop does not see that: a state with
    another passenger aboard breaks the precondition of pickup(P), so it is outside the scope
    the verifier tests. What goes wrong there shows up only in the exact check, as violating
    cells over all reachable states (results/taxi_ground/README.md, and
    tests/test_review_fixes.py::test_dominance_report_also_counts_violating_cells_outside_the_scope).
    """
    result = taxi_refine("pickup", "empty", "always", fail=False)
    with_failure = taxi_refine("pickup", "empty", "always")
    assert result.final == with_failure.final
    assert "at(Q,Location)" in result.final and result.report.violations == 0


# ------------------------------------------------------------------ R5: an ordinary violation
def test_r5_hiding_the_passengers_own_cell_is_an_ordinary_violation() -> None:
    """A missing fact about P itself is blamed on that node and is not an exception."""
    v = taxi_verifier(2)
    abstraction = NodeAbstraction({"pickup": frozenset({"at(taxi,Location)"})}, v.node_sets)
    report = v.verify(spec_of(v, "pickup"), abstraction)
    own = [cx for cx in report.counterexamples if cx.responsible == ("at(P,Location)",)]
    assert own and not any(cx.in_exception_set for cx in own)
    assert report.violations > report.exception_violations


# ------------------------------------------------------------------ R6: drop
@pytest.mark.parametrize("start", ["empty", "all"])
def test_r6_drop_ends_at_the_hand_written_partition_with_nothing_left(start: str) -> None:
    """drop(P) involves no wrong-object step: the loop ends clean from either start."""
    result = taxi_refine("drop", start, "never")
    assert result.final == ROLE_DROP and result.residual == ()
    assert same_partition_as_dfoci("drop", result.final)


# ------------------------------------------------------------------ R7: more passengers
@pytest.mark.parametrize("n", [3, 4])
def test_r7_more_passengers_give_the_same_kept_set(n: int) -> None:
    """The kept set found with two passengers is found again with three and four."""
    assert taxi_refine("pickup", "empty", "never", n=n).final == ROLE_PICKUP


# ------------------------------------------------------------------ L1 to L3: the LLM method
def edges_reply(*edges: tuple[str, str]) -> str:
    """A response in the required format listing ``edges`` as (Now node, Next node)."""
    lines = "\n".join(f"Now {parent} -> Next {child}" for parent, child in edges)
    return f"EDGES\n{lines}\nRATIONALES\n"


def test_l1_a_first_answer_equal_to_dfoci_needs_no_further_call() -> None:
    """Under ``never`` the LLM's first DBN passes at once; exceptions are reported."""
    v = taxi_verifier(2)
    first = load_dbn(DBN_DIR / "pickup.json", v.node_sets["pickup"])
    reviser = RecordedReviser([edges_reply(*first.edges())])
    result = llm_refine(v, spec_of(v, "pickup"), None, reviser, base_prompt="first prompt")
    assert result.status == "passed" and result.llm_calls == 1 and len(result.rounds) == 1
    assert result.residual and all(cx.in_exception_set for cx in result.residual)


def test_l2_a_missing_edge_is_shown_as_a_counterexample_and_fixed_by_the_reply() -> None:
    """Leaving out P's cell produces a counterexample about P; adding the edge fixes it."""
    v = taxi_verifier(2)
    nodes = v.node_sets["pickup"]
    full = load_dbn(DBN_DIR / "pickup.json", nodes)
    without = [e for e in full.edges() if e[0] != "at(P,Location)"]
    start = load_dbn(DBN_DIR / "pickup.json", nodes).__class__(
        nodes, {child: frozenset(p for p, c in without if c == child) for child in full.parents}
    )
    reviser = RecordedReviser([edges_reply(*full.edges())])
    result = llm_refine(
        v, spec_of(v, "pickup"), start, reviser, base_prompt="first prompt", hint="diff"
    )
    prompt = reviser.prompts[0]
    assert "COUNTEREXAMPLE 1" in prompt and "operator: pickup(" in prompt
    assert "differs: A has at(p" in prompt  # the two states differ in a passenger's cell
    assert result.status == "passed" and result.final.kept() == ROLE_PICKUP


def test_l3_under_always_the_llm_is_shown_exceptions_and_can_fix_them() -> None:
    """Shown wrong-pickup pairs, a reply that adds the other-passenger edges ends clean."""
    v = taxi_verifier(2)
    nodes = v.node_sets["pickup"]
    first = load_dbn(DBN_DIR / "pickup.json", nodes)
    fix = [("at(Q,Location)", "terminated"), ("delivered(Q)", "terminated")]
    reviser = RecordedReviser([edges_reply(*first.edges(), *fix)])
    result = llm_refine(
        v, spec_of(v, "pickup"), first, reviser,
        base_prompt="first prompt", policy=ExceptionPolicy("always"),
    )  # fmt: skip
    assert result.status == "passed" and result.rounds[-1].report.violations == 0
    assert {"at(Q,Location)", "delivered(Q)"} <= result.final.kept()


# ------------------------------------------------------------------ N3: training is unchanged
CONFIG = """
name: n3
condition: {condition}
domain: {{name: taxi, num_passengers: 2, layout: five, max_steps: 300}}
abstraction: {abstraction}
agent: {{alpha: 0.1, gamma: 0.99, terminal_reward: 10.0}}
epsilon: {{schedule: linear, start: 0.75, end: 0.01, episodes: 200}}
training: {{total_steps: 20000, eval_every: 5000, eval_episodes: 10, eval_epsilon: 0.01}}
seeds: [0]
"""


def test_n3_training_on_the_dbn_reproduces_training_on_dfoci(tmp_path: Path) -> None:
    """Default semantics: the DBN-derived key gives the same learning curve as D-FOCI."""
    from reprel.scripts import run as run_script

    curves = {}
    for condition, abstraction in (
        ("reprel_dfoci", "{name: dfoci, spec: taxi}"),
        ("reprel_dbn", f"{{name: nodes, path: {DBN_DIR}}}"),
    ):
        cfg = tmp_path / f"{condition}.yaml"
        cfg.write_text(CONFIG.format(condition=condition, abstraction=abstraction))
        assert run_script.main(["--config", str(cfg), "--out", str(tmp_path / "out")]) == 0
        metrics = (tmp_path / "out" / "n3" / condition / "seed_0" / "metrics.csv").read_text()
        # the first column names the condition; everything else must be identical
        curves[condition] = [line.split(",", 1)[1] for line in metrics.splitlines()]
    assert curves["reprel_dbn"] == curves["reprel_dfoci"]
