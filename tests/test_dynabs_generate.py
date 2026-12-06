"""Tests of dynabs generate, tie-break, model, unroll and settings. No real LLM call."""

from __future__ import annotations

import dataclasses

import pytest

from reprel.abstraction.dbn import load_dbn
from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.dynabs.evaluate import model_test
from reprel.dynabs.generate import FileGenerator, LLMGenerator
from reprel.dynabs.model import (
    ModelSet,
    edge_count,
    restrict,
    same,
    state_parents,
    to_dict,
    variables,
    without_edge,
)
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.settings import FROZEN, LLM, Settings
from reprel.dynabs.taxi import DBN_DIR, TaxiSetup, taxi_problem
from reprel.dynabs.tiebreak import LLMTieBreaker, parse_pick
from reprel.dynabs.unroll import abstraction, unroll
from reprel.dynabs.update import B_TIE_LLM, decide
from reprel.verification.reviser import RecordedReviser
from tests.dynabs_helpers import hand_rows
from tests.test_dynabs_evaluate import TIE_ROWS, V

ANSWER = (
    "Reasoning first.\n\nEDGES\nNow in(P,taxi) -> Next reward\nNow action -> Next reward\n"
    "Now at(taxi,Location) -> Next at(taxi,Location)\n\nRATIONALES\nBecause.\n"
)
OTHER = ANSWER.replace("Now action -> Next reward\n", "")
THIRD = ANSWER.replace("Now in(P,taxi) -> Next reward", "Now at(P,Location) -> Next reward")
BAD = "EDGES\nNow in(P,taxi) -> Next no_such_node\n"


def test_only_role_and_global_nodes_are_variables() -> None:
    problem = taxi_problem(TaxiSetup(passengers=2))
    for full in problem.node_sets().values():
        assert any(node.kind == "other" for node in full.now)
        nodes = restrict(full)
        assert all(node.kind != "other" for node in (*nodes.now, *nodes.next))
        assert all("Q" not in name and "others:" not in name for name in variables(nodes))


def test_file_generator_reads_the_starting_dbn() -> None:
    problem = taxi_problem()
    node_sets = problem.node_sets()
    generator = FileGenerator(DBN_DIR, node_sets)
    assert problem.operators == ("pickup", "drop")
    (pickup,) = generator.propose("pickup", 1)
    assert same(pickup, load_dbn(DBN_DIR / "pickup.json", restrict(node_sets["pickup"])))
    assert unroll(pickup) == pickup.kept() == {"at(P,Location)", "at(taxi,Location)"}
    (drop,) = generator.propose("drop")
    assert unroll(drop) == {"at(taxi,Location)", "dest(P,Location)", "in(P,taxi)"}


def test_llm_generator_samples_until_k_distinct_dbns() -> None:
    problem = taxi_problem()
    # The second answer repeats the first; the fourth is the third distinct DBN.
    reviser = RecordedReviser([ANSWER, ANSWER, OTHER, THIRD, ANSWER])
    generator = LLMGenerator(reviser, problem.node_sets(), problem.prompts())
    found = generator.propose("pickup", 3)
    assert len(found) == 3 and not any(same(found[0], dbn) for dbn in found[1:])
    assert unroll(found[0]) == {"in(P,taxi)"}
    assert generator.calls == {"pickup": 4} and generator.duplicates == [("pickup", 1, 0)]
    # The same prompt each time: the existing template over the variables in scope.
    assert reviser.prompts == [generator.prompt("pickup")] * 4
    assert "in(P,taxi)" in reviser.prompts[0] and "(Q" not in reviser.prompts[0]


def test_llm_generator_stops_at_the_call_limit() -> None:
    problem = taxi_problem()
    reviser = RecordedReviser([ANSWER] * 6)
    generator = LLMGenerator(reviser, problem.node_sets(), problem.prompts())
    found = generator.propose("pickup", 3)
    # Six calls, one distinct DBN, five duplicates of it.
    assert len(found) == 1 and generator.calls == {"pickup": 6}
    assert generator.duplicates == [("pickup", call, 0) for call in range(1, 6)]
    assert Settings().max_generate_calls == 6 and Settings().generate_temperature == 0.7


def test_llm_generator_retries_and_records_a_failure() -> None:
    problem = taxi_problem()
    reviser = RecordedReviser([BAD, ANSWER, BAD, BAD, BAD])
    generator = LLMGenerator(reviser, problem.node_sets(), problem.prompts(), max_calls=2)
    found = generator.propose("pickup", 2)
    # Call 0 was read on its first retry; call 1 failed three times and gives no DBN.
    assert len(found) == 1 and len(reviser.prompts) == 5
    assert (
        reviser.prompts[1].startswith(reviser.prompts[0]) and "no_such_node" in reviser.prompts[1]
    )
    assert [(op, call) for op, call, _ in generator.failures] == [("pickup", 1)]


def test_parse_pick() -> None:
    names = ("at(P,Location)", "in(P,taxi)")
    assert parse_pick("Because.\nPICK: in(P,taxi)", names) == "in(P,taxi)"
    assert parse_pick("**PICK:** `at(P, Location)`\n", names) == "at(P,Location)"
    assert parse_pick("PICK: x\nPICK: in(P,taxi)", names) == "in(P,taxi)"
    assert parse_pick("PICK: something_else", names) is None
    assert parse_pick("I would pick in(P,taxi).", names) is None


def test_llm_tie_breaker_asks_through_the_reviser() -> None:
    view, nodes = hand_rows(V, TIE_ROWS)
    dbn = start_dbn(nodes, ["x"])
    reviser = RecordedReviser(["no pick here", "PICK: z"])
    breaker = LLMTieBreaker(reviser, rules="The rules of the domain.")
    settings = Settings(min_support=2, edge_check=False, tie_break=LLM)
    done = decide(model_test(view, dbn), None, dbn, settings, view=view, tie_breaker=breaker)
    assert [(c.parent, c.target, c.basis) for c in done.changes] == [("z", "reward", B_TIE_LLM)]
    # One unreadable answer, one retry with the note appended.
    assert breaker.calls == 2 and reviser.prompts[1].startswith(reviser.prompts[0])
    prompt = reviser.prompts[0]
    assert "The rules of the domain." in prompt and "Target: reward." in prompt
    assert "\n  y\n  z\n" in prompt and "keeps these variables: x." in prompt
    # Two unreadable answers leave the tie open.
    silent = LLMTieBreaker(RecordedReviser(["?", "?"]), rules="r")
    done = decide(model_test(view, dbn), None, dbn, settings, view=view, tie_breaker=silent)
    assert done.changes == () and silent.unreadable == [("reward", ("y", "z"))]


def test_model_helpers_and_unroll() -> None:
    _, nodes = hand_rows(V, TIE_ROWS)
    dbn = start_dbn(nodes, ["x", "y"])
    assert state_parents(dbn, "reward") == {"x", "y"}
    smaller = without_edge(dbn, "y", "reward")
    assert edge_count(smaller) == edge_count(dbn) - 1 and not same(dbn, smaller)
    assert "y" not in state_parents(smaller, "reward")
    assert to_dict(dbn)["parents"]["reward"] == sorted(dbn.parents["reward"])
    models = ModelSet({"op": dbn})
    assert models["op"] is dbn and models.same(ModelSet({"op": dbn}))
    assert not models.same(models.with_dbn("op", smaller))
    made = abstraction(models)
    assert isinstance(made, NodeAbstraction) and unroll(dbn) == dbn.kept()


def test_settings() -> None:
    assert FROZEN.min_support == 2 and FROZEN.check_interval == 1000
    assert not FROZEN.edge_check and not FROZEN.remove_edges and FROZEN.tie_break == "wait"
    with pytest.raises(dataclasses.FrozenInstanceError):
        FROZEN.min_support = 1  # type: ignore[misc]
    with pytest.raises(ValueError):
        Settings(tie_break="guess")
    for name in ("min_support", "round_limit", "k_candidates", "check_interval"):
        with pytest.raises(ValueError):
            dataclasses.replace(FROZEN, **{name: 0})  # type: ignore[arg-type]
