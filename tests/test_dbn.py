"""Tests of the two-slice DBN: loading and validating it, and deriving the kept set from it.

A DBN says which Now nodes influence which Next nodes of one operator. The kept set (the
state key) is everything reachable backwards from ``reward`` and ``terminated``. All tests
use the operator ``turn_on(S)`` of the made-up Switches domain.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reprel.abstraction.dbn import DBN, DBNError, load_dbn, make_dbn
from reprel.abstraction.nodes import NodeSet, generate_nodes
from tests.synthetic_domains import SWITCHES_DBN, TURN_ON, Switches


def nodes() -> NodeSet:
    """Node set of ``turn_on(S)``: on, locked and dusty for S and for other switches Q."""
    dom = Switches()
    # the object -> type map of one start state is all the generator needs besides the spec
    return generate_nodes(TURN_ON, dom.predicates, dom.reset(np.random.default_rng(0)).types())


def write(tmp_path: Path, parents: dict[str, Any], operator: str = "turn_on(S)") -> Path:
    """Write a DBN file (``operator`` plus Next node -> Now parents) and return its path."""
    path = tmp_path / "dbn.json"
    path.write_text(json.dumps({"operator": operator, "parents": parents}))
    return path


# ------------------------------------------------------------------ A3a: loader
def test_well_formed_file_loads(tmp_path: Path) -> None:
    """A correct file gives a DBN whose parents and edges match the file."""
    dbn = load_dbn(write(tmp_path, SWITCHES_DBN), nodes())
    assert isinstance(dbn, DBN)
    # the parents of a Next node are stored as a set of Now node names
    assert dbn.parents["reward"] == frozenset({"on(S)", "locked(S)", "action"})
    # edges() lists (Now, Next) pairs: locked(S) influences the next value of on(S)
    assert ("locked(S)", "on(S)") in dbn.edges()


def test_names_are_matched_ignoring_whitespace_and_bare_operator_name(tmp_path: Path) -> None:
    """Spaces inside node names and an operator written without its roles are accepted."""
    # hand-written and LLM-written files vary in spacing; " on( S ) " must mean on(S)
    dbn = load_dbn(write(tmp_path, {" on( S ) ": ["locked( S )"]}, operator="turn_on"), nodes())
    assert dbn.parents["on(S)"] == frozenset({"locked(S)"})


def test_aliases_translate_another_spelling(tmp_path: Path) -> None:
    """Names from another vocabulary are mapped to node names through ``aliases``."""
    # the file uses is_on and lock, which are not predicates of the domain
    path = write(tmp_path, {"is_on(S)": ["lock(S)"]})
    dbn = load_dbn(path, nodes(), aliases={"is_on(S)": "on(S)", "lock(S)": "locked(S)"})
    assert dbn.parents["on(S)"] == frozenset({"locked(S)"})


def test_unknown_node_is_an_error_naming_the_edge_and_the_valid_names(tmp_path: Path) -> None:
    """A name that is not a node is refused, and the message helps to correct it."""
    # the message must show the bad name, the edge it came from and the valid names
    with pytest.raises(DBNError, match=r"fuel\(S\).*->.*reward.*valid.*on\(S\)"):
        load_dbn(write(tmp_path, {"reward": ["fuel(S)"]}), nodes())


def test_edge_into_a_node_that_is_not_a_next_node_is_an_error(tmp_path: Path) -> None:
    """Nothing can influence ``action``: it exists only in the Now slice."""
    with pytest.raises(DBNError, match=r"action.*not a Next node"):
        load_dbn(write(tmp_path, {"action": ["on(S)"]}), nodes())


def test_edge_out_of_a_node_that_is_not_a_now_node_is_an_error(tmp_path: Path) -> None:
    """``reward`` cannot be a parent: it exists only in the Next slice."""
    with pytest.raises(DBNError, match=r"reward.*->.*on\(S\).*not a Now node"):
        load_dbn(write(tmp_path, {"on(S)": ["reward"]}), nodes())


def test_dbn_for_another_operator_is_an_error(tmp_path: Path) -> None:
    """A file written for one operator cannot be loaded for another by mistake."""
    # the file says turn_off(S) while the node set is that of turn_on
    with pytest.raises(DBNError, match=r"turn_off.*turn_on"):
        load_dbn(write(tmp_path, SWITCHES_DBN, operator="turn_off(S)"), nodes())


def test_missing_next_nodes_have_no_parents() -> None:
    """Next nodes the input does not mention are present, with an empty parent set."""
    dbn = make_dbn(nodes(), {"reward": ["on(S)"]})
    # dusty(S) was not mentioned, and the table has exactly one entry per Next node, so
    # code that reads the DBN never needs to guard against a missing key
    assert dbn.parents["dusty(S)"] == frozenset() and set(dbn.parents) == {
        n.name for n in nodes().next
    }


# ------------------------------------------------------------------ A3b: closure
# reward <- on(S) <- locked(S) <- dusty(S): each node is one more step away from the reward.
CHAIN = {"reward": ["on(S)"], "on(S)": ["locked(S)"], "locked(S)": ["dusty(S)"]}


# Depth 0 keeps the direct parents of the reward; every further depth follows one more edge;
# None follows edges until nothing new is found.
@pytest.mark.parametrize(
    ("depth", "expected"),
    [
        (0, {"on(S)"}),
        (1, {"on(S)", "locked(S)"}),
        (2, {"on(S)", "locked(S)", "dusty(S)"}),
        (None, {"on(S)", "locked(S)", "dusty(S)"}),
    ],
)
def test_closure_follows_a_chain_one_step_per_depth(depth: int | None, expected: set[str]) -> None:
    """``kept(max_depth)`` unrolls the DBN one time step per unit of depth."""
    assert make_dbn(nodes(), CHAIN).kept(depth) == expected


def test_closure_terminates_on_a_cycle() -> None:
    """Two nodes that influence each other do not make the closure loop forever."""
    cyclic = {"terminated": ["on(S)"], "on(S)": ["locked(S)"], "locked(S)": ["on(S)"]}
    # the closure also starts from terminated, not only from reward
    assert make_dbn(nodes(), cyclic).kept() == {"on(S)", "locked(S)"}


def test_node_with_no_path_to_reward_or_termination_is_not_kept() -> None:
    """The hand-written Switches DBN yields the known answer for ``turn_on(S)``."""
    kept = make_dbn(nodes(), SWITCHES_DBN).kept()
    assert kept == {"on(S)", "locked(S)"}  # dusty(S) and all other-switch nodes are left out


def test_action_is_followed_but_never_returned() -> None:
    """``action`` may be a parent, but the kept set holds state nodes only."""
    assert "action" not in make_dbn(nodes(), {"reward": ["action", "on(S)"]}).kept()


def test_with_edges_adds_and_never_removes() -> None:
    """``with_edges`` returns a larger DBN; the LLM loop relies on edges only being added."""
    dbn = make_dbn(nodes(), {"reward": ["on(S)"]})
    # add one edge: locked(S) influences termination
    grown = dbn.with_edges([("locked(S)", "terminated")])
    # the old edges are a strict subset of the new ones, and the new edge enlarges the key
    assert set(dbn.edges()) < set(grown.edges()) and grown.kept() == {"on(S)", "locked(S)"}
