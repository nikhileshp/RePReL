import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reprel.abstraction.dbn import DBN, DBNError, load_dbn, make_dbn
from reprel.abstraction.nodes import NodeSet, generate_nodes
from tests.synthetic_domains import SWITCHES_DBN, TURN_ON, Switches


def nodes() -> NodeSet:
    dom = Switches()
    return generate_nodes(TURN_ON, dom.predicates, dom.reset(np.random.default_rng(0)).types())


def write(tmp_path: Path, parents: dict[str, Any], operator: str = "turn_on(S)") -> Path:
    path = tmp_path / "dbn.json"
    path.write_text(json.dumps({"operator": operator, "parents": parents}))
    return path


# ------------------------------------------------------------------ A3a: loader
def test_well_formed_file_loads(tmp_path: Path) -> None:
    dbn = load_dbn(write(tmp_path, SWITCHES_DBN), nodes())
    assert isinstance(dbn, DBN)
    assert dbn.parents["reward"] == frozenset({"on(S)", "locked(S)", "action"})
    assert ("locked(S)", "on(S)") in dbn.edges()


def test_names_are_matched_ignoring_whitespace_and_bare_operator_name(tmp_path: Path) -> None:
    dbn = load_dbn(write(tmp_path, {" on( S ) ": ["locked( S )"]}, operator="turn_on"), nodes())
    assert dbn.parents["on(S)"] == frozenset({"locked(S)"})


def test_aliases_translate_another_spelling(tmp_path: Path) -> None:
    path = write(tmp_path, {"is_on(S)": ["lock(S)"]})
    dbn = load_dbn(path, nodes(), aliases={"is_on(S)": "on(S)", "lock(S)": "locked(S)"})
    assert dbn.parents["on(S)"] == frozenset({"locked(S)"})


def test_unknown_node_is_an_error_naming_the_edge_and_the_valid_names(tmp_path: Path) -> None:
    with pytest.raises(DBNError, match=r"fuel\(S\).*->.*reward.*valid.*on\(S\)"):
        load_dbn(write(tmp_path, {"reward": ["fuel(S)"]}), nodes())


def test_edge_into_a_node_that_is_not_a_next_node_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DBNError, match=r"action.*not a Next node"):
        load_dbn(write(tmp_path, {"action": ["on(S)"]}), nodes())


def test_edge_out_of_a_node_that_is_not_a_now_node_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DBNError, match=r"reward.*->.*on\(S\).*not a Now node"):
        load_dbn(write(tmp_path, {"on(S)": ["reward"]}), nodes())


def test_dbn_for_another_operator_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DBNError, match=r"turn_off.*turn_on"):
        load_dbn(write(tmp_path, SWITCHES_DBN, operator="turn_off(S)"), nodes())


def test_missing_next_nodes_have_no_parents() -> None:
    dbn = make_dbn(nodes(), {"reward": ["on(S)"]})
    assert dbn.parents["dusty(S)"] == frozenset() and set(dbn.parents) == {
        n.name for n in nodes().next
    }


# ------------------------------------------------------------------ A3b: closure
CHAIN = {"reward": ["on(S)"], "on(S)": ["locked(S)"], "locked(S)": ["dusty(S)"]}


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
    assert make_dbn(nodes(), CHAIN).kept(depth) == expected


def test_closure_terminates_on_a_cycle() -> None:
    cyclic = {"terminated": ["on(S)"], "on(S)": ["locked(S)"], "locked(S)": ["on(S)"]}
    assert make_dbn(nodes(), cyclic).kept() == {"on(S)", "locked(S)"}


def test_node_with_no_path_to_reward_or_termination_is_not_kept() -> None:
    kept = make_dbn(nodes(), SWITCHES_DBN).kept()
    assert kept == {"on(S)", "locked(S)"}  # dusty(S) and all other-switch nodes are left out


def test_action_is_followed_but_never_returned() -> None:
    assert "action" not in make_dbn(nodes(), {"reward": ["action", "on(S)"]}).kept()


def test_with_edges_adds_and_never_removes() -> None:
    dbn = make_dbn(nodes(), {"reward": ["on(S)"]})
    grown = dbn.with_edges([("locked(S)", "terminated")])
    assert set(dbn.edges()) < set(grown.edges()) and grown.kept() == {"on(S)", "locked(S)"}
