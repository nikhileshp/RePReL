from reprel.abstraction.dfoci import DFOCISpec, load_dfoci
from reprel.core.atoms import Atom, Literal
from reprel.structure.compare import compare_specs, edges_of, shape


def test_shape_canonicalises_existentials_per_literal_and_keeps_roles() -> None:
    assert shape(Literal(Atom("at", ("taxi", "Location3"))), {"P"}) == "at(taxi,V0)"
    assert shape(Literal(Atom("wall", ("L1", "Dir"))), set()) == "wall(V0,V1)"
    assert shape(Literal(Atom("in", ("P", "taxi")), False), {"P"}) == "not in(P,taxi)"


def test_edges_of_hand_taxi_spec() -> None:
    edges = edges_of(load_dfoci("taxi"))
    assert ("global", "at", "wall") in edges and ("global", "at", "move") in edges
    assert ("pickup", "in", "at") in edges and ("drop", "delivered", "dest") in edges
    assert ("global", "R", "move") in edges and ("pickup", "R", "in") in edges


def test_compare_reports_precision_recall_extras_and_misses() -> None:
    hand = load_dfoci("taxi")
    data = hand.to_dict()
    data["source"] = "learned"
    # drop wall from the move statement and the reward parents (it reaches the closure through
    # both); add a spurious dest influence to pickup
    data["statements"][0]["influences"] = ["at(taxi,L1)", "move(Dir)"]
    data["reward_parents"] = ["at(taxi,L1)", "move(Dir)"]
    data["statements"][1]["influences"].append("dest(P,L)")
    learned = DFOCISpec.from_dict(data)
    report = compare_specs(hand, learned)
    p, r = report.precision_recall("edges")
    assert p < 1.0 and r < 1.0
    assert ("global", "at", "wall") in report.edges_hand - report.edges_learned
    assert ("pickup", "in", "dest") in report.edges_learned - report.edges_hand
    assert "wall(V0,V1)" in report.closure_hand["pickup"] - report.closure_learned["pickup"]
    assert "dest(P,V0)" in report.closure_learned["pickup"] - report.closure_hand["pickup"]
    md = report.to_markdown()
    assert "| pickup |" in md and "wall" in md and "precision" in md.lower()


def test_identical_specs_score_one() -> None:
    hand = load_dfoci("taxi")
    report = compare_specs(hand, hand)
    assert report.precision_recall("edges") == (1.0, 1.0)
    assert report.precision_recall("closure") == (1.0, 1.0)
