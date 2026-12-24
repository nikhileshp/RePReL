"""The packed recording says the same as the recorded episode."""

from reprel.viz import pack as pk
from reprel.viz import record as rc


def recording(features: dict, abstract: tuple, actions: tuple) -> rc.Recording:
    d = rc.Decision("move_disk(d1,r2)", "disks", ("on-rod(d1,r1)", "smaller(d1,d2)"), abstract,
                    True, actions)
    e = rc.Episode("zero", 0, 3, 1, [(d, 1, [None, 2.5])], "done",
                   ("on-rod(d1,r2)", "smaller(d1,d2)"))
    return rc.Recording("hanoi", "move_disk, disks6", "rules", {"move_disk": features},
                        {"zero": {0: 1.0}}, [e, e], maps={"disks": {"cells": [], "types": {}}})


def test_values_are_kept_once_and_found_again() -> None:
    r = recording({"phi": ["f"], "psi": ["name", "g"]}, ("yes",), (
        ("move(d1,r3)", ("move", "no"), False), ("move(d1,r2)", ("move", "yes"), True)))
    p = pk.pack(r)
    assert len(p["decisions"]) == len(p["q"]) == 1
    (_mode, _seed, start, fewest, end, last, steps), _ = p["episodes"]
    assert (start, fewest, end, [p["atoms"][i] for i in last]) == (3, 1, "done", ["on-rod(d1,r2)"])
    decision, action, q = steps[0]
    op, layout, atoms, x, seen, actions = p["decisions"][decision]
    assert (op, x, seen) == ("move_disk(d1,r2)", ("yes",), 1)
    assert [p["atoms"][i] for i in atoms] == ["on-rod(d1,r1)"]
    assert p["maps"][layout]["static"] == ["smaller(d1,d2)"]
    ground, b, known = actions[action]
    assert (ground, p["acts"][b], known) == ("move(d1,r2)", ("move", "yes"), 1)
    assert p["q"][q] == (None, 2.5)


def test_d2l_actions_list_only_the_features_that_change() -> None:
    psi = ["name", "sign of each change"]
    r = recording({"phi": ["f", "g", "h"], "psi": psi}, ("0", "1", "0"), (
        ("move(d1,r3)", ("move", "0", "-1", "1"), True),
        ("move(d1,r2)", ("move", "0", "0", "0"), True)))
    p = pk.pack(r)
    assert p["acts"] == [("move", "-2", "+3"), ("move",)]


def test_every_domain_has_the_same_methods() -> None:
    assert pk.label("minigrid", "haiku_0")[1:] == ("Ours", "proposal run 1")
    assert pk.label("taxi", "maxsat_qual / operators")[1:] == ("D2L MaxSAT", "K = 12")
    assert pk.label("hanoi", "d2l_maxsat_k9")[1:] == ("D2L MaxSAT", "K = 9")
    assert pk.label("hanoi", "d2l_maxsat_k5") is None
    assert pk.label("hanoi", "expert") is None
    assert pk.label("office", "rules") is None
    assert pk.label("boxworld", "none / no operators")[2] == "without operators"
    assert pk.label("office", "flat")[1:] == ("No abstraction", "without operators")
