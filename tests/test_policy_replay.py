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
    assert (p["names"][ground], p["acts"][b], known) == ("move(d1,r2)", ("move", "yes"), 1)
    assert p["q"][q] == (None, 2.5)


def test_d2l_actions_list_only_the_features_that_change() -> None:
    psi = ["name", "sign of each change"]
    r = recording({"phi": ["f", "g", "h"], "psi": psi}, ("0", "1", "0"), (
        ("move(d1,r3)", ("move", "0", "-1", "1"), True),
        ("move(d1,r2)", ("move", "0", "0", "0"), True)))
    p = pk.pack(r)
    assert p["acts"] == [("move", "-2", "+3"), ("move",)]


def test_current_domains_have_the_same_methods() -> None:
    for domain in pk.CURRENT:
        assert pk.label(domain, "llm_0")[1:] == ("Ours", "LLM run 1")
        assert pk.label(domain, "d2l")[1:] == ("D2L (greedy)", "")
        note = "tolerance 0" if domain == "taxifuel" else ""
        assert pk.label(domain, "d2l_greedy_slack")[1:] == ("D2L (greedy) with slack", note)
        assert pk.label(domain, "d2l_slack")[1] == "D2L with slack"
        assert pk.label(domain, "around_llm_0")[1:] == ("Ours", "LLM run 1")
        assert pk.label(domain, "none")[1:] == ("No abstraction", "")


def test_provisional_and_old_are_named() -> None:
    assert pk.label("office", "d2l_slack")[2] == "provisional"
    assert pk.label("minigrid", "d2l_slack")[2] == ""
    assert set(pk.OLD) == set(pk.OLDER)


def test_older_domains_leave_out_fixed_rules_and_expert() -> None:
    assert pk.label("hanoi", "haiku_0")[1:] == ("Ours", "LLM run 1")
    assert pk.label("hanoi", "d2l_maxsat_k9")[1:] == ("D2L MaxSAT", "K = 9")
    assert pk.label("hanoi", "d2l_maxsat_k5") is None
    assert pk.label("hanoi", "expert") is None
    assert pk.label("logistics", "rules") is None
    assert pk.label("logistics", "flat")[1:] == ("No abstraction", "without operators")
