"""One test per target with unrolling (``rddl.per_target``) on a small made-up operator."""

from itertools import product

from reprel.rddl import abstraction as ab
from reprel.rddl import per_target as pt


def table() -> pt.Table:
    """Reward needs x, x' needs y and the action, y never changes; u and v only need each other,
    z is free. An action "up" applies only where w holds."""
    cols = [ab.Col(n, "state", None) for n in "xyuvzw"] + [ab.Col("name", "action", None)]
    rows = ab.Rows("o", [], [], [], [], [], [])
    now = {n: [] for n in [*"xyuvzw", "name"]}
    nxt = {n: [] for n in "xyuvzw"}
    for i, s in enumerate(product((0, 1), repeat=6)):
        x, y, u, v, z, w = s
        for a in ["stay", *(["up"] if w else [])]:
            new = (y if a == "up" else x, y, v, u, z, w)
            rows.states.append(i)
            rows.bindings.append({})
            rows.actions.append(a)
            rows.reward.append(float(x))
            rows.outcome.append(ab.CONTINUES)
            rows.next_states.append(0)
            for n, c, d in zip("xyuvzw", s, new, strict=True):
                now[n].append(c)
                nxt[n].append(d)
            now["name"].append(a)
    rows.values, rows.next_values = now, nxt
    return pt.Table(rows, cols, by_instance=False)


def test_unrolling_keeps_what_the_reward_needs():
    out = pt.unroll(table(), {"reward": ["u", "z"]}, ["name"], applicable=False)
    assert out["phi"] == ["x", "y"]
    assert out["edges"]["reward"]["parents"] == ["name", "x"]
    assert set(out["edges"]["x'"]["parents"]) == {"name", "x", "y"}


def test_applicable_actions_add_their_precondition():
    out = pt.unroll(table(), {}, ["name"], applicable=True)
    assert out["phi"] == ["x", "y", "w"]
    assert out["edges"][pt.CAN]["parents"] == ["w"]


def test_subsets_find_predicates_that_only_need_each_other():
    t = table()
    t.applicable(["name"])
    assert pt.exact(t, list("xyuvw"), ["name"], True) == 0
    assert pt.smallest(t, list("xyuvw"), ["name"], True) == [["x", "y", "w"]]


def test_whole_set_test_keeps_predicates_that_only_need_each_other():
    """If nothing else is missing, the current test never lets u and v go: each predicts the other.
    (While something is missing it can remove them, since no more transitions fail without them.)"""
    t = table()
    cols = [ab.Col(n, k, None) for n, k in t.kind.items()]
    phi, _, _ = ab.refine(t.rows, cols, list("xyuvw"), ["name"], log=lambda s: None)
    assert set(phi) == {"x", "y", "u", "v", "w"}
