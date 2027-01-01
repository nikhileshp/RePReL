"""The sampled training data of Taxi and Box World (reprel.rddl.same_sampled)."""

from types import SimpleNamespace

from reprel.rddl import same_sampled as ss
from reprel.rddl import sampled_q as sq


def learner(data: dict, legal: dict) -> sq.Learner:
    out = sq.Learner()
    out.data["o(p)"] = data
    out.legal.update(legal)
    return out


def test_kept_needs_every_action_and_a_path_to_the_end() -> None:
    chain = {(i, "go"): (i + 1, -0.1, False) for i in range(6)} | {(6, "go"): (7, 10.9, True)}
    legal = {i: ("go",) for i in range(8)}
    assert ss.kept(learner(chain, legal), "o(p)") == list(range(7))
    # an untried action in state 5 removes it and the states that reach it within 3 steps
    assert ss.kept(learner(chain, legal | {5: ("go", "stay")}), "o(p)") == [0, 1, 6]
    # a failure is no path to the end
    assert ss.kept(learner(chain | {(6, "go"): (7, -11.1, True)}, legal), "o(p)") == []


def test_a_failed_operator_ends_the_episode() -> None:
    """Two states; "bad" leaves the precondition, and the task goes on from there."""
    op = SimpleNamespace(is_terminated=lambda s, signature: s == "end",  # noqa: ARG005
                         precondition_holds=lambda s, signature: s == "a")  # noqa: ARG005
    model = SimpleNamespace(states=["a", "b", "end"], moves=[
        [("bad", 1, -0.1, False)], [("go", 2, -0.1, True)], []])
    for stop, second in ((True, False), (False, True)):
        dom = sq.Domain([0], lambda s: None if s == "end" else "o(p)", {"o(p)": op}, None, 10)
        got = sq.collect(model, 20, 0, checkpoints=1, domain=dom, log=lambda s: None,
                         reset_on_failure=stop)[0]
        assert ((1, "go") in got.data["o(p)"]) == second
