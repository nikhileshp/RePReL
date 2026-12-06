"""Tests of the certificate hook: ground id, return-to-go, ended and truncated flags."""

from __future__ import annotations

import numpy as np

from reprel.data_driven.rows import CONTINUES
from reprel.dynabs.loop import collect
from reprel.dynabs.model import ModelSet
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.rows import CertHook, CertRows, ground_digest
from reprel.dynabs.settings import Settings
from tests.dynabs_helpers import LOCKED, ON, switches_nodes, switches_problem


def collected() -> tuple[CertRows, dict[str, np.ndarray], float]:
    """The rows of one short training run on Switches, with the learner's discount."""
    problem = switches_problem()
    model = ModelSet({"turn_on": start_dbn(switches_nodes(), [ON, LOCKED])})
    hook, _ = collect(problem, model, Settings(steps_per_round=2000), [5, 0])
    assert isinstance(hook, CertHook)
    table = hook.tables["turn_on"]
    assert isinstance(table, CertRows)
    return table, table.arrays(), problem.gamma


def test_rows_carry_the_certificate_columns() -> None:
    table, arrays, _ = collected()
    n = len(table)
    for name in ("hidden", "ground", "ended", "truncated", "g", "to_go"):
        assert len(arrays[name]) == n
    # Every row belongs to a closed run.
    assert (arrays["to_go"] >= 1).all()
    # A row that ends the subtask is the last of its run and is not truncated.
    ended = arrays["ended"]
    assert ended.any() and (arrays["to_go"][ended] == 1).all()
    assert not arrays["truncated"][ended].any()
    continues = table.endings[CONTINUES]
    assert ((arrays["done"] != continues) == ended).all()


def test_return_to_go_is_the_discounted_sum_of_the_run() -> None:
    table, arrays, gamma = collected()
    reward_of = {code: value for value, code in table.rewards.items()}
    rewards = np.array([reward_of[c] for c in arrays["reward"].tolist()])
    g, to_go = arrays["g"], arrays["to_go"]
    last = to_go == 1
    assert np.allclose(g[last], rewards[last])
    # Inside a run the next row follows directly: G = r + gamma * G of the next row.
    inside = np.flatnonzero(~last)
    assert len(inside) > 0 and (to_go[inside + 1] == to_go[inside] - 1).all()
    assert np.allclose(g[inside], rewards[inside] + gamma * g[inside + 1])
    # A run is truncated as a whole or not at all.
    assert (arrays["truncated"][inside] == arrays["truncated"][inside + 1]).all()


def test_the_step_limit_truncates_a_run_without_ending_the_subtask() -> None:
    table, arrays, _ = collected()
    truncated, last = arrays["truncated"], arrays["to_go"] == 1
    # Switches episodes stop at the domain's step limit: some runs are cut there.
    assert truncated.any()
    # The last row of a truncated run does not end the subtask: the limit is the
    # executor's, and the row's reward and ending do not depend on the step counter.
    assert (arrays["done"][truncated & last] == table.endings[CONTINUES]).all()


def test_ground_id_names_the_full_ground_state() -> None:
    table, arrays, _ = collected()
    assert len(set(table.ground_ids)) == len(table.ground_ids)
    assert all(len(d) == 16 for d in table.ground_ids)
    # Deterministic domain: the same ground state and action give the same row outcome.
    seen: dict[tuple[int, int], tuple[int, int, int]] = {}
    rows = zip(arrays["ground"], arrays["action"], arrays["next"], arrays["reward"],
               arrays["done"], strict=True)  # fmt: skip
    for ground, action, nxt, reward, done in rows:
        outcome = (int(nxt), int(reward), int(done))
        assert seen.setdefault((int(ground), int(action)), outcome) == outcome
    # The id is a function of the atoms and the arguments only.
    domain = switches_problem().domain
    state = domain.reset(np.random.default_rng(0))
    again = domain.reset(np.random.default_rng(0))
    assert ground_digest(state, ("s1",)) == ground_digest(again, ("s1",))
    assert ground_digest(state, ("s1",)) != ground_digest(state, ("s2",))
