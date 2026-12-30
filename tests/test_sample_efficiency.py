"""One log for all operators, and the states it keeps."""

import re

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_sampled as gs
from reprel.rddl import sample_efficiency as se


def by_state(env, seen):
    return {(env.members[m][1], r): j if j < 0 else env.members[j][1] for (m, r), j in seen.items()}


def test_shared_log_equals_the_log_of_each_operator():
    task, seen, starts = se.collect("goldminer", 3000, 0)
    assert sum(len(x) for x in seen.values()) > 0
    for op in task.ops:
        env, old, old_starts = gs.collect("goldminer", op, 3000, 0, lambda _: None)
        assert by_state(task.envs[op], seen[op]) == by_state(env, old)
        assert ([task.envs[op].members[m] for m in starts[op]]
                == [env.members[m] for m in old_starts])


def test_craftworld_keeps_every_map_of_both_operators():
    maps = {i.starts for i in se.training_maps("craftworld")}
    for op in ("pick", "go_to"):
        assert {i.starts for i in gd.resets("craftworld", op)} <= maps
    task = se.gt.Task("craftworld", "train", se.training_maps("craftworld"))
    keys = {re.match(r".*_s\d+", i.key).group() for i in se.training_maps("craftworld")}
    assert len(task.layouts) == len(keys) == len(maps)


def test_rule_is_relaxed_only_when_too_few_states_are_left():
    task, seen, _ = se.collect("goldminer", 20_000, 0)
    for op in task.ops:
        env = task.envs[op]
        sizes = [len(gs.trusted(seen[op], lambda m, e=env: len(e.rows(m)), n)) for n in range(4)]
        assert sizes == sorted(sizes, reverse=True)
        keep, near = se.kept(env, seen[op])
        assert len(keep) == sizes[near]
        assert near == 3 or sizes[near + 1] < se.FEWEST


def test_budgets_share_no_seed():
    seeds = [se.seed_of(b, r) for b in se.BUDGETS for r in range(se.RUNS)]
    assert len(set(seeds)) == len(seeds)
