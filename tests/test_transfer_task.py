"""The task that no method trains on."""

import random

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_task as gt
from reprel.rddl import transfer_task as tt


def test_make_bread_takes_the_axe_to_the_wheat():
    task = tt.Bread("8x8 bread")
    assert len(task.layouts) == 8
    rng, solved = random.Random(0), 0
    for k, layout in enumerate(task.layouts):
        node = task.enter(k, rng.choice(layout))
        ops = []
        while node not in (gt.DONE, gt.FAILED):
            op, m = node
            env = task.envs[op]
            ops.append(env.instances[env.members[m][0]].op.args)
            found = gd.shortest(env, m)
            if found is None:
                break
            end = found[1]
            node = task.enter(k, end)
        if node == gt.DONE:
            solved += 1
            assert ops[0] == ("axe_1",) and ops[1][0].startswith("wheat")
            assert any(True for _ in end.atoms_with("baked"))
            assert not any(True for _ in end.atoms_with("built"))
    assert solved >= 6


def test_unlock_pickup_puts_the_key_down_and_takes_the_target():
    for name in tt.OBJECTS:
        task = tt.Pickup(name)
        assert len(task.layouts) == 8
        rng = random.Random(0)
        for k, layout in enumerate(task.layouts):
            node, ops = task.enter(k, rng.choice(layout)), []
            while node not in (gt.DONE, gt.FAILED):
                op, m = node
                env = task.envs[op]
                ops.append(op)
                end = gd.shortest(env, m)[1]
                node = task.enter(k, end)
            assert node == gt.DONE and ops == ["pickup", "unlock", "drop", "pickup"]
            taken = next(a.args[0] for a in end.atoms_with("carrying"))
            assert task.target[tt.fixed(end)].args == (taken,)
