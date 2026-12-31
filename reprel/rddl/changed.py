"""Changed versions of the grid domains: the same objects, facts and operators, other rules or rewards.

    python -m reprel.rddl.changed screen dungeon attack_enemy   # does the optimal policy change?

``use(name)`` switches the simulators of this process to a change; ``use(None)`` switches back.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State

from . import grid_domains as gd
from . import grid_sim as gs
from .grid_sim import Act

MORE = -1.0  # what a more expensive action costs on top of the step


def costs(names: tuple[str, ...]) -> Callable:
    def reward(self, a: Act) -> float:  # noqa: ANN001, ARG001
        return gs.STEP_REWARD + MORE * (a.name in names)
    return reward


def shield_broken(self, s: State) -> list[tuple[Act, State]]:  # noqa: ANN001
    """``defend`` no longer blocks: it has the effect that a move against a wall would have."""
    out = OLD["dungeon"].successors(self, s)
    angry = [a.args[0] for a in s.atoms_with("agitated")]
    at = self.positions(s)
    me = at[gd.AGENT]
    hurt = sum(self.damage[e] for e in angry
               if abs(at[e][0] - me[0]) + abs(at[e][1] - me[1]) == 1)
    if not hurt:
        return out
    hp = next(int(a.args[1][2:]) for a in s.atoms_with("hp") if a.args[0] == gd.AGENT)
    act, t = out[-1]
    assert act.name == "defend"
    return [*out[:-1], (act, t.with_atoms(add=[Atom("hp", (gd.AGENT, f"hp{max(hp - hurt, 0)}"))],
                                          remove=[Atom("hp", (gd.AGENT, f"hp{hp}"))]))]


def right_turns_only(self, s: State) -> list[tuple[Act, State]]:  # noqa: ANN001
    return [(a, t) for a, t in OLD["minigrid"].successors(self, s) if a.way != "left"]


def swapped_tools(self, s: State) -> list[tuple[Act, State]]:  # noqa: ANN001
    """The axe breaks rocks and the hammer fells trees; building and baking are as before."""
    at, kind = self.positions(s), self.kind
    me = at.pop(gd.AGENT)
    held = next((a.args[0] for a in s.atoms_with("holding")), None)
    at.pop(held, None)
    on = {c: x for x, c in at.items()}
    tool = kind[held] if held else None
    # moves onto trees and rocks are made here, every other action as in the original
    out = [(a, t) for a, t in OLD["craftworld"].successors(self, s) if a.name != "move" or kind.get(
        on.get(gs.cell(a.args[0]))) not in ("tree", "rock") or s.holds(
        Atom("chopped", (on[gs.cell(a.args[0])],)))]
    for d, c in self.around(me):
        x = on.get(c)
        k = kind[x] if x else None
        if not ((k == "tree" and tool == "hammer" and not s.holds(Atom("chopped", (x,))))
                or (k == "rock" and tool == "axe")):
            continue
        add = [gs._at(gd.AGENT, c), gs._at(held, c)]
        remove = [gs._at(gd.AGENT, me), gs._at(held, me)]
        if k == "tree":
            add.append(Atom("chopped", (x,)))
        else:
            remove.append(gs._at(x, c))
        out.append((Act("move", (gs.loc(c),), d), s.with_atoms(add=add, remove=remove)))
    return out


def swapped_gold(self, s: State) -> list[tuple[Act, State]]:  # noqa: ANN001
    """The bomb destroys gold in the cell and the laser leaves it."""
    gold = next((a.args[1] for a in s.atoms_with("at") if a.args[0] == gd.gold.GOLD), None)
    out = []
    for a, t in OLD["goldminer"].successors(self, s):
        if gold and a.args and a.args[0] == gold:
            there = Atom("at", (gd.gold.GOLD, gold))
            if a.name == "fire":
                if not (s.holds(Atom("soft_rock", (gold,))) or s.holds(Atom("hard_rock", (gold,)))):
                    continue  # nothing to shoot at
                t = t.with_atoms(add=[there])
            elif a.name == "detonate":
                t = t.with_atoms(remove=[there])
        out.append((a, t))
    return out


OLD = {n: type("Old", (gs.SIMS[n],), {}) for n in ("dungeon", "minigrid", "craftworld",
                                                            "goldminer")}
for _c in OLD.values():  # copies of the methods, so that a change can't call itself
    _c.successors = _c.__mro__[1].successors

# name -> (domain, what changes, replaced methods of the simulator)
CHANGES: dict[str, tuple[str, str, dict[str, Callable]]] = {
    "shield": ("dungeon", "defend no longer blocks a strike", {"successors": shield_broken}),
    "defend cost": ("dungeon", "defend costs 1 more", {"reward": costs(("defend",))}),
    "attack cost": ("dungeon", "attack costs 1 more", {"reward": costs(("attack",))}),
    "fire cost": ("goldminer", "a shot of the laser costs 1 more", {"reward": costs(("fire",))}),
    "bomb cost": ("goldminer", "a bomb costs 1 more", {"reward": costs(("detonate",))}),
    "right turns": ("minigrid", "the agent can only turn right", {"successors": right_turns_only}),
    "turn cost": ("minigrid", "a turn costs 1 more", {"reward": costs(("turn",))}),
    "swapped tools": ("craftworld", "the axe breaks rocks and the hammer fells trees",
                      {"successors": swapped_tools}),
    "swapped gold": ("goldminer", "the bomb destroys gold and the laser does not",
                     {"successors": swapped_gold}),
    "drop cost": ("craftworld", "putting an object down costs 1 more", {"reward": costs(("drop",))}),
}


def use(name: str | None) -> None:
    for d, saved in _SAVED.items():
        for k, f in saved.items():
            setattr(gs.SIMS[d], k, f)
    if name:
        d, _, methods = CHANGES[name]
        for k, f in methods.items():
            setattr(gs.SIMS[d], k, f)


_SAVED = {d: {"successors": gs.SIMS[d].successors, "reward": gs.SIMS[d].reward}
          for d in ("dungeon", "goldminer", "minigrid", "craftworld")}


def screen(dom: str, op: str, episodes: int = 400, limit: int = 100) -> dict[str, dict]:
    """For every change of ``dom``, on the training maps: the share of states in which none of the
    actions that were optimal still is, and the success from the operator's starts of the old
    optimal policy (ties at random) and of the new one."""
    def best(name: str | None) -> tuple[gd.Env, dict]:
        use(name)
        env = gd.Env(gd.grid(dom), op, gd.grid(dom).instances(op, "train"))
        env.explore()
        q, out, at = gd.solve(env), {}, 0
        for m in range(len(env.members)):
            n = len(env.rows(m))
            if n:
                top = q[at:at + n]
                out[env.members[m]] = {str(a) for (a, _, _), x in zip(env.rows(m), top, strict=True)
                                       if x >= top.max() - 1e-6}
            at += n
        use(None)
        return env, out

    def success(env: gd.Env, policy: dict) -> float:
        rng, won = np.random.default_rng(0), 0
        for m in rng.choice(env.starts, episodes).tolist():
            for _ in range(limit):
                rows = env.rows(m)
                ok = [j for a, j, _ in rows if str(a) in policy.get(env.members[m], ())]
                if not ok:
                    break
                m = ok[rng.integers(len(ok))]
                if m < 0:
                    won += m == gd.SUCCESS
                    break
        return won / episodes

    (_, old), res = best(None), {}
    for name, (d, _, _) in CHANGES.items():
        if d == dom:
            env, new = best(name)
            both = [m for m in new if m in old]
            res[name] = {"states": len(both),
                         "flipped": round(float(np.mean([not old[m] & new[m] for m in both])), 3),
                         "old policy": success(env, old), "best policy": success(env, new)}
    return res


if __name__ == "__main__":
    for _k, _v in screen(sys.argv[2], sys.argv[3]).items():
        print(sys.argv[2], sys.argv[3], _k, _v)
