"""One feature language for the LLM, D2L and GRL on the grid domains, with distances as in GRL.

Facts: the domain's predicates, a cell's neighbor in each direction (``to-<d>``) and one relation
``step`` without a direction, along which distances are counted. No walls are crossed in either
version:

  through   step(l, m) = m is next to l and no wall lies between them
  around    also: l can be entered now, or the agent is on it. So only cells on the way have to be
            free; a target inside a rock is reachable once a free cell next to it is.

Taxi with fuel has one more fact, ``enough``: whether the fuel covers the steps from X to Y plus
those from Y to Z. Without it no method could relate the fuel to a distance.

Row and column numbers are not facts, and neither is DLPlan's ``r_til_c``, whose counts give the
agent's row and column.
"""

from __future__ import annotations

import numpy as np

from reprel.core.state import State

from . import grid_domains as gd
from . import grid_methods as gm
from . import taxifuel_model as tf

VERSIONS = ("through", "around")
FAR = 30_000  # an infinite distance, so that values fit in 16 bits


def walls(dom: str, s: State) -> tuple[set, set]:
    """(cells that are walls, (cell, direction) pairs with a wall in between)."""
    cells, sides = set(), set()
    for a in s.atoms_with("wall"):
        if dom == "minigrid":
            cells.add(gd.cell(a.args[0]))
        else:
            sides.add((gd.cell(a.args[0]), a.args[1]))
    return cells, sides


def neighbors(dom: gd.Grid, s: State) -> list[tuple[str, tuple, tuple]]:
    """(direction, l, m) for every pair of neighboring cells with no wall on or between them."""
    solid, sides = walls(dom.name, s)
    cells = {gd.cell(x) for x in s.objects_of_type("location")} - solid
    if dom.name == "dungeon":  # the door fills a gap in the wall: the agent faces it to unlock it
        door = gd.where(s)["door"]
        sides = {(c, d) for c, d in sides
                 if (c[0] + dom.moves[d][0], c[1] + dom.moves[d][1]) != door}
    return [(d, c, (c[0] + u, c[1] + v)) for c in sorted(cells) for d, (u, v) in dom.moves.items()
            if (c[0] + u, c[1] + v) in cells and (c, d) not in sides]


def blocked(dom: str, s: State) -> set:
    """Cells that the agent cannot enter now because of something that can change."""
    names = lambda p: {a.args[0] for a in s.atoms_with(p)}  # noqa: E731
    at = gd.where(s)
    at.pop(gd.AGENT)
    if dom == "taxifuel":
        return set()
    if dom == "goldminer":
        return {gd.cell(x) for x in names("soft_rock") | names("hard_rock")}
    if dom == "office":
        return {gd.cell(x) for x in names("plant")}
    if dom == "minigrid":
        return {c for o, c in at.items() if o != "goal" and not (o == "door" and names("open"))}
    if dom == "dungeon":
        return set(at.values())
    kinds = {o.name: o.type for o in s.objects}
    tools, chopped = {kinds[x] for x in names("holding")}, names("chopped")
    return {c for o, c in at.items() if (kinds[o] == "rock" and "hammer" not in tools)
            or (kinds[o] == "tree" and "axe" not in tools and o not in chopped)}


class Facts(gm.Facts):
    def __init__(self, train: gm.Train, version: str) -> None:
        if version not in VERSIONS:
            raise ValueError(version)
        self.version, self._pairs = version, {}
        super().__init__(train)

    def pairs(self, env: gd.Env, i: int) -> list:
        if (id(env), i) not in self._pairs:
            s = env.instances[i].starts[0]
            loc = {gd.cell(x): x for x in s.objects_of_type("location")}
            self._pairs[id(env), i] = [(d, c, loc[c], loc[n]) for d, c, n in neighbors(self.dom, s)]
        return self._pairs[id(env), i]

    def of(self, env: gd.Env, i: int, s: State) -> list:
        out = super().of(env, i, s)
        if self.version == "around":
            shut = blocked(self.dom.name, s) - {gd.where(s)[gd.AGENT]}
            out = out + [("step", (x, y)) for _, c, x, y in self.pairs(env, i) if c not in shut]
        return out

    def static(self, env: gd.Env, i: int) -> list:
        out = [f for f in super().static(env, i) if not f[0].startswith("to-")]
        for d, _, x, y in self.pairs(env, i):
            out.append((f"to-{d}", (x, y)))
            if self.version == "through":
                out.append(("step", (x, y)))
        return out

    def static_arity(self) -> dict:
        out = super().static_arity()
        return {**out, "step": ("location",) * 2} if self.version == "through" else out


class Feature:
    """A DLPlan feature whose infinite distance is ``FAR``."""

    def __init__(self, f) -> None:  # noqa: ANN001
        self.f = f

    def evaluate(self, *a) -> int:  # noqa: ANN002
        return min(int(self.f.evaluate(*a)), FAR)

    def compute_complexity(self) -> int:
        return self.f.compute_complexity()

    def __str__(self) -> str:
        return str(self.f)


class Level:
    """The units of fuel, or of a full tank."""

    def __init__(self, dl: DL, name: str) -> None:
        self.levels, self.name = dl.levels, name

    def evaluate(self, state, *_) -> int:  # noqa: ANN001, ANN002
        return self.levels[state.get_index()][self.name == "n_tank"]

    def compute_complexity(self) -> int:
        return 1

    def __str__(self) -> str:
        return self.name


class Enough:
    """Whether the fuel is at least the sum of one or two distances, the second from where the first
    ends. As large as a distance over the same sets."""

    HEAD, START = "b_enough(", "n_concept_distance("

    def __init__(self, dl: DL, legs: list) -> None:
        self.levels, self.legs = dl.levels, legs

    def evaluate(self, state, *cache) -> int:  # noqa: ANN001, ANN002
        n = [int(f.evaluate(state, *cache)) for f in self.legs]
        return int(max(n) < FAR and self.levels[state.get_index()][0] >= sum(n))

    def compute_complexity(self) -> int:
        n = [f.compute_complexity() for f in self.legs]
        return sum(n) if len(n) == 1 else sum(n) - 2 - _size(self.legs[0], 1)

    def __str__(self) -> str:
        return self.HEAD + ";".join(map(str, self.legs)) + ")"

    @staticmethod
    def parse(dl: DL, name: str) -> Enough:
        legs = name[len(Enough.HEAD):-1].split(";")
        return Enough(dl, [dl.factory0.parse_numerical(x) for x in legs])


def ends(distance: str) -> tuple[str, str]:
    """The two sets of a distance feature's name."""
    a, b = distance[len(Enough.START):-1].split(",r_primitive(step,0,1),")
    return a, b


def _size(distance: object, k: int) -> int:
    """How many set and role constructors the k-th set has."""
    return ends(str(distance))[k].count("(")


class DL(gm.DL):
    """``grid_methods.DL`` on these facts, with ``Dist[c1; step; c2]``."""

    def __init__(self, train: gm.Train, version: str) -> None:
        facts = gm.Facts
        gm.Facts = lambda t: getattr(t.env, "Facts", Facts)(t, version)  # type: ignore[assignment,misc]
        try:
            super().__init__(train)
        finally:
            gm.Facts = facts  # type: ignore[misc]
        self.factory0 = self.factory
        self.fuel, self.levels = train.env.dom.name == "taxifuel", {}

    def state(self, env: gd.Env, i: int, s: State):  # noqa: ANN201
        out = super().state(env, i, s)
        if self.fuel:
            self.levels[out.get_index()] = tf.level(s, "fuel"), tf.level(s, "tank")
        return out

    def more(self, features: list, k: int) -> list:
        """The fuel features of size <= k over the sets of the distance features."""
        far = [f for f in features if str(f).startswith(Enough.START)]
        start: dict = {}
        for f in far:
            start.setdefault(ends(str(f))[0], []).append(f)
        out = [Enough(self, [f]) for f in far] + [
            Enough(self, [f, g]) for f in far for g in start.get(ends(str(f))[1], ())
            if ends(str(g))[1] != ends(str(f))[1]]
        return [Level(self, "n_fuel"), Level(self, "n_tank"),
                *(f for f in out if f.compute_complexity() <= k)]

    def generate(self, train: gm.Train, k: int, sample: int = gm.SAMPLE, limit: int = 2_000_000,
                 seconds: int = 7200) -> list:
        """Every feature of size <= k; an error if the generator stopped before the end."""
        import time

        import dlplan.generator as dg

        pick = np.arange(train.n)
        if train.n > sample:
            pick = np.sort(np.random.default_rng(0).choice(train.n, sample, replace=False))
        states = [self.state(train.env, *train.env.members[m]) for m in pick]
        t0 = time.time()
        got = dg.generate_features(
            self.factory, states, concept_complexity_limit=k, role_complexity_limit=k,
            boolean_complexity_limit=k, count_numerical_complexity_limit=k,
            distance_numerical_complexity_limit=k, time_limit=seconds, feature_limit=limit,
            generate_til_c_role=False, generate_transitive_closure_role=False,
            generate_transitive_reflexive_closure_role=False)
        if sum(map(len, got)) >= limit or time.time() - t0 >= seconds:
            raise RuntimeError(f"the features of size <= {k} are not complete")
        bools, nums, _, _ = got
        keep = [f for f in [*bools, *nums] if "distance" not in str(f)
                or "_distance(" in str(f) and ",r_primitive(step,0,1)," in str(f)]
        keep += self.more(keep, k) if self.fuel else []
        return [Feature(f) for f in sorted(keep, key=lambda f: (f.compute_complexity(), str(f)))]
