"""largo_learn with a fixed-size, agent-centred input for set-of-atoms keys (no hashing).

Built from the domain signature only (Nick, Dec 14 18:47Z: replace the hashed slots of ego_2m):
  grid 15x15 centred on the agent (the centre cell is the agent), channels
    0            cells off the board
    1            the operator's target P (lifted ?P, or the bound object for No abstraction)
    2..          one per located object type (at(obj, L)); type = object name without _<i>
    then         one per unary predicate over a located type (e.g. chopped(tree)), drawn at
                 that object's cell
  then a one-hot of the held object's kind (holding(obj)): none, P, or one per located type.
  Sensors: neighbor(Dir,X) and agent-at(X) are drawn in the 3x3 ring / centre cell (X's type
  channel, or a "free" channel for an empty cell; wall = channel 0); direction(obj,Dir) has no
  distance, so it is a 9-way multi-hot per kind (?P or type). For No abstraction they repeat
  the grid; they matter for abstractions that keep sensors but not positions. No hashed slots.
No abstraction gets the operator binding (P channel); without it go_to cannot tell which
sticks is the target. Keys that are not sets of atoms (fixed-size tuples) keep the repo encoder.

    EGO_FIXED=1 EPS_END=0.1 uv run python reprel/scripts/ego_fixed_run.py --domain craftworld \
        --learner dqn --dqn-dim 0 ...   (--dqn-dim is set automatically)
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

import reprel.agents.dqn as D
import reprel.scripts.largo_learn as L
from reprel.abstraction.none import NoAbstraction

R = 7
W = 2 * R + 1
LOC = re.compile(r"^l_(\d+)_(\d+)$")
NON_OBJECT = {"agent", "dir", "location", "sensed", "object"}


class Layout:
    """Channel layout from a problem's signature and object types."""

    def __init__(self, problem) -> None:  # noqa: ANN001
        sig = problem.domain.predicates
        s = problem.domain.reset(np.random.default_rng(0))
        self.size = int(problem.domain.size) if hasattr(problem.domain, "size") else 8
        self.types = sorted({t for t in s.types().values() if t not in NON_OBJECT})
        self.flags = sorted(p for p, args in sig.items()
                            if len(args) == 1 and args[0] in self.types and p != "holding")
        self.channels = ["#edge", "?P"] + self.types + [f"{p}" for p in self.flags] + ["free"]
        self.held = ["none", "?P"] + self.types
        self.dirs = ["n", "ne", "e", "se", "s", "sw", "w", "nw", ""]
        self.dir_kinds = ["?P"] + self.types
        self.dim = (W * W * len(self.channels) + len(self.held)
                    + len(self.dir_kinds) * len(self.dirs))

    def kind(self, name: str) -> str:
        return re.sub(r"_\d+$", "", name)

    def encode(self, key, agent: str = "agent"):  # noqa: ANN001, ANN201
        args: tuple = ()
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], frozenset):
            key, args = key  # No abstraction with binding
        cells, ag = {}, None
        for a in key:
            if getattr(a, "pred", None) == "at" and len(a.args) == 2:
                m = LOC.match(str(a.args[1]))
                if m:
                    cells[a.args[0]] = (int(m.group(1)), int(m.group(2)))
        ag = cells.get(agent)
        x = np.zeros(self.dim, dtype=np.float32)
        if ag is None:
            return None
        ch = {c: i for i, c in enumerate(self.channels)}
        plane = W * W

        def put(c: str, cell) -> None:  # noqa: ANN001
            dr, dc = cell[0] - ag[0], cell[1] - ag[1]
            x[ch[c] * plane + (dr + R) * W + (dc + R)] = 1.0
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                if not (0 <= ag[0] + dr < self.size and 0 <= ag[1] + dc < self.size):
                    x[(dr + R) * W + (dc + R)] = 1.0
        targets = {"?P"} | set(args)
        for obj, cell in cells.items():
            if obj == agent:
                continue
            if obj in targets:
                put("?P", cell)
            k = self.kind(obj)
            if k in ch and k != "?P":
                put(k, cell)
        held = "none"
        off = {"n": (-1, 0), "ne": (-1, 1), "e": (0, 1), "se": (1, 1), "s": (1, 0),
               "sw": (1, -1), "w": (0, -1), "nw": (-1, -1)}
        base = W * W * len(self.channels) + len(self.held)
        for a in key:  # sensors: drawn in the 3x3 ring / one-hot, so abstractions that keep
            p = getattr(a, "pred", None)  # sensors without positions lose nothing
            if p == "neighbor" and a.args[0] in off:
                cell = (ag[0] + off[a.args[0]][0], ag[1] + off[a.args[0]][1])
                v = str(a.args[1])
                if v == "cell":
                    put("free", cell)
                elif v != "wall":  # wall: already in channel 0
                    k = "?P" if v in targets else self.kind(v)
                    if k in ch:
                        put(k, cell)
            elif p == "agent-at":
                v = str(a.args[0])
                if v == "cell":
                    put("free", ag)
                else:
                    k = "?P" if v in targets else self.kind(v)
                    if k in ch:
                        put(k, ag)
            elif p == "direction" and a.args[1] in self.dirs:
                o = str(a.args[0])
                k = "?P" if o in targets else self.kind(o)
                if k in self.dir_kinds:
                    x[base + self.dir_kinds.index(k) * len(self.dirs)
                      + self.dirs.index(a.args[1])] = 1.0
        for a in key:
            p = getattr(a, "pred", None)
            if p in self.flags and a.args[0] in cells:
                put(p, cells[a.args[0]])
            elif p == "holding":
                o = a.args[0]
                held = "?P" if o in targets else self.kind(o)
        if held in self.held:
            x[W * W * len(self.channels) + self.held.index(held)] = 1.0
        return x


LAYOUT: Layout | None = None
_orig_encode = D.encode
_orig_make = L.make_instance


def encode(key, dim, coords=False, vocab=None, drop=frozenset(), relative=False, agent="agent"):  # noqa: ANN001, ANN201
    x = LAYOUT.encode(key, agent) if LAYOUT is not None else None
    if x is None:
        return _orig_encode(key, dim, coords, vocab, drop, relative, agent)
    assert dim >= len(x), (dim, len(x))
    if dim > len(x):
        x = np.concatenate([x, np.zeros(dim - len(x), dtype=np.float32)])
    return x


def make_instance(*a, **kw):  # noqa: ANN001, ANN201
    global LAYOUT
    prob = _orig_make(*a, **kw)
    if LAYOUT is None:
        LAYOUT = Layout(prob)
        print(f"ego_fixed layout: channels {LAYOUT.channels}, held {LAYOUT.held}, "
              f"dim {LAYOUT.dim}", flush=True)
    if os.environ.get("EPS_END"):
        import dataclasses

        from reprel.agents.schedules import LinearSchedule
        prob = dataclasses.replace(
            prob, schedule=LinearSchedule(0.75, float(os.environ["EPS_END"]), 2000))
    return prob


_orig_abs = L.abstraction_for


def abstraction_for(condition, problem, kept, features=None):  # noqa: ANN001, ANN201
    if condition == "reprel_none":
        return NoAbstraction(include_binding=True)
    return _orig_abs(condition, problem, kept, features)


D.encode = encode
L.make_instance = make_instance
L.abstraction_for = abstraction_for

if __name__ == "__main__":
    sys.exit(L.main(sys.argv[1:]))
