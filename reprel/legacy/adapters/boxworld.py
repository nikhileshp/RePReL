"""Every legal Box World state with fixed colours, for the simulator check of Experiment 1.

Only for ``BoxWorldConfig(fixed_colours=True, own_first_key=False)``: the chain's colours
are then the same in every episode and a state is fixed by the layout, the progress along
the chain and the agent's cell. The rules follow from ``BoxWorldDomain.reset`` and
``step``:

- the layout: one box per lock (its content on the left, the lock on the right) and the
  free first key, every piece away from every other one by at least one cell in each of
  the 8 directions (``reset`` places them so); the positions never change;
- the progress ``t`` in ``0 .. 2g`` (g locks): ``t = 2i`` with i locks open, the next key
  on the grid (the free first key for i = 0, else the content of lock i - 1, unlocked);
  ``t = 2i + 1``: that key owned. A lock opened consumes the owned key. ``t = 2g``: the
  gem is unlocked on the grid. Owning the gem ends the episode, so no action is taken from
  that state and it is left out;
- the agent is on any cell that no piece still on the grid occupies (moving onto a key
  takes it, onto a lock that the owned key opens opens it; anything else is a bump).

A piece taken off the grid leaves no trace of its cell, so layouts that differ only in such
cells give the same state; each state is given once.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State

from reprel.domains.boxworld import AGENT, COLORS, GEM, SENSOR_DIRS, BoxWorldDomain, loc_name

Cell = tuple[int, int]


class BoxWorldAdapter:
    """Legal states of one Box World configuration with fixed colours."""

    def __init__(self, domain: BoxWorldDomain) -> None:
        cfg = domain.cfg
        if not cfg.fixed_colours or cfg.own_first_key:
            raise ValueError("the enumeration needs fixed_colours=True and own_first_key=False")
        self.domain = domain
        self.size = cfg.size
        g = cfg.goal_length
        colours = COLORS[:g]
        self.keys = [f"key_{c}" for c in colours]
        self.locks = [f"lock_{c}" for c in colours]
        self.contents = [*self.keys[1:], GEM]
        n = self.size
        objects = {Obj(AGENT, "agent"), Obj(GEM, "key")}
        objects |= {Obj(d, "dir") for d in SENSOR_DIRS}
        objects |= {Obj("wall", "sensed"), Obj("cell", "sensed")}
        objects |= {Obj(loc_name((r, c)), "location") for r in range(n) for c in range(n)}
        objects |= {Obj(c, "sensed") for c in COLORS}
        objects |= {Obj(k, "key") for k in self.keys} | {Obj(lk, "lock") for lk in self.locks}
        self.objects = frozenset(objects)
        fixed: set[Atom] = set()
        for k, lk, col in zip(self.keys, self.locks, colours, strict=True):
            fixed |= {Atom("color", (k, col)), Atom("color", (lk, col))}
        fixed |= {Atom("inside", (lk, c)) for lk, c in zip(self.locks, self.contents, strict=True)}
        self.fixed = frozenset(fixed)

    def layouts(self) -> Iterator[tuple[list[tuple[Cell, Cell]], Cell]]:
        """Every layout: the boxes (content cell, lock cell) in lock order, the free key."""
        n = self.size
        boxes = [((r, c), (r, c + 1)) for r in range(n) for c in range(n - 1)]
        cells = [(r, c) for r in range(n) for c in range(n)]

        def margin(piece: tuple[Cell, ...]) -> set[Cell]:
            return {(r + dr, c + dc) for r, c in piece for dr in (-1, 0, 1) for dc in (-1, 0, 1)}

        for chosen in product(boxes, repeat=len(self.locks)):
            near: set[Cell] = set()
            ok = True
            for box in chosen:
                if near & set(box):
                    ok = False
                    break
                near |= margin(box)
            if not ok:
                continue
            for key in cells:
                if key not in near:
                    yield list(chosen), key

    def enumerate_states(self) -> Iterator[State]:
        """Every legal state, each once."""
        g = len(self.locks)
        n = self.size
        # (progress, the "at" atoms of the pieces on the grid) already given.
        done: set[tuple[int, frozenset[Atom]]] = set()
        for boxes, key_cell in self.layouts():
            for t in range(2 * g + 1):
                opened = t // 2
                owned = t % 2 == 1
                atoms = set(self.fixed)
                pieces: set[Cell] = set()
                for j, ((content_cell, lock_cell), lk, content) in enumerate(
                    zip(boxes, self.locks, self.contents, strict=True)
                ):
                    if j >= opened:
                        atoms |= {Atom("at", (lk, loc_name(lock_cell))),
                                  Atom("at", (content, loc_name(content_cell))),
                                  Atom("locked", (content,))}  # fmt: skip
                        pieces |= {lock_cell, content_cell}
                    else:
                        atoms.add(Atom("open", (lk,)))
                        if j == opened - 1:
                            # The content of the last lock opened: on the grid or owned.
                            if owned:
                                atoms.add(Atom("own", (content,)))
                            else:
                                atoms.add(Atom("at", (content, loc_name(content_cell))))
                                pieces.add(content_cell)
                if opened == 0:
                    first = self.keys[0]
                    if owned:
                        atoms.add(Atom("own", (first,)))
                    else:
                        atoms.add(Atom("at", (first, loc_name(key_cell))))
                        pieces.add(key_cell)
                placed = (t, frozenset(a for a in atoms if a.pred == "at"))
                if placed in done:
                    continue
                done.add(placed)
                for r, c in product(range(n), range(n)):
                    if (r, c) in pieces:
                        continue
                    here = loc_name((r, c))
                    base = State(frozenset(atoms | {Atom("at", (AGENT, here))}), self.objects)
                    yield base.with_atoms(add=self.domain._sensors(base, here, n))
