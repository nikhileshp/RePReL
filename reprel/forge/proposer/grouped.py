"""Grouped other-object input for the proposer (Taxi).

The name-free columns at(Q,Location) and dest(Q,Location) are separate sorted multisets, so
the proposer cannot tell which other passenger has which destination (one could not say
whether a passenger on the taxi's cell is already delivered). This module adds one input
that keeps the atoms of the same other object together:

  others(Q): sorted multiset of (cell, destination, delivered) per other passenger that is
             not in the taxi.

It is still name-free and lifted (one entry per other object), so it means the same for any
number of passengers. Import ``patch()`` before calling propose.py functions.
"""

from __future__ import annotations

import propose
from reprel.largo.table import Column

NAME = "others(Q): at(Q,Location), dest(Q,Location), delivered(Q)"


def _others(state, binding):  # noqa: ANN001, ANN202
    p = binding.get("P")
    at, dest, inn, deliv = {}, {}, set(), set()
    for a in state.atoms:
        s = str(a)
        pred, args = s[:s.index("(")], s[s.index("(") + 1:-1].split(",")
        if pred == "at" and args[0] != "taxi":
            at[args[0]] = args[1]
        elif pred == "dest":
            dest[args[0]] = args[1]
        elif pred == "in":
            inn.add(args[0])
        elif pred == "delivered":
            deliv.add(args[0])
    out = []
    for q, loc in at.items():
        if q == p or q in inn:
            continue
        out.append((loc, dest.get(q), q in deliv))
    return tuple(sorted(out))


def patch() -> None:
    orig = propose.base_columns

    def base_columns(problem, op):  # noqa: ANN001, ANN202
        cols = orig(problem, op)
        if problem.domain.name == "taxi" if hasattr(problem.domain, "name") else True:
            cols[NAME] = Column(NAME, _others, other=True)
        return cols

    propose.base_columns = base_columns
