"""Local-observation check for invented variables (Nick, Dec 14 14:45Z).

A proposed variable is a local observation when its value is a function of what the agent
can see: its own cell and the 8 cells around it. Such a variable is exempt from the
next-value check in step 2, the same way the domain's sensors (neighbor(Dir,Sensed)) are.
Every other invented variable must have a predictable next value.

Window signature of a state (data check, no code inspection):
  - the agent's non-location atoms (sensors such as neighbor(n,wall), agent-at(cell));
  - for every object within Chebyshev distance 1 of the agent: its offset, its type, its
    role in the operator binding (if any), and its atoms that name no location
    (locked(X), delivered(X), color(X,c), inside(X,Y) ...);
  - location atoms of the window cells (e.g. Taxi's wall(l,dir)), as offsets.
A variable is local when no two logged states (current and next states pooled) have the
same window signature and different values of the variable.
"""

from __future__ import annotations

import re

AGENTS = ("agent", "taxi")
LOC = re.compile(r"^l_(-?\d+)_(-?\d+)$")


def _xy(name: str):  # noqa: ANN202
    m = LOC.match(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def window(state, binding) -> tuple:  # noqa: ANN001
    roles = {o: r for r, o in binding.items()}
    pos = {}
    for a in state.atoms_with("at"):
        xy = _xy(a.args[1]) if len(a.args) == 2 else None
        if xy is not None:
            pos[a.args[0]] = xy
    me = next((n for n in AGENTS if n in pos), None)
    if me is None:
        return ("no-agent",)
    ax, ay = pos[me]
    near = {o: (x - ax, y - ay) for o, (x, y) in pos.items()
            if o != me and max(abs(x - ax), abs(y - ay)) <= 1}
    sig = []
    for a in state.atoms:
        locs = [_xy(x) for x in a.args]
        if a.pred == "at":
            continue
        if any(l is not None for l in locs):  # location atoms: keep those in the window
            offs = [None if l is None else (l[0] - ax, l[1] - ay) for l in locs]
            if all(o is None or max(abs(o[0]), abs(o[1])) <= 1 for o in offs):
                sig.append((a.pred, tuple(o if o is not None else x
                                          for o, x in zip(offs, a.args))))
            continue
        phys = [x for x in a.args if x in pos or x == me]  # objects with a position
        if all(x in near or x == me for x in phys):
            # sensors (no physical object), the agent's own atoms, atoms of window objects
            sig.append((a.pred, tuple(
                ("obj", near.get(x, (0, 0)), state.type_of(x), roles.get(x))
                if x in phys else x for x in a.args)))
    sig += [("obj", d, state.type_of(o), roles.get(o)) for o, d in near.items()]
    return tuple(sorted(map(repr, sig)))


def local_variables(cols, states, bindings, names) -> dict:  # noqa: ANN001
    """For each name in names: {'local': bool, 'windows': n, 'conflicts': k}."""
    out = {}
    sigs = [window(s, b) for s, b in zip(states, bindings)]
    for n in names:
        c = cols[n]
        seen, bad = {}, 0
        for s, b, w in zip(states, bindings, sigs):
            try:
                v = repr(c.fn(s, b))
            except Exception:  # noqa: BLE001
                v = "<error>"
            if seen.setdefault(w, v) != v:
                bad += 1
                seen[w] = v
        out[n] = {"local": bad == 0, "windows": len(seen), "conflicts": bad}
    return out
