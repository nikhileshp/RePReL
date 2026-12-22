"""Failure analysis of strict zero-shot Taxi (failure_core): Ours and D-FOCI, whose policies
have no tied moves.

    uv run python -m reprel.rddl.taxi_failures   # -> results/rddl_taxi/failure_analysis.{json,md}
"""

from __future__ import annotations

import json

from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .failure_core import Domain, Side, analyse, markdown
from .taxi_exact import OUT
from .taxi_generalize import candidates, test_rows
from .taxi_zeroshot_ties import SETS

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
NOTES = ["Shares of all start states. Categories and causes are defined in reprel/rddl/"
         "failure_core.py. Rollouts end after 50 steps. Policies: highest mean training Q*."]


def _view(model, key: str, i: int, cache: dict) -> dict:  # noqa: ANN001
    if (key, i) not in cache:
        v = tp.view(model.states[i])
        p = v["passengers"][key[key.index("(") + 1:-1]]
        target = p["dest"] if key.startswith("drop") else p["at"]
        cache[(key, i)] = {"size": v["size"], "taxi": v["taxi"], "free": v["free"], "target": target}
    return cache[(key, i)]


def _offset(v: dict) -> tuple:
    return (v["target"][0] - v["taxi"][0], v["target"][1] - v["taxi"][1])


def _near(v: dict, radius: int) -> tuple:
    """Free cells around the taxi within ``radius`` (Chebyshev)."""
    r, c = v["taxi"]
    span = range(-radius, radius + 1)
    return tuple((r + a, c + b) in v["free"] for a in span for b in span)


def difference(v: dict, members: list[dict]) -> str:
    same = [m for m in members if _offset(m) == _offset(v)]
    if not same:
        return "offset to the target not in training (beyond the capped gap)"
    if not any(_near(m, 1) == _near(v, 1) for m in same):
        return "same offset, walls differ at a diagonal cell next to the taxi"
    if not any(_near(m, 2) == _near(v, 2) for m in same):
        return "same offset, walls differ two cells from the taxi"
    return "same offset, walls differ more than two cells away"


def distance(v: dict, m: dict) -> float:
    a, b = _offset(v), _offset(m)
    return 100 * (abs(a[0] - b[0]) + abs(a[1] - b[1])) + sum(
        x != y for x, y in zip(_near(v, 2), _near(m, 2)))


def render(v: dict) -> str:
    h, w = v["size"]
    mark = {v["target"]: "P", v["taxi"]: "T"}
    return "\n".join("".join(mark.get((r, c), "." if (r, c) in v["free"] else "#")
                             for c in range(w)) for r in range(h))


def parts(op: str, method: str):  # noqa: ANN201
    def ours(x: tuple) -> dict:
        if op == "pickup":
            y = x[0]
            return ({"on target": y} if len(y) == 1 else
                    {"direction": y[:2], "capped gap": y[2:4], "walls": y[4]})
        d = {"direction": x[0], "capped gap": x[1], "walls": x[2]}
        return {**d, "straight_clear": x[3]} if len(x) > 3 else d

    def dfoci(x: tuple) -> dict:
        t, p = (0, 1) if op == "pickup" else (0, 2)
        return {"taxi cell": x[t], "target cell": x[p], "walls": x[-1]}

    f = dfoci if method == "D-FOCI" else ours
    # one key set for every abstract state, so that states on the target compare too
    return lambda x: {k: f(x).get(k) for k in
                      ("on target", "taxi cell", "target cell", "direction", "capped gap", "walls",
                       "straight_clear") if k in f(x)}


def side(cand: dict, rows: list, data: dict) -> Side:
    mdp = tf.TestMDP(cand, rows, data)
    acts: dict = {}
    for s in mdp.states:
        q = data["q"][s[0]].q[s[1]]
        top = max(q.values())
        for b, ms in mdp.acts[s].items():
            if len(ms) != 1:
                raise ValueError(f"{b} groups several moves")
            a, s2, r, t = ms[0]
            acts.setdefault(s, {})[b] = (s2, bool(t or s2 not in mdp.x), bool(t and r > 0),
                                         top - q[a])
    cache: dict = {}
    return Side(mdp.x, acts, lambda s: _view(data["model"], *s, cache))


def main() -> int:
    res: dict = {}
    for op in ("pickup", "drop"):
        extra = json.loads((OUT / "fewshot_extra.json").read_text()).get(op, {})
        cands = {n: c for n, c in {**candidates(op), **extra}.items()
                 if n.startswith("Haiku") or n == "D-FOCI"}
        rows, data = tp.load_rows(op)
        for n, c in cands.items():
            label = ("Ours, pruned" if "pruned" in n else "Ours" if n.startswith("Haiku") else n)
            train, q = side(c, rows, data), tf.train_values(c, rows, data)
            table: dict = {}
            for x, b in sorted(q, key=lambda k: k[1]):  # the first of equal values, as taxi_zeroshot_ties
                if x not in table or q[(x, b)] > q[(x, table[x])]:
                    table[x] = b
            dom = Domain(parts(op, n), difference, distance, render, tf.MAX_STEPS)
            for s in SETS:
                r = analyse(train, side(c, *test_rows(op, s)), table, dom)
                res.setdefault(op, {}).setdefault(s, {})[label] = r
                print(op, s, label, {k: v for k, v in r.items() if k != "examples"}, flush=True)
    (OUT / "failure_analysis.json").write_text(json.dumps(res, indent=1))
    (OUT / "failure_analysis.md").write_text(
        markdown("Taxi: why strict zero-shot start states fail", res, NOTES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
