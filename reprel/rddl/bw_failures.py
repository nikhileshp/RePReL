"""Failure analysis of strict zero-shot Box World (failure_core) under the policy rule of the
tables (best available abstract action): Ours = the 0-unsafe pick, D-FOCI, and the candidate
picked by success on a held-out training map (bw_rule2). None of them has tied moves.

    uv run python -m reprel.rddl.bw_failures   # -> results/boxworld/runs/zero_shot/failure_analysis.{json,md}
"""

from __future__ import annotations

import json
from collections import defaultdict

from . import bw_eval as be
from . import bw_propose as bp
from .bw_eval_ours import candidates, ours, select
from .bw_rule2 import RULE2
from .failure_core import Domain, Side, analyse, best_available, markdown

NOTES = ["Shares of all start states. Categories and causes are defined in reprel/rddl/"
         "failure_core.py. Rollouts end after 100 steps. Policy: the abstract action "
         "with the highest mean training Q* among those that exist in the state."]
SIDES = ("up", "down", "left", "right")


def _view(data: be.Data, key: str, i: int, cache: dict) -> dict:
    if (key, i) not in cache:
        v = bp.view(data.model.states[i])
        x = key[key.index("(") + 1:-1]
        obj = v["keys"].get(x) or v["locks"].get(x)
        cache[(key, i)] = {**v, "target": obj["at"]}
    return cache[(key, i)]


def _offset(v: dict) -> tuple:
    return (v["target"][0] - v["agent"][0], v["target"][1] - v["agent"][1])


def _near(v: dict, radius: int) -> tuple:
    return tuple(t for (a, b), t in sorted(v["window"].items()) if max(abs(a), abs(b)) <= radius)


def difference(v: dict, members: list[dict]) -> str:
    same = [m for m in members if _offset(m) == _offset(v)]
    if not same:
        return "offset to the target not among the training members"
    if not any(_near(m, 1) == _near(v, 1) for m in same):
        return "same offset, objects or edges differ next to the agent"
    if not any(_near(m, 2) == _near(v, 2) for m in same):
        return "same offset, objects or edges differ two cells from the agent"
    return "same offset, objects or edges differ outside the 5x5 window"


def distance(v: dict, m: dict) -> float:
    a, b = _offset(v), _offset(m)
    return 100 * (abs(a[0] - b[0]) + abs(a[1] - b[1])) + sum(
        x != y for x, y in zip(_near(v, 2), _near(m, 2)))


def render(v: dict) -> str:
    """A agent, X target, k free key, K locked key, G gem, L closed lock, O lock of the held
    key's colour."""
    h, w = v["size"]
    g = {}
    for lk in v["locks"].values():
        if lk["at"] and not lk["open"]:
            g[lk["at"]] = "O" if v["owned"] is not None and lk["colour"] == v["owned"] else "L"
    for k in v["keys"].values():
        if k["at"]:
            g[k["at"]] = "G" if k["gem"] else "K" if k["locked"] else "k"
    g[v["target"]] = "X"
    g[v["agent"]] = "A"
    return "\n".join("".join(g.get((r, c), ".") for c in range(w)) for r in range(h))


def parts(op: str, method: str, names: list[str]):  # noqa: ANN201
    if method.startswith("Held-out"):
        return lambda x: dict(zip(names, x))
    if method == "D-FOCI":
        return lambda x: {"neighbour contents": x[0], "direction": x[1], "done": x[2]}
    if op == "pick_key":
        return lambda x: {"direction": x[0], **dict(zip(SIDES, x[1]))}
    return lambda x: {"direction": x[:2], "capped distance": x[2:4], **dict(zip(SIDES, x[4:]))}


def side(m: be.Method, data: be.Data, op: str) -> Side:
    rows = be.rows_of(data, op)
    inside = {(key, i) for key, _x, i, _a, _j in rows}
    xs: dict = {}
    acts: dict = defaultdict(dict)
    for key, x, i, a, j in rows:
        s = (key, i)
        if s not in xs:
            xs[s] = m.phi(data, i, x)
        b = m.psi(data, i, x, a, j)
        if b in acts[s]:
            raise ValueError(f"{b} groups several moves")
        done = bool(data.beta[key][j])
        acts[s][b] = ((key, j), done or (key, j) not in inside, done, be._loss(data, key, i, a))
    cache: dict = {}
    return Side(xs, acts, lambda s: _view(data, *s, cache))


def main() -> int:
    train = be.load(be.TRAIN)
    tests = {n: be.load(n) for n in be.TESTS}
    res: dict = {}
    for op in be.OPS:
        r2, k2 = RULE2[op][0]
        held = next(h for h in candidates(op) if (h["round"], h["index"]) == (r2, k2))
        for label, pick in (("Ours", select(op)), (f"Held-out pick r{r2}c{k2}", held),
                            ("D-FOCI", None)):
            m = ours(op, pick) if pick else be.builtin("dfoci", op)
            names = [f["name"] for f in pick["cand"]["phi"]] if pick else []
            policy = best_available(be.q_init(m, train, op))
            tr = side(m, train, op)
            dom = Domain(parts(op, label, names), difference, distance, render, be.MAX_STEPS)
            for s, data in tests.items():
                r = analyse(tr, side(m, data, op), policy, dom)
                res.setdefault(op, {}).setdefault(s, {})[label] = r
                print(op, s, label, {k: v for k, v in r.items() if k != "examples"}, flush=True)
    (be.OUT / "runs/zero_shot/failure_analysis.json").write_text(json.dumps(res, indent=1))
    (be.OUT / "runs/zero_shot/failure_analysis.md").write_text(
        markdown("Box World: why strict zero-shot start states fail", res, NOTES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
