"""Summarise the loop ablation: what each condition reaches within its three rounds.

A feature's reach is the furthest cell it reads the walls of, counted in steps from the taxi or
from P, whichever is nearer. A candidate with reach above 2 tests a whole route, which is a
hand-unrolled planner, so every count is also given without those candidates.

    python -m reprel.rddl.loop_summary
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .loop_ablation import views
from .selection import run_code

ROOT = Path("results/studies/loop_ablation")
LOCAL = 2


class Cells(frozenset):
    """The free cells, recording which ones the code asks about."""

    seen: set

    def __contains__(self, c: object) -> bool:
        self.seen.add(c)
        return frozenset.__contains__(self, c)

    def __iter__(self):  # noqa: ANN204
        self.seen.update(frozenset.__iter__(self))
        return frozenset.__iter__(self)


class Graph(dict):
    """The neighbour relation, recording whose neighbours the code asks for."""

    seen: set

    def __getitem__(self, c: str) -> dict:
        self.seen.add(c)
        return dict.__getitem__(self, c)

    def get(self, c: str, default: object = None) -> object:
        self.seen.add(c)
        return dict.get(self, c, default)

    def items(self):  # noqa: ANN201
        self.seen.update(dict.keys(self))
        return dict.items(self)

    def __iter__(self):  # noqa: ANN204
        self.seen.update(dict.keys(self))
        return dict.__iter__(self)


def hops(nbr: dict, src: str) -> dict:
    out, todo = {src: 0}, [src]
    for c in todo:
        for q in dict.__getitem__(nbr, c).values():
            if q not in out:
                out[q] = out[c] + 1
                todo.append(q)
    return out


def reach(cand: dict, coords: bool, vs: list) -> int:
    far = 0
    for s, p in vs:
        t, g = s["taxi"], s["passengers"][p]["at"]
        seen: set = set()
        if coords:
            free = Cells(s["free"])
            free.seen = seen
            run_code(cand, [({**s, "free": free}, p)])
            far = max([far, *(min(abs(c[0] - x[0]) + abs(c[1] - x[1]) for x in (t, g))
                              for c in seen if isinstance(c, tuple))])
        else:
            nbr = Graph(s["nbr"])
            nbr.seen = seen
            run_code(cand, [({**s, "nbr": nbr}, p)])
            dt, dg = hops(s["nbr"], t), hops(s["nbr"], g)
            far = max([far, *(min(dt.get(c, 99), dg.get(c, 99)) + 1 for c in seen if c in dt)])
    return far


def pick(cs: list[dict], rule: str) -> dict | None:
    if rule == "safe":
        cs = [c for c in cs if c["unsafe"] == 0]
        return min(cs, key=lambda c: c["abstract_states"], default=None)
    return min(cs, key=lambda c: (-round(c["held_out"], 6), c["abstract_states"]), default=None)


def main() -> int:
    out: dict = {}
    for coords in ("on", "off"):
        vs = views("six_walls", coords == "on")[1][::7]
        for run in sorted((ROOT / coords).iterdir()):
            for arm in ("loop", "noloop"):
                for r in (1, 2, 3):
                    d = run / ("loop" if r == 1 else arm) / f"r{r}"
                    for c in json.loads((d / "scores.json").read_text()):
                        e = {k: v for k, v in c.items() if k not in ("phi", "examples")}
                        if "error" not in e:
                            e["reach"] = reach(c, coords == "on", vs)
                        out.setdefault(f"{coords}/{arm}", {}).setdefault(run.name, []).append(
                            {**e, "round": r})
    table = []
    for key, runs in out.items():
        for local in (False, True):
            ok = [[c for c in cs if "error" not in c and (not local or c["reach"] <= LOCAL)]
                  for cs in runs.values()]
            row = {"condition": key, "local_only": local, "runs": len(ok),
                   "candidates": sum(map(len, ok)),
                   "errors": sum("error" in c for cs in runs.values() for c in cs),
                   "safe": sum(c["unsafe"] == 0 for cs in ok for c in cs)}
            row["runs_safe_by_round"] = [
                sum(any(c["unsafe"] == 0 and c["round"] <= r for c in cs) for cs in ok)
                for r in (1, 2, 3)]
            row["min_unsafe_per_run"] = [min((c["unsafe"] for c in cs), default=None) for cs in ok]
            row["best_held_out_by_round"] = [round(float(np.mean([
                max((c["held_out"] for c in cs if c["round"] <= r), default=0) for cs in ok])), 3)
                for r in (1, 2, 3)]
            for rule in ("safe", "held_out"):
                got = [p for cs in ok if (p := pick(cs, rule))]
                row[rule] = {"runs": len(got), "states": [p["abstract_states"] for p in got],
                             "unsafe": [p["unsafe"] for p in got],
                             "zero_shot": {t: round(float(np.mean([p["zero_shot"][t]
                                                                   for p in got])), 3)
                                           for t in (got[0]["zero_shot"] if got else ())}}
            table.append(row)
    (ROOT / "summary.json").write_text(json.dumps({"table": table, "candidates": out}, indent=1))
    for row in table:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
