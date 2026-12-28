"""Do the abstractions written in logic group states and actions as the LLM's code does?

    export GRID_SAMPLED=1 PYTHONHASHSEED=0
    python -m reprel.rddl.logic_check check [domain/operator ...] [--jobs 8]
    python -m reprel.rddl.logic_check readme

``check`` takes the picks of ``prompt_ablation`` (side ``with``) and ``abstractions.txt``. It
compares the two groupings in both directions: of the states by phi, of the actions by psi, and of
the pairs (abstract state, abstract action), which is all that the Q-table sees. ``train``: the
training states. ``test``: states met on random walks on the larger test maps; no Q-value is used.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path

from . import logic_library as lib
from . import logic_worlds as lw
from . import prompt_ablation as pa
from .logic import compiled

HOME = Path("results/studies/logic")
MOST, WALKS, LONG = 20_000, 400, 60
TESTS = {"taxi": ("gen_five_2p", "gen_six_walls_2p", "gen_four_open_3p"),
         "boxworld": ("new6", "eight", "three", "four")}


def written() -> dict[str, dict[int, dict]]:
    out: dict = {}
    for line in (HOME / "abstractions.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if "|" not in line:
            op = out.setdefault(line.strip(), {})
            continue
        n, name, phi, psi = (x.strip() for x in line.split("|"))
        op[int(n)] = {"name": name, "phi": phi.split(), "psi": psi.split()}
    return out


def formulas(use: str, table: dict) -> list[str]:
    """The formulas of a use such as TargetToward(P)."""
    name, _, arg = use.partition("(")
    params, _, fs = table[name]
    if bool(params) != bool(arg):
        raise ValueError(f"{use}: wrong number of arguments")
    return [re.sub(r"\bT\b", arg.rstrip(")"), f) if params == ("T",) else f for f in fs]


@cache
def functions(uses: tuple[str, ...], action: bool) -> list:
    table = lib.ACTIONS if action else lib.FEATURES
    return [compiled(f) for u in uses for f in formulas(u, table)]


# ------------------------------------------------------------------ states
def _grid(dom: str, op: str, test: bool) -> Iterator[tuple]:
    from . import grid_domains as gd
    from . import grid_propose as gp
    g = gd.grid(dom)
    if test:
        rng = random.Random(0)
        for name in g.tests:
            env = gd.Env(g, op, g.instances(op, name))
            seen: dict[int, None] = {}
            starts = [env._add(i, s) for i, x in enumerate(env.instances)  # noqa: SLF001
                      for s in x.starts]
            for _ in range(WALKS):
                m = rng.choice(starts)
                for _ in range(LONG):
                    seen[m] = None
                    m = rng.choice(env.rows(m))[1] if env.rows(m) else -1
                    if m < 0:
                        break
            for m in seen:
                yield gp.view(g, env.members[m][1]), env.binding(m), gp.acts(env, m)
        return
    env = pa.load(dom, op)
    env, n = env.env, env.n
    for m in _some(range(n)):
        yield gp.view(g, env.members[m][1]), env.binding(m), gp.acts(env, m)


def _tasks(dom: str, op: str, test: bool) -> Iterator[tuple]:
    mod = pa.tp if dom == "taxi" else pa.bp
    train = mod.SET
    if dom == "taxi":
        mod.ACTIONS_KEPT[op] = lambda a, p: True
    for name in TESTS[dom] if test else (train,):
        mod.SET = name
        rows, data = mod.load_rows(op)
        acts: dict = {}
        for r in rows:
            acts.setdefault((r[0], r[1]), []).append(r[2])
        for i, p in _some(list(acts)):
            yield (mod.view(data["model"].states[i]), p, [mod.action_view(a) for a in acts[i, p]])
    mod.SET = train


def _some(xs) -> list:  # noqa: ANN001
    return sorted(random.Random(0).sample(xs, MOST)) if len(xs) > MOST else list(xs)


# ------------------------------------------------------------------ the comparison
class Match:
    """Whether two labellings of the same things are equal up to names."""

    def __init__(self) -> None:
        self.there: dict = {}
        self.back: dict = {}
        self.n = self.coarser = self.finer = 0
        self.example: dict = {}

    def add(self, code, logic, what) -> None:  # noqa: ANN001
        self.n += 1
        for side, a, b in (("coarser", logic, code), ("finer", code, logic)):
            seen, first = (self.there if side == "coarser" else self.back).setdefault(a, (b, what))
            if seen != b:  # the logic merges what the code splits (coarser), or the reverse
                setattr(self, side, getattr(self, side) + 1)
                self.example.setdefault(side, [first, what, repr(seen), repr(b)])

    def result(self) -> dict:
        return {"n": self.n, "groups_code": len(self.back), "groups_logic": len(self.there),
                "coarser": self.coarser, "finer": self.finer}


def compare(job: tuple[str, bool]) -> tuple[str, bool, dict]:
    from .taxi_v1_propose import compile_fn
    key, test = job
    dom, op = key.split("/")
    runs = {}
    for n, x in written()[key].items():
        pick = min(pa.history(pa.HOME / "proposals", dom, op, "with", n),
                   key=lambda h: pa.least(h["result"]))["cand"]
        runs[n] = (functions(tuple(x["phi"]), False), functions(tuple(x["psi"]), True),
                   [compile_fn(f["code"]) for f in pick["phi"]],
                   [compile_fn(f["code"]) for f in pick.get("psi", [])],
                   {k: Match() for k in ("states", "actions", "pairs")}, [0])
    for v, p, acts in (_grid if dom not in TESTS else _tasks)(dom, op, test):
        w = lw.world(dom, v, p)
        for phi, psi, f_phi, f_psi, match, errors in runs.values():
            try:
                x = repr([f(v, p) for f in f_phi])
                bs = [repr([a["name"], *(g(v, p, a) for g in f_psi)]) for a in acts]
            except Exception:  # noqa: BLE001 - the LLM's code fails in this state
                errors[0] += 1
                continue
            lx = tuple(f(w) for f in phi)
            match["states"].add(x, lx, (v, p))
            for a, b in zip(acts, bs, strict=True):
                lw.act(w, a)
                lb = (a["name"], *(f(w) for f in psi))
                match["actions"].add(b, lb, (v, p, a))
                match["pairs"].add((x, b), (lx, lb), (v, p, a))
    out = {}
    for n, (*_, match, errors) in runs.items():
        out[n] = {k: m.result() for k, m in match.items()} | {"code_errors": errors[0]}
        out[n]["examples"] = {k: m.example for k, m in match.items() if m.example}
    return key, test, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("ops", nargs="*")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    ops = a.ops or list(written())
    res: dict = {}
    bad = 0
    with mp.get_context("fork").Pool(a.jobs, maxtasksperchild=1) as pool:
        for key, test, out in pool.imap_unordered(
                compare, [(o, t) for o in ops for t in (False, True)]):
            for n, r in sorted(out.items()):
                ex = r.pop("examples")
                res.setdefault(key, {}).setdefault(str(n), {})["test" if test else "train"] = r
                wrong = {k: (r[k]["coarser"], r[k]["finer"]) for k in ("states", "actions", "pairs")
                         if r[k]["coarser"] or r[k]["finer"]}
                bad += bool(wrong)
                print(key, n, "test" if test else "train", "states", r["states"]["n"], "groups",
                      r["states"]["groups_code"], "errors", r["code_errors"], wrong or "same",
                      flush=True)
                for k in ("states", "actions"):
                    for side, e in ex.get(k, {}).items():
                        print("   ", k, side, str(e)[:1500], flush=True)
    f = HOME / "check.json"
    old = json.loads(f.read_text()) if f.exists() and a.ops else {}
    f.write_text(json.dumps(old | {k: res[k] for k in sorted(res)}, indent=1))
    print(f"ALL DONE, {bad} comparisons with a difference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
