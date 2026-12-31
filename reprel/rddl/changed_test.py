"""A rule of the domain changes: which policies survive, and does it help to keep the features and
learn only the values again (results/studies/changed_rules/PLAN.md)? No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
    python -m reprel.rddl.changed_test collect shield attack_enemy   # sampled data, as before
    python -m reprel.rddl.changed_test plans shield [jobs]           # starts that can be solved
    python -m reprel.rddl.changed_test test shield [jobs]            # whole task, fresh maps
    python -m reprel.rddl.changed_test d2l shield attack_enemy       # D2L on the new data
    python -m reprel.rddl.changed_test table

Every policy is the one picked before the change: "policy" (written by the LLM), "old" (ours, old
values), "new" (ours, the values learned from data that ``grid_sampled`` collects under the new
rule: act and reset only, as many steps as before), and the pick of greedy D2L with slack: "d2l_old"
unchanged, "d2l_new" the same features with their good classes found again on the new data,
"d2l_again" with features selected again too (``d2l`` first). Its size and rule stay. Maps on
which no start can be solved by the plan under the new rule are left out for every method.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np

from . import changed as ch
from . import d2l_greedy_slack as dg
from . import grid_run as gr
from . import grid_sampled as gsa
from . import grid_task as gt
from . import same_d2l_slack as sd
from . import same_no_feedback as nf
from . import same_policy as po
from . import same_validate as sv

HOME = Path("results/studies/changed_rules")
MAIN = ("shield", "right turns", "swapped gold")
SIDES = ("policy", "old", "new")
# "around" (SAME_VERSION): the picks of ``same_main``, D2L was only selected with "through"
AROUND = nf.VERSION == "around"
D2L = () if AROUND else ("d2l_old", "d2l_new", "d2l_again")
TEST = HOME / ("test_around" if AROUND else "test")


def data(change: str, op: str) -> Path:
    return HOME / "data" / f"{change.replace(' ', '_')}_{op}.pkl"


def collect(change: str, op: str, steps: int = gsa.STEPS) -> None:
    dom = ch.CHANGES[change][0]
    ch.use(change)
    env, seen, starts = gsa.collect(dom, op, steps, 0, lambda s: print(s, flush=True))
    t = gsa.train(env, seen, gsa.trusted(seen, lambda m: len(env.rows(m))), starts)
    f = data(change, op)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(t))
    print(change, op, json.dumps(gsa.compare(t)), flush=True)


def d2l_picks(dom: str) -> dict[str, dict]:
    """Operator -> the selection that was picked before the change, with its size and rule."""
    sd.HOME = dg.home(.01)
    sd.cheapest = lambda cs: {n: c for n, c in sorted(cs.items()) if c["features"]}
    cs = sd.candidates(dom)
    return {op: {**cs[op][n], "size": int(n[1])} for op, n in sd.picks(dom)["held"].items()}


def d2l(change: str, op: str) -> None:
    dom = ch.CHANGES[change][0]
    ch.use(change)
    sd.setup(dom)
    c = d2l_picks(dom)[op]
    train = pickle.loads(data(change, op).read_bytes())  # noqa: S301 - ours
    pl = sd.pool(train, dom, op, c["size"])
    p = sd.problem(train, pl, False)
    p.codes = np.asfortranarray(p.codes)
    names, out = [str(f) for f in pl.feats], {}
    missing = [f for f in c["features"] if f not in names]
    old = [names.index(f) for f in c["features"] if f in names]
    g = np.unique(p.name, return_inverse=True)[1].reshape(-1)
    for f in old:
        g = dg.refine(g, p.codes[:, f])
    kept = {"chosen": old, "group": g, "mask": dg.Judge(p, sd.DELTA).value(g)[1]}
    for side, r in (("d2l_new", kept), ("d2l_again", dg.greedy(p, sd.DELTA, print, .01))):
        r = dg.finish(p, r, sd.DELTA, 60)
        cols, good = r.pop("chosen"), r.pop("good")
        out[side] = {"features": [names[x] for x in cols], "rule": c["rule"], "good": [
            [str(train.actions[a]), *x] for a, *x in good], **r}
        print(change, op, side, len(cols), "features", json.dumps(r), flush=True)
    out["constant on the new data"] = missing
    sv.write(HOME / "d2l" / f"{change.replace(' ', '_')}_{op}.json", out)


def _plans(j: tuple) -> tuple:
    change, dom, t = j
    ch.use(change)
    task, out = gt.Task(dom, t), {}
    for k, s, _ in gt.STARTS[t]:
        out.setdefault(k, []).append(task.plan_steps(task.enter(k, s)))
    return t, out


def plans(change: str, jobs: int) -> None:
    """Per map, the steps of the plan from every start under the new rule (null: unsolvable)."""
    dom = ch.CHANGES[change][0]
    gt.STARTS = {t: gt.saved_starts(dom, t) for t in nf.TESTS[dom]}
    f = HOME / "plans" / f"{change.replace(' ', '_')}.json"
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        res = dict(pool.imap_unordered(_plans, [(change, dom, t) for t in nf.TESTS[dom]]))
    sv.write(f, res)
    for t, r in res.items():
        print(change, t, sum(any(x is not None for x in v) for v in r.values()), "of", len(r),
              "maps;", sum(x is not None for v in r.values() for x in v), "of",
              sum(map(len, r.values())), "starts", flush=True)


AGENTS: dict = {}  # name -> operator -> agent


def _test(j: tuple) -> tuple:
    change, dom, name, t, s = j
    ch.use(change)
    return name, t, s, nf.per_map(gt.Task(dom, t), AGENTS[name], gt.STARTS[t], s)[0]


def test(change: str, jobs: int) -> None:
    dom = ch.CHANGES[change][0]
    f = TEST / f"{change.replace(' ', '_')}.json"
    res = sv.read(f)
    sd.setup(dom)
    if AROUND:
        from .same_main import picks
        held, written = (picks(x, dom, "loops") for x in ("feedback", "policy"))
    else:
        held, written = nf.picks("feedback", dom), po.picks(dom)
    train = {"old": {op: gr.training(dom, op) for op in nf.OPS[dom]},
             "new": {op: pickle.loads(data(change, op).read_bytes())  # noqa: S301 - ours
                     for op in nf.OPS[dom]}}
    for n, p in written.items():
        if p:
            AGENTS[f"policy_{n}"] = {op: po.Agent(po.Policy(dom, h["cand"]["code"]))
                                     for op, h in p.items()}
    for side, tr in train.items():
        for n, p in held.items():
            if p:
                AGENTS[f"{side}_{n}"] = {op: gt.Table(gr.Values(
                    tr[op], sv.sp.gp.candidate_code(h["cand"])), "zero") for op, h in p.items()}
    f2 = {op: HOME / "d2l" / f"{change.replace(' ', '_')}_{op}.json" for op in nf.OPS[dom]}
    if D2L and all(x.exists() for x in f2.values()):
        for side in D2L:
            cs = d2l_picks(dom) if side == "d2l_old" else {
                op: sv.read(x)[side] for op, x in f2.items()}
            AGENTS[f"{side}_0"] = {op: sd.Agent(sd.Policy(
                train["old" if side == "d2l_old" else "new"][op], c, c["rule"]))
                for op, c in cs.items()}
    gt.STARTS = {t: gt.saved_starts(dom, t) for t in nf.TESTS[dom]}
    todo = [(change, dom, i, t, s) for s in gr.SEEDS for t in nf.TESTS[dom] for i in AGENTS
            if f"{i}|{t}|{s}" not in res]
    print(len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for i, t, s, r in pool.imap_unordered(_test, todo):
            res[f"{i}|{t}|{s}"] = r
            sv.write(f, res)


def scores(change: str, side: str) -> list[np.ndarray]:
    """For every size [run, map], maps without a solvable start left out."""
    dom, name = ch.CHANGES[change][0], change.replace(" ", "_")
    res, solved = sv.read(TEST / f"{name}.json"), sv.read(HOME / "plans" / f"{name}.json")
    out = []
    for t in nf.TESTS[dom]:
        ok = [any(x is not None for x in solved[t][k]) for k in sorted(solved[t], key=int)]
        ns = [0] * 5 if side in D2L else range(5)  # D2L has one selection
        x = np.array([np.mean([res[f"{side}_{n}|{t}|{s}"] for s in gr.SEEDS], 0)[ok]
                      if f"{side}_{n}|{t}|0" in res else np.zeros(sum(ok)) for n in ns])
        out.append(nf.by_map(t, x))
    return out


def table() -> None:
    names = [c for c in MAIN if (TEST / f"{c.replace(' ', '_')}.json").exists()]
    with_d2l = bool(D2L) and all(any(k.startswith("d2l_again") for k in sv.read(
        TEST / f"{c.replace(' ', '_')}.json")) for c in names)
    sides = SIDES + (D2L if with_d2l else ())
    words = {"policy": "Policy written by the LLM", "old": "Ours, old values",
             "new": "Ours, new values", "d2l_old": "D2L, unchanged",
             "d2l_new": "D2L, same features, new data", "d2l_again": "D2L, selected again"}
    print("| Change | " + " | ".join(words[s] for s in sides) + " |\n|" + "---|" * (len(sides) + 1))
    got = {c: {s: scores(c, s) for s in sides} for c in names}
    for c, x in got.items():
        print(f"| {ch.CHANGES[c][0]}: {ch.CHANGES[c][1]} | "
              + " | ".join(f"{nf.middle(x[s]):.3f}" for s in sides) + " |")
    for a, b in [("new", "policy"), ("new", "old"), ("old", "policy")] + [
            ("new", d) for d in D2L if with_d2l]:
        print(f"{a} minus {b}: " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*nf.both(
            [[p - q for p, q in zip(x[a], x[b], strict=True)] for x in got.values()])))


def main(argv: list[str]) -> int:
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    if argv[0] == "d2l":
        d2l(argv[1], argv[2])
    elif argv[0] == "collect":
        collect(argv[1], argv[2], *map(int, argv[3:]))
    elif argv[0] == "table":
        table()
    else:
        {"plans": plans, "test": test}[argv[0]](argv[1], int(argv[2]) if len(argv) > 2 else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
