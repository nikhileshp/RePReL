"""The main comparison for both distances under one pick rule (results/studies/main/PLAN.md): our
method, its first four candidates, no feedback, LESR-style feedback, and the policy that the LLM
writes. The LLM calls are made by those studies' own modules with SAME_VERSION=around.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 SAME_VERSION=around
    python -m reprel.rddl.same_main prepare DOMAIN [jobs]   # validation maps and loops
    python -m reprel.rddl.same_main test DOMAIN [jobs]      # the picks, whole task, final maps
    python -m reprel.rddl.same_main table
    python -m reprel.rddl.same_main usable                  # candidates before any pick

Taxi is the same for both distances and is only run with SAME_VERSION=through.
"""

from __future__ import annotations

import functools
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from . import goal_reaching as gl
from . import grid_run as gr
from . import grid_task as gt
from . import prompt_ablation as pa
from . import same_d2l_slack as sd
from . import same_exact as se
from . import same_no_feedback as nf
from . import same_no_loops as nl
from . import same_policy as po
from . import same_prompt as sp
from . import same_validate as sv
from . import same_validate_exact as sx
from .taxi_exact import SUFFIX

HOME = Path("results/studies/sampled_two/main" if SUFFIX else "results/studies/main")
# side -> the runs that its candidates come from
SIDES = {"feedback": "feedback", "first": "feedback", "none": "none", "lesr": "lesr",
         "policy": "policy"}
WORDS = {"first": "first 4 candidates", "none": "no feedback", "lesr": "LESR-style feedback",
         "feedback": "ours", "policy": "the LLM writes the policy"}
if len(list(Path("results/studies/no_loops/proposals").glob(
        "*/*/around/run*/r3/scores_*.json"))) == 70:  # all runs with this feedback are there
    SIDES["loops"], WORDS["loops"] = "loops", "no loops as feedback"
RULES = ("loops", "old")  # the main rule and the rule before December 31


def file(what: str, dom: str, version: str = nf.VERSION) -> Path:
    return HOME / version / what / f"{dom}.json"


def history(side: str, dom: str, op: str, n: int) -> list[dict]:
    """The candidates that run, as they were proposed."""
    if side == "policy":
        hs = [h for h in po.runs(dom, op, n) if "error" not in h["result"]]
        return sorted(hs, key=lambda h: (h["round"], h["index"]))
    return [h for h in nf.history(SIDES[side], dom, op, n)
            if nf.works(h) and (side != "first" or h["round"] == 1)]


# ------------------------------------------------------------------ loops from the plans' starts
@functools.cache
def begun(dom: str, op: str) -> np.ndarray:
    """[training state] whether a training plan begins the operator in it; Taxi and Box World:
    every state (Nick, December 31, 05:21 UTC)."""
    train, _ = nl.data(dom, op)
    out = np.ones(train.n, bool)
    if dom not in se.OPS:
        out[:] = False
        out[list(train.episodes())] = True
    return out


def stuck(dom: str, op: str, good: np.ndarray) -> np.ndarray:
    """[training state] whether the policy with the rows ``good`` can get from it into a loop that
    it never leaves, fail, or have no action, as ``same_no_loops.judge``."""
    _, p = nl.data(dom, op)
    alive, rows = p.dist[:p.n] < nl.ds.DEAD, np.flatnonzero(good)
    shut = ~nl.reaches(p, rows, (p.to[rows] == -1) | (p.to[rows] >= p.n)) & alive
    return (nl.reaches(p, rows, p.to[rows] == -2, shut) | shut) & alive


def _loops(j: tuple) -> tuple[str, dict]:
    side, dom, n, op, h = j
    train, p = nl.data(dom, op)
    if side == "policy":
        good, size = po._good(dom, op, h["cand"]["code"]), 0  # noqa: SLF001
    else:
        code = (se.llm_code(dom, h["cand"]) if dom in se.OPS
                else sp.gp.candidate_code(h["cand"]))
        x, b = gl.groups(train, code)
        q = np.round(np.bincount(b, weights=train.row_q) / np.bincount(b), 9)
        top = np.full(train.n, -np.inf)
        np.maximum.at(top, train.row_m, q[b])
        good, size = q[b] == top[train.row_m], len(set(x.tolist()))
    bad = stuck(dom, op, good)
    alive = p.dist[:p.n] < nl.ds.DEAD
    return f"{side}|{n}|{op}|{sv.cid(h)}", {
        "starts": float(bad[begun(dom, op)].mean()), "states": size,
        "all": float(bad.sum() / alive.sum())}


# ------------------------------------------------------------------ validation maps
def cases(dom: str) -> None:
    """The maps, starts and step limits of ``same_no_feedback.validate``."""
    if dom in se.OPS:
        if " " not in sx.SET["boxworld"]:
            raise SystemExit("set BOXWORLD_NEW=1")
        sx.setup(dom, nf.VERSION, sx.SET[dom])
        nf.CASES.update({op: (env, sx.starts(env), sx.TASK.horizon)
                         for op, env in sx.TASK.env.items()})
        return
    for op in nf.OPS[dom]:
        sv.TRAIN[op] = gr.training(dom, op)
        env = gr.test_env(dom, op, sv.VALIDATION[dom])
        nf.CASES[op] = env, gr.test_starts(
            env, sv.HOME / "validation" / f"starts_{dom}_{op}.json"), gt.HORIZON


def _validate(j: tuple) -> tuple[str, dict]:
    side, dom, n, op, h = j
    if side == "policy":
        env, some, limit = nf.CASES[op]
        r = nf.alone(env, some, limit, po.Policy(dom, h["cand"]["code"]).best)
    else:
        r = nf._validate((dom, n, op, h))[1]  # noqa: SLF001
    return f"{side}|{n}|{op}|{sv.cid(h)}", r


def known(dom: str) -> dict:
    """The results of the earlier studies with "through"."""
    if nf.VERSION != "through" or SUFFIX:
        return {}
    out = {f"{s}|{k}": r for s in ("feedback", "none", "lesr", "loops")
           for k, r in nf.shares(s, dom).items()}
    return out | {f"policy|{k}": r for k, r in sv.read(
        po.HOME / po.validation() / f"{dom}.json").items()}


def prepare(dom: str, jobs: int) -> None:
    if nf.VERSION == "around" and dom == "taxi":
        raise SystemExit("Taxi is the same for both distances")
    sd.setup(dom)
    for op in nf.OPS[dom]:
        nl.data(dom, op)  # before the fork
        begun(dom, op)
    todo = [(side, dom, n, op, h) for side in sorted(set(SIDES.values()))
            for op in nf.OPS[dom] for n in range(5) for h in history(side, dom, op, n)]
    for what, f, ready in (("loops", _loops, None), ("validation", _validate, cases)):
        out = file(what, dom)
        old = known(dom) if what == "validation" else {}
        res, keys = sv.read(out), {f"{s}|{n}|{op}|{sv.cid(h)}" for s, _, n, op, h in todo}
        res |= {k: r for k, r in old.items() if k in keys}
        sv.write(out, res)
        left = [j for j in todo if f"{j[0]}|{j[2]}|{j[3]}|{sv.cid(j[4])}" not in res]
        if left and ready:
            ready(dom)
        with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
            for k, r in pool.imap_unordered(f, left):
                res[k] = r
                sv.write(out, res)
        print(dom, what, len(res), "candidates", len(left), "of them new", flush=True)


# ------------------------------------------------------------------ the picks
def picks(side: str, dom: str, rule: str) -> dict[int, dict[str, dict] | None]:
    """Run -> operator -> candidate. "loops": of the candidates without a loop or failure from the
    plans' starts the one with the highest success on the validation maps (two decimals), then the
    fewest abstract states (a policy: the order on the training maps), then the earlier one.
    "old": ``same_no_feedback.picks``. None: an operator has no candidate and the run fails."""
    val, loops, out = sv.read(file("validation", dom)), sv.read(file("loops", dom)), {}
    for n in range(5):
        got = {}
        for op in nf.OPS[dom]:
            hs = history(side, dom, op, n)

            def key(h: dict) -> str:
                return f"{SIDES[side]}|{n}|{op}|{sv.cid(h)}"  # noqa: B023

            def order(h: dict) -> tuple:
                v = val[key(h)]  # noqa: B023
                if side == "policy":
                    return -round(v["done"], 2), po.rank(h)
                if rule == "old":
                    return (-round(v["done"], 2), round(v["unseen"], 2),
                            *nf.pl.RULES[""](h["result"]))
                return -round(v["done"], 2), loops[key(h)]["states"], h["round"], h["index"]  # noqa: B023
            if rule == "loops":
                hs = [h for h in hs if loops[key(h)]["starts"] == 0]
            if hs:
                got[op] = min(hs, key=order)
        out[n] = got if len(got) == len(nf.OPS[dom]) else None
    return out


def names(dom: str, policy: bool = False) -> dict[str, tuple[str, dict]]:
    """"side:rule_run" -> (id of the pick, operator -> candidate); the ids are those of the earlier
    studies, so that scores can be shared."""
    out = {}
    for side in SIDES:
        if (side == "policy") != policy:
            continue
        for rule in RULES:
            for n, p in picks(side, dom, rule).items():
                if p:
                    out[f"{side}:{rule}_{n}"] = f"{side}{n}:" + ",".join(
                        sv.cid(p[op]) for op in nf.OPS[dom]), p
    return out


def test(dom: str, jobs: int) -> None:
    """The abstractions go to ``no_feedback/test_main_<distance>``, the policies here."""
    if nf.VERSION == "around" and dom == "taxi":
        raise SystemExit("Taxi is the same for both distances")
    sd.setup(dom)
    nf.test(dom, jobs, f"main{SUFFIX}_{nf.VERSION}")
    ps = names(dom, policy=True)
    f = file("policy", dom)
    if nf.VERSION == "through" and not SUFFIX:
        ids = {i for i, _ in ps.values()}
        sv.write(f, sv.read(f) | {k: r for k, r in sv.read(po.HOME / f"test/{dom}.json").items()
                                  if k.split("|")[0] in ids})
    if ps:
        po.test(dom, jobs, f, ps)
    else:
        sv.write(f.with_name(f"{dom}_picks.json"), {})


# ------------------------------------------------------------------ the table
def scores(dom: str, version: str) -> dict[str, list[np.ndarray]] | None:
    """"side:rule" -> success per size [run, map]."""
    v, out = "through" if dom == "taxi" else version, {}
    some = nf.HOME / f"test_main{SUFFIX}_{v}"
    if not all(f.with_name(f"{dom}_picks.json").exists() for f in (
            some / f"{dom}.json", file("policy", dom, v))):
        return None  # not scored yet; a scored domain without a complete run has an empty file
    for sides, res, ids in (
            ([s for s in SIDES if s != "policy"], sv.read(some / f"{dom}.json"),
             sv.read(some / f"{dom}_picks.json")),
            (["policy"], sv.read(file("policy", dom, v)),
             sv.read(file("policy", dom, v).with_name(f"{dom}_picks.json")))):
        for side in sides:
            for rule in RULES:
                runs = [f"{side}:{rule}_{n}" for n in range(5)]
                try:
                    x = nf.whole(res, ids, runs, dom)
                except KeyError:
                    return None
                out[f"{side}:{rule}"] = x
                out[f"{side}:{rule}:runs"] = sum(n in ids for n in runs)
    return out


def table() -> None:
    for rule, what in zip(RULES, ("no loop from the plans' starts, then validation",
                                  "validation only (before December 31)"), strict=True):
        print(f"\n## Pick rule: {what}")
        for version in ("around", "through"):
            got = {d: x for d in nf.OPS if (x := scores(d, version))}
            if not got:
                continue
            print(f"\n**Distance {version}** (complete runs of 5 in brackets)\n\n| Domain | "
                  + " | ".join(WORDS[s] for s in WORDS) + " |\n|" + "---|" * (len(WORDS) + 1))
            for d, x in got.items():
                print(f"| {d} | " + " | ".join(
                    f"{nf.middle(x[f'{s}:{rule}']):.3f} ({x[f'{s}:{rule}:runs']})"
                    for s in WORDS) + " |")
            print("| mean | " + " | ".join(
                f"{np.mean([nf.middle(x[f'{s}:{rule}']) for x in got.values()]):.3f}"
                for s in WORDS) + " |\n")
            for s in WORDS:
                if s != "feedback":
                    print(f"- ours minus {WORDS[s]}: " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                        *nf.both([[a - b for a, b in zip(
                            x[f"feedback:{rule}"], x[f"{s}:{rule}"], strict=True)]
                            for x in got.values()])))


def usable() -> None:
    """Before any pick: the share of the candidates of rounds 2 and 3 with at least .98 success on
    the validation maps; Taxi is the same for both distances."""
    sides = [s for s in ("none", "feedback", "lesr", "loops") if s in SIDES]
    print(f"\n## Usable candidates of rounds 2 and 3, distance {nf.VERSION}\n\n| Operator | "
          + " | ".join(WORDS[s] for s in sides) + " |\n|" + "---|" * (len(sides) + 1))
    got: dict = {s: [] for s in sides}
    for dom in nf.OPS:
        v = "through" if dom == "taxi" else nf.VERSION
        val = sv.read(file("validation", dom, v))
        for op in nf.OPS[dom]:
            for s in sides:
                hs = [[h for h in pa.history(nf.home(s, dom), dom, op, v, n) if h["round"] > 1]
                      for n in range(5)]
                got[s].append([float(np.mean([nf.works(h) and val[f"{s}|{n}|{op}|{sv.cid(h)}"][
                    "done"] >= .98 for h in x])) for n, x in enumerate(hs)])
            print(f"| {dom} {op} | " + " | ".join(
                f"{np.mean(got[s][-1]):.2f}" for s in sides) + " |")
    print("| mean | " + " | ".join(f"{np.mean(got[s]):.3f}" for s in sides) + " |\n")
    for a, b in (("feedback", "none"), ("loops", "none"), ("loops", "feedback")):
        if a in got:
            print(f"- {WORDS[a]} minus {WORDS[b]}: " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                *nf.interval((np.array(got[a]) - np.array(got[b])).tolist())))


def main(argv: list[str]) -> int:
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    cmd, *a = argv
    if cmd == "table":
        table()
    elif cmd == "usable":
        usable()
    else:
        {"prepare": prepare, "test": test}[cmd](a[0], int(a[1]) if len(a) > 1 else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
