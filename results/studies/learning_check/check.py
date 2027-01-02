"""The learning check of PLAN.md: which picks would change, and the extra row with these changes.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_check/check.py VERSION DOMAIN     # around or both
    python results/studies/learning_check/check.py table
    python results/studies/learning_check/check.py choices       # picks/, to be committed
    python results/studies/learning_check/check.py final DOMAIN  # the changed runs, zero-shot
    python results/studies/learning_check/check.py row           # "around" without and with check

The candidates of an operator and run are tried in the order of the main rule until one passes.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "both_distances"), str(HERE.parent / "learning_rate")]

import both  # noqa: E402
import choice_maps as cm  # noqa: E402
import loop_free as lf  # noqa: E402
import loop_free_score as ls  # noqa: E402
import new_maps as nm  # noqa: E402
import numpy as np  # noqa: E402

from reprel.rddl import grid_domains as gd  # noqa: E402
from reprel.rddl import grid_run as gr  # noqa: E402
from reprel.rddl import grid_task as gt  # noqa: E402
from reprel.rddl import same_no_feedback as nf  # noqa: E402
from reprel.rddl import same_validate as sv  # noqa: E402

STEPS, SEEDS, KEEP, STARTS = 5_000, (0, 1, 2), .95, 100
DOMAINS = ("minigrid", "dungeon", "craftworld", "goldminer", "office", "boxworld")


def greedy(env: gd.Env, agent: gt.Table, starts: list[int]) -> float:
    """Share of the starts from which the greedy policy ends the operator with success."""
    ok, memo = 0, {}
    for k, m in enumerate(starts):
        rng = random.Random(k)
        for _ in range(gt.HORIZON):
            if m not in memo:
                memo[m] = agent.best(env, m)
            m = env.rows(m)[rng.choice(memo[m])][1]
            if m < 0 or not env.rows(m):
                break
        ok += m == gd.SUCCESS
    return ok / len(starts)


def learn(env: gd.Env, agent: gt.Table, starts: list[int], seed: int) -> None:
    """The learner of the curves, on one operator."""
    rng, m, left = random.Random(seed), None, 0
    for _ in range(STEPS):
        if m is None or not left:
            m, left = rng.choice(starts), gt.HORIZON
        r = agent.act(env, m, rng)
        j = env.rows(m)[r][1]
        if j >= 0 and not env.rows(j):
            j = gd.FAILURE
        agent.learn(env, m, r, env.reward(m, r) + (
            gt.TERMINAL_REWARD if j == gd.SUCCESS else -gt.TERMINAL_REWARD if j == gd.FAILURE
            else gt.GAMMA * max(agent.values(env, j))))
        m, left = (j if j >= 0 else None), left - 1


def one(op: str, starts: list[int], v: gr.Values) -> tuple[float, list[float]]:
    env, after = nm.TRAIN[op].env, []
    before = greedy(env, nm.base.Rate(v, "0.01", "low"), starts[:STARTS])
    for seed in SEEDS:
        agent = nm.base.Rate(v, "0.01", "low")
        learn(env, agent, starts, seed)
        after.append(greedy(env, agent, starts[:STARTS]))
    return before, after


def main(version: str, dom: str) -> None:
    folder = lf.OUT
    if version == "both":
        both.use(dom)
        lf.OUT = folder = both.HERE / dom
    else:
        lf.use(version, dom)
    p = json.loads((folder / f"picks_{dom}_{version}_plans.json").read_text())
    nm.sd.candidates = lambda _: {}
    nm.setup(dom)
    out: dict = {}
    for op in nf.OPS[dom]:
        plan = np.flatnonzero(lf.begins(dom, op)[1])
        starts = np.random.default_rng(0).permutation(plan).tolist()
        for n in range(5):
            hs = {sv.cid(h): h for h in lf.free(dom, op, n, "plans")}
            order = sorted(hs, key=lambda c, n=n, op=op, hs=hs: (
                -round(p["validation"][f"{n}|{op}|{c}"][0], 2),
                hs[c]["result"]["abstract_states"]))
            pick, tried = p["picks"][str(n)][op], {}
            if order and order[0] != pick:
                raise RuntimeError(f"{dom} {op} {n}: {order[0]} is not the pick {pick}")
            for c in order:
                nm.wait_for_memory()
                before, after = one(op, starts, nm.values(dom, op, "llm", hs[c]))
                tried[c] = [round(before, 3), *(round(x, 3) for x in after)]
                if np.mean(after) >= KEEP * before:
                    break
            else:
                c = None
            out[f"{n}|{op}"] = {"pick": pick, "passes": c, "of": len(order), "tried": tried}
            print(dom, version, n, op, out[f"{n}|{op}"], flush=True)
    sv.write(HERE / "results" / f"{version}_{dom}.json", out)


def choices() -> None:
    """"around" with the check: the runs in which a pick changes, and their new picks."""
    out: dict = {}
    for dom in DOMAINS:
        p = json.loads((lf.OUT / f"picks_{dom}_around_plans.json").read_text())["picks"]
        r = sv.read(HERE / "results" / f"around_{dom}.json")
        new = {n: {op: r[f"{n}|{op}"]["passes"] or c for op, c in q.items()} for n, q in p.items()}
        out[dom] = {n: q for n, q in new.items() if q != p[n]}
        sv.write(HERE / "picks" / f"picks_{dom}_checked_plans.json", {"picks": out[dom]})
        print(dom, {n: {op: (p[n][op], c) for op, c in q.items() if c != p[n][op]}
                    for n, q in out[dom].items()})
    sv.write(HERE / "final" / "choices.json", out)


def final(dom: str) -> None:
    def make(dom: str, version: str) -> dict:
        lf.use(version, dom)
        nm.sd.candidates = lambda _: {}
        nm.setup(dom)
        p = json.loads((HERE / "final" / "choices.json").read_text())[dom]
        hs = {(n, op): {sv.cid(h): h for h in lf.history(dom, op, int(n))} for n, q in p.items()
              for op in q}
        return {ls.name(q, int(n)): {op: nm.values(dom, op, "llm", hs[n, op][c])
                                     for op, c in q.items()} for n, q in p.items()}
    cm.OUT, cm.tables, ls.ar.episode = HERE / "final", make, ls.episode
    cm.score(dom, "around", "final")


def row() -> None:
    """Per domain: zero-shot, and the curves at some steps; unchanged runs keep their numbers."""
    at = (0, 5_000, 100_000, 1_000_000)
    print("| domain | changed runs | zero-shot: around | with check | curve: around, 0, 5k, 100k, "
          "1M | with check |\n" + "|---" * 6 + "|")
    for dom in DOMAINS:
        p = json.loads((lf.OUT / f"picks_{dom}_around_plans.json").read_text())["picks"]
        new = json.loads((HERE / "final" / "choices.json").read_text())[dom]
        cm.OUT = lf.OUT
        old = cm.success(dom, "around", "final")
        z = {n: float(old[ls.name(q, int(n))]) for n, q in p.items()}
        cm.OUT = HERE / "final"
        got = cm.success(dom, "around", "final") if new else {}
        w = z | {n: float(got[ls.name(q, int(n))]) for n, q in new.items()}
        curves, count = [], []
        for part, runs in (("fresh_llm-around", p), ("fresh_llm-checked", new)):
            r = sv.read(nm.HOME / part / f"{dom}.json") if runs else {}
            by: dict = {}
            count.append(sum("|low|" in k and k[3] in new for k in r))
            for k, v in r.items():
                if k != "steps" and k.split("|")[3] == "low":
                    size = k.split("|")[1].split("#")[0].split(" fresh")[0]
                    by.setdefault(k[3], {}).setdefault(size, []).append(
                        [v[r["steps"].index(s)] for s in at])
            curves.append({n: np.mean([np.mean([[y[0] if isinstance(y, list) else y for y in c]
                                                for c in x], 0) for x in s.values()], 0)
                           for n, s in by.items()})
        a, b = curves[0], curves[0] | curves[1]
        say = lambda c: " ".join(f"{x:.2f}" for x in np.mean(list(c.values()), 0))  # noqa: E731
        done = count[0] == count[1]  # as many curves as "around" has for these runs
        print(f"| {dom} | {', '.join(new) or '-'} | {np.mean(list(z.values())):.2f} | "
              f"{np.mean(list(w.values())):.2f} | {say(a)} | {say(b) if done else 'running'} |")


def table() -> None:
    print("| domain, version | picks | fail the check | another candidate passes | none passes | "
          "which (success before and after learning) |\n" + "|---" * 6 + "|")
    for version in ("around", "both"):
        for dom in DOMAINS:
            r = sv.read(HERE / "results" / f"{version}_{dom}.json")
            r = {k: x for k, x in r.items() if x["pick"]}
            bad = {k: x for k, x in r.items() if x["passes"] != x["pick"]}
            which = "; ".join(f"run {k.replace('|', ' ')}: {x['tried'][x['pick']][0]:.2f} to "
                              f"{np.mean(x['tried'][x['pick']][1:]):.2f}" for k, x in bad.items())
            if r:
                print(f"| {dom}, {version} | {len(r)} | {len(bad)} | "
                      f"{sum(x['passes'] is not None for x in bad.values())} | "
                      f"{sum(x['passes'] is None for x in bad.values())} | {which} |")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"table": table, "choices": choices, "final": final, "row": row}[cmd](*a) if cmd not in (
        "around", "both") else main(cmd, *a)
