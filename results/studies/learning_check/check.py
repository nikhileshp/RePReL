"""The learning check of PLAN.md, measured only: which picks would change? Training maps only.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_check/check.py VERSION DOMAIN     # around or both
    python results/studies/learning_check/check.py table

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
import loop_free as lf  # noqa: E402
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
    table() if sys.argv[1] == "table" else main(*sys.argv[1:])
