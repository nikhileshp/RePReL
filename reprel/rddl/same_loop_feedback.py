"""Rounds 2 and 3 of the saved LLM runs again, with a loop of the policy in the feedback
(results/studies/loop_feedback/PLAN.md).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 SAME_PROPOSALS=proposals_v2 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_loop_feedback show DOMAIN OP RUN     # the prompt of round 2, no LLM
    python -m reprel.rddl.same_loop_feedback run [jobs]             # 60 Haiku calls; resumes
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import shutil
import sys
from pathlib import Path

import numpy as np

from . import grid_propose as gp
from . import grid_run as gr
from . import grid_task as gt
from . import prompt_ablation as pa
from . import same_prompt as sp
from . import same_run as sr

HOME = Path("results/studies/loop_feedback")
SAVED = sr.HOME / "proposals_v2"
OUT = HOME / "proposals"
VERSION, DOMAINS = "through", ("goldminer", "minigrid")
STARTS, SEEDS, SHOWN = 60, 3, 4


def find_loop(dom: str, op: str, cand: dict) -> list[tuple[int, int]] | None:
    """The shortest loop, as (member, row taken), of the greedy policy on the training maps that
    takes an action that is not optimal."""
    train = sp.train_of(dom, op)
    code = gp.candidate_code(cand)
    v, env, eps, best = gr.Values(train, code), train.env, train.episodes(), None
    order = np.random.default_rng(0).permutation(len(eps))[:STARTS]
    for s in range(SEEDS):
        for k in order:
            rng, m, at, path = random.Random(1000 * s + int(k)), eps[k], {}, []
            for t in range(200):
                if m >= train.n:  # not in the training data, so without Q-values to show
                    break
                if m in at:
                    loop = path[at[m]:]
                    wrong = any(not train.row_opt[train.first[a] + r] for a, r in loop)
                    if wrong and (best is None or len(loop) < len(best)):
                        best = loop
                    break
                at[m] = t
                q = [round(v.q0[p], 9) if p < v.seen else None for p in v.pairs(env, m)]
                top = max((x for x in q if x is not None), default=None)
                if top is None:
                    break
                r = rng.choice([r for r, x in enumerate(q) if x == top])
                path.append((m, r))
                m = env.rows(m)[r][1]
                if m < 0:
                    break
    return best


def loop_text(dom: str, op: str, run: Path) -> str:
    """The paragraph on the loop; empty if no earlier candidate loops."""
    train = sp.train_of(dom, op)
    for h in gp.history(run, f"{dom}_{op}"):
        if "error" in h["result"]:
            continue
        loop = find_loop(dom, op, h["cand"])
        if loop is None:
            continue
        code = gp.candidate_code(h["cand"])
        names = [f["name"] for f in h["cand"].get("phi", [])]
        some = []
        for m, r in loop[:SHOWN]:
            x = sp._state(train, m)  # noqa: SLF001
            opt = train.row_opt[train.first[m]:train.first[m + 1]]
            i = sum(bool(o) == bool(opt[r]) for o in opt[:r])
            some.append(json.dumps({"abstract state": f"{names} = {code(train.env, m)[0]}", **x,
                                    "action taken": x["optimal" if opt[r] else "not optimal"][i]}))
        return "\n".join([
            "", f"A loop of candidate r{h['round']}c{h['index']}: on a training map the policy that "
            "takes the best abstract action of every abstract state comes back to the same state "
            f"after {len(loop)} step{'s' * (len(loop) > 1)} and never ends the subtask. "
            + ("Its states" if len(loop) <= SHOWN else f"Its first {SHOWN} states")
            + ", in order, with the action taken. At least one action taken is not optimal: the "
            "features must tell its state apart from the states where that action is optimal.",
            *some]) + "\n"
    return ""


def prompt(dom: str, op: str, run: Path) -> str:
    return sp.prompt(dom, op, VERSION, run) + loop_text(dom, op, run)


def chain(job: tuple) -> str:
    dom, op, n = job
    sp.use(VERSION)
    run, name = OUT / dom / op / VERSION / f"run{n}", f"{dom}_{op}"
    try:
        if not (run / "r1").exists():
            shutil.copytree(SAVED / dom / op / VERSION / f"run{n}" / "r1", run / "r1")
        for r in (2, 3):
            rd = run / f"r{r}"
            if (rd / f"scores_{name}.json").exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            text = prompt(dom, op, run)
            (rd / f"prompt_{name}.txt").write_text(text)
            ans = pa.ask(text, rd, name)
            (rd / f"answer_{name}.json").write_text(json.dumps(ans, indent=1))
            res = [sp.score(dom, op, c) for c in ans["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def main(argv: list[str]) -> int:
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    if argv[0] == "show":
        dom, op, n = argv[1:]
        sp.use(VERSION)
        old = SAVED / dom / op / VERSION / f"run{n}"
        tmp = HOME / "show"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(old / "r1", tmp / "r1")
        old_text = (old / "r2" / f"prompt_{dom}_{op}.txt").read_text()
        print("same prompt as the saved run apart from the loop:",
              sp.prompt(dom, op, VERSION, tmp).strip() == old_text.strip())
        print(loop_text(dom, op, tmp) or "NO LOOP")
        shutil.rmtree(tmp)
        return 0
    ops = [(d, o) for d in DOMAINS for o in gt.OPS[d]]
    for d, o in ops:
        sp.train_of(d, o)  # before the fork
    with mp.get_context("fork").Pool(int(argv[1]) if len(argv) > 1 else 6,
                                     maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, [(d, o, n) for n in range(5) for d, o in ops]):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
