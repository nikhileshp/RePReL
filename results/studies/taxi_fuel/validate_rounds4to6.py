"""Validation of the candidates of rounds 4 to 6 for drop; rounds 1 to 3 are in ours/validation.json.
SET=no_loop_rounds: the same for no_loop_rounds/, with fixed_prompt_scores/."""
import multiprocessing as mp
import os
import re
from pathlib import Path

from reprel.rddl import prompt_ablation as pa
from reprel.rddl import same_no_feedback as nf

sv, gr, gt = nf.sv, nf.gr, nf.gt
D, OP = "taxifuel", "drop"
HOME = Path("results/studies/taxi_fuel")
SET = os.environ.get("SET", "rounds4to6")
DIR = HOME / ("ours" if SET == "rounds4to6" else "fixed_prompt_scores")
F = DIR / f"validation_{SET}.json"


def hist(n: int) -> list[dict]:
    return [h for h in pa.history(HOME / SET, D, OP, "through", n) if nf.works(h)]


if __name__ == "__main__":
    nf.sr.use("through")
    res = sv.read(F)
    sv.TRAIN[OP] = gr.training(D, OP)
    env = gr.test_env(D, OP, sv.VALIDATION[D])
    nf.CASES[OP] = env, gr.test_starts(
        env, sv.HOME / "validation" / f"starts_{D}_{OP}.json"), gt.HORIZON
    todo = [(D, n, OP, h) for n in range(5) for h in hist(n) if h["round"] > 3]
    with mp.get_context("fork").Pool(4, maxtasksperchild=4) as p:
        for k, r in p.imap_unordered(nf._validate, todo):  # noqa: SLF001
            res[k] = r
    sv.write(F, res)
    old = sv.read(DIR / "validation.json")
    for n in range(5):
        for h in hist(n):
            if h["round"] > 3:
                c = f"r{h['round']}c{h['index']}"
                code = " ".join(f["code"] for k in ("phi", "psi") for f in h["cand"][k])
                calls = sorted(set(re.findall(r"enough\((?:[^()]|\([^()]*\))*\)", code)))
                print(n, c, h["result"]["unsafe"], round(h["result"]["uncovered_share"], 3),
                      res[f"{n}|{OP}|{c}"]["done"], calls)
        print(n, "best of 1 to 3", max(v["done"] for k, v in old.items() if k.startswith(f"{n}|{OP}")))
