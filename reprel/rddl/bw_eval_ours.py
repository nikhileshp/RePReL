"""Ours (stage-2 LLM features, bw_propose) in the Box World zero-shot / few-shot protocol of
``bw_eval`` (same training set, held-out sets, seeds, checkpoints, warm / cold Q-learning).

Selection (Nick, Dec 21): unlock = the Dec 14 rule (0 unsafe, mean Q* dev <= 0.05, fewest
states); pick_key = no candidate passes the deviation bound, so "safe first, then fewest
states" (0 unsafe, fewest abstract states; deviation reported, not a filter).

Nick, Dec 22: "features should not solve problem". SOLVES are the features that repeat the
L-shaped route check from each neighbouring cell; candidates with one are excluded, which removes
the 449-state r14c2 that was pick_key's Ours until then (EXCLUDED_OURS; results in eval_ours). No
allowed pick_key candidate has 0 unsafe, so the usual ranking (taxi_propose.rank_key) decides:
the smallest share of unsafe abstract states.

    uv run python -m reprel.rddl.bw_eval_ours --seeds 5     # -> eval_ours_rule
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import bw_eval as be
from . import bw_propose as bp
from . import taxi_v1_propose as tp

PROPOSER = be.OUT / "proposals/main"
SOLVES = {"nbr_lclear", "nbr_lx", "nbr_lx2", "nbr_lx2_cap1"}
EXCLUDED_OURS = (14, 2)


def candidates(op: str) -> list[dict]:
    out = []
    for f in sorted(PROPOSER.glob(f"{op}/r*/scores_{op}.json"),
                    key=lambda p: int(p.parent.name[1:])):
        ans = json.loads((f.parent / f"answer_{op}.json").read_text())["candidates"]
        for k, r in enumerate(json.loads(f.read_text())):
            out.append({"round": int(f.parent.name[1:]), "index": k, "cand": ans[k], "result": r})
    return out


def solves(cand: dict) -> bool:
    return any(f["name"] in SOLVES for f in cand.get("phi", []))


def excluded_ours() -> dict:
    return next(h for h in candidates("pick_key") if (h["round"], h["index"]) == EXCLUDED_OURS)


def select(op: str) -> dict:
    """unlock: Dec 14 rule; pick_key: 0 unsafe, then fewest abstract states (Nick, Dec 21), else
    the smallest unsafe share. Candidates that solve the problem are excluded (Dec 22)."""
    allowed = [h for h in candidates(op) if not solves(h["cand"])]
    ok = [h for h in allowed if "error" not in h["result"] and h["result"]["unsafe"] == 0]
    if op == "pick_key" and not ok:
        return min(allowed, key=tp.rank_key)
    if op == "unlock":
        ok = [h for h in ok if h["result"]["mean_dev"] <= tp.DEV_MAX]
    if not ok:
        raise ValueError(f"{op}: no candidate meets the selection rule")
    return min(ok, key=lambda h: (h["result"]["abstract_states"], h["result"]["abstract_actions"],
                                  h["result"]["mean_dev"], h["round"], h["index"]))


def ours(op: str, sel: dict) -> be.Method:
    phis = [tp.compile_fn(f["code"]) for f in sel["cand"].get("phi", [])]
    psis = [tp.compile_fn(f["code"]) for f in sel["cand"].get("psi", [])]
    cache: dict[tuple, dict] = {}

    def cv(d: be.Data, i: int) -> dict:
        v = cache.get((d.name, i))
        if v is None:
            v = cache[(d.name, i)] = tp.code_view(bp.view(d.model.states[i]))
        return v

    def phi(d: be.Data, i: int, x: str) -> tuple:
        v = cv(d, i)
        return tuple(f(v, x) for f in phis)

    def psi(d: be.Data, i: int, x: str, a: str, j: int) -> tuple:
        v, av = cv(d, i), bp.action_view(a)
        return (av["name"],) + tuple(g(v, x, av) for g in psis)

    names = ([f["name"] for f in sel["cand"].get("phi", [])],
             [f["name"] for f in sel["cand"].get("psi", [])])
    return be.Method("ours", phi, psi, f"Haiku r{sel['round']}c{sel['index']}: phi {names[0]}, "
                     f"psi {names[1]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tests", default=",".join(be.TESTS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(be.OUT / "runs/few_shot/eval_ours_rule"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = be.load(be.TRAIN)
    tests = {n: be.load(n) for n in a.tests.split(",")}
    res = {"checkpoints": be.CHECKPOINTS, "seeds": a.seeds, "protocol": "reprel.rddl.bw_eval",
           "methods": {"ours": {}}}
    for op in be.OPS:
        sel = select(op)
        m = ours(op, sel)
        table, st = be.train(m, tr, op)
        st.update({"variables": m.variables, "selection": {
            "round": sel["round"], "index": sel["index"],
            **{k: sel["result"][k] for k in ("abstract_states", "abstract_actions", "unsafe",
                                              "mean_dev", "max_loss")}}})
        st["train"] = be.test(m, table, tr, op)
        init = be.q_init(m, tr, op)
        q0 = float(np.mean(list(init.values()))) if init else 0.0
        st["fewshot"] = {}
        for tn, td in tests.items():
            st[tn] = be.test(m, table, td, op)
            env = be.env_of(m, td, op)
            st["fewshot"][tn] = {mode: [be.fewshot(init if mode == "warm" else {}, env, s, q0)
                                        for s in range(a.seeds)] for mode in ("warm", "cold")}
            print("ours", op, tn, {k: round(v, 3) for k, v in st[tn].items()},
                  "warm", np.round(np.mean(st["fewshot"][tn]["warm"], 0), 2).tolist(),
                  "cold", np.round(np.mean(st["fewshot"][tn]["cold"], 0), 2).tolist(),
                  f"{time.time() - t0:.0f}s", flush=True)
        res["methods"]["ours"][op] = st
        (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
