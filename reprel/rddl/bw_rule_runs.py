"""pick_key proposer runs with the no-solving rule stated in the prompt (bw_propose --rule): per
run the candidate the usual ranking picks, its strict zero-shot (best_available) and few-shot
(bw_eval.fewshot to 50,000 steps, 5 seeds). READ holds the verdict of reading each pick's code.

    uv run python -m reprel.rddl.bw_rule_runs --list          # picks and their code, no scoring
    uv run python -m reprel.rddl.bw_rule_runs --jobs 9        # -> results/boxworld/runs/few_shot/rule_runs
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from . import bw_eval as be
from . import bw_fewshot_picks as fp
from . import taxi_v1_propose as tp
from .bw_eval_ours import ours, select
from .bw_zeroshot_ties import best_available
from .fewshot_report import report

ROOT = be.OUT / "proposals/rule" / "pick_key"
EXCLUDED: dict[tuple[int, str], str] = {}  # (run, candidate) -> why (read from the code)


def ranked(n: int) -> list[dict]:
    return [h for h in tp.history(ROOT / f"run{n}", "pick_key") if "error" not in h["result"]]


def name(h: dict) -> str:
    return f"r{h['round']}c{h['index']}"


def pick(n: int) -> dict:
    return next(h for h in ranked(n) if (n, name(h)) not in EXCLUDED)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--jobs", type=int, default=9)
    a = ap.parse_args(argv)
    runs = sorted(int(p.name[3:]) for p in ROOT.glob("run*"))
    if a.list:
        for n in runs:
            print(f"== run{n}", [(name(h), h["result"]["abstract_states"], h["result"]["unsafe"],
                                  [f["name"] for f in h["cand"]["phi"]]) for h in ranked(n)])
            for g in ("phi", "psi"):
                for f in pick(n)["cand"].get(g, []):
                    print(f"# run{n} {name(pick(n))} {g} {f['name']}\n{f['code']}")
        return 0
    data = {n: be.load(n) for n in (be.TRAIN, *be.TESTS)}
    picks = {"Ours r10c3, old prompt": select("pick_key"), **{f"run{n} {name(pick(n))}": pick(n)
                                                             for n in runs}}
    res, label = {}, {}
    for k, h in picks.items():
        m = ours("pick_key", h)
        q = be.q_init(m, data[be.TRAIN], "pick_key")
        r = h["result"]
        label[k] = f"{k} ({r['abstract_states']} states, {r['unsafe']} unsafe)"
        res[k] = {"states": r["abstract_states"], "unsafe": r["unsafe"], "mean_dev": r["mean_dev"],
                  "features": [f["name"] for f in h["cand"]["phi"]],
                  "zero_shot": {s: best_available(m, q, d, "pick_key") for s, d in data.items()}}
        print(label[k], {s: (round(z["success_random"], 3), round(z["coverage"], 3))
                         for s, z in res[k]["zero_shot"].items()}, flush=True)
        for s in be.TESTS:
            fp.RUNS[("pick_key", s, label[k])] = (be.env_of(m, data[s], "pick_key"), q,
                                                  float(np.mean(list(q.values()))))
    out = be.OUT / "runs/few_shot/rule_runs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "zeroshot.json").write_text(json.dumps(res, indent=1))
    jobs = [(*k, mode, sd) for k in fp.RUNS for mode in ("warm", "cold") for sd in fp.SEEDS]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        got = dict(pool.imap_unordered(fp.one, jobs, chunksize=1))
    fp_colors(len(picks))
    curves = {"pick_key": {s: {v: {m: [got[("pick_key", s, v, m, sd)] for sd in fp.SEEDS]
                                   for m in ("warm", "cold")} for v in label.values()}
                           for s in be.TESTS}}
    report(curves, fp.STEPS, Path(out), "Box World pick_key: proposer runs with the no-solving rule",
           "Protocol of bw_fewshot_picks. 5 seeds.")
    return 0


def fp_colors(n: int) -> None:
    from . import fewshot_report as fr

    fr.COLORS = (*fr.COLORS, "#c2185b", "#5d4037")[:max(n, 5)]


if __name__ == "__main__":
    raise SystemExit(main())
