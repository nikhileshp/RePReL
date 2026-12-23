"""Box World: re-score every proposer candidate on D_o (sampled transitions, learned Q) and
compare the picks of the selection rules with the exact-model picks.

    python -m reprel.rddl.bw_sampled_select --learned results/boxworld/models/train/sampled/learned_s0.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from . import bw_propose as bp
from . import taxi_v1_propose as tp
from .bw_eval_ours import candidates, solves


def sampled_rows(op: str, learned: dict, legal: dict) -> list[tuple]:
    rows = []
    for key, oq in learned.items():
        if not key.startswith(op + "("):
            continue
        p = key[key.index("(") + 1:-1]
        for i in oq.states:
            if set(legal[i]) - set(oq.q[i]):  # not every applicable action tried here
                continue
            for a in oq.q[i]:
                rows.append((i, p, a, key))
    return rows


def pick(op: str, hs: list[dict], res: dict, rule: str) -> str | None:
    allowed = [h for h in hs if not solves(h["cand"])]
    r = lambda h: res[(h["round"], h["index"])]  # noqa: E731
    ok = [h for h in allowed if "error" not in r(h) and r(h)["unsafe"] == 0]
    if rule == "dev":
        ok = [h for h in ok if r(h)["mean_dev"] <= tp.DEV_MAX]
    if not ok:
        good = [h for h in allowed if "error" not in r(h)]
        h = min(good, key=lambda h: (r(h)["unsafe_share"], r(h)["abstract_states"]))
        return f"r{h['round']}c{h['index']} (none safe)"
    h = min(ok, key=lambda h: (r(h)["abstract_states"], r(h)["abstract_actions"], r(h)["mean_dev"],
                               h["round"], h["index"]))
    return f"r{h['round']}c{h['index']}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--learned", required=True)
    ap.add_argument("--which", default="q_replay")
    a = ap.parse_args(argv)
    saved = pickle.load(open(a.learned, "rb"))
    learned, legal = saved[a.which], saved["legal"]
    report = {}
    for op in ("pick_key", "unlock"):
        rows_x, data_x = bp.load_rows(op)
        rows_s = sampled_rows(op, learned, legal)
        data_s = {"model": data_x["model"], "q": learned}
        hs = candidates(op)
        ex, sa = {}, {}
        for h in hs:
            k = (h["round"], h["index"])
            ex[k] = bp.score(op, h["cand"], rows_x, data_x)
            sa[k] = bp.score(op, h["cand"], rows_s, data_s)
        f = lambda d: {x: d[x] for x in ("abstract_states", "unsafe", "mean_dev")} if "error" not in d else d  # noqa: E731
        changed = [{"cand": f"r{k[0]}c{k[1]}", "exact": f(ex[k]), "sampled": f(sa[k])} for k in ex
                   if "error" not in ex[k] and (ex[k]["unsafe"], ex[k]["abstract_states"])
                   != (sa[k]["unsafe"], sa[k]["abstract_states"])]
        report[op] = {"rows_exact": len(rows_x), "rows_sampled": len(rows_s), "candidates": len(hs),
                      "changed_unsafe_or_states": len(changed),
                      "pick_dev": [pick(op, hs, ex, "dev"), pick(op, hs, sa, "dev")],
                      "pick_smallest_safe": [pick(op, hs, ex, "safe"), pick(op, hs, sa, "safe")],
                      "changed": changed[:30]}
        print(op, json.dumps({k: v for k, v in report[op].items() if k != "changed"}), flush=True)
    Path(a.learned).with_name(Path(a.learned).stem + "_selection.json").write_text(
        json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    from reprel.rddl import bw_sampled_select as _m

    raise SystemExit(_m.main())
