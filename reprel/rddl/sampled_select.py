"""Re-score every Taxi proposer candidate on D_o (sampled transitions) with the learned Q, and
compare with the scores on the exact model: unsafe states, mean Q deviation, and the pick of
each selection rule (0 unsafe -> mean dev <= .05 -> fewest states; smallest safe).

    python -m reprel.rddl.sampled_select --learned results/taxi/models/four_walls_2p/sampled/learned_s0.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from reprel.core.atoms import Atom

from . import taxi_v1_propose as tp
from .taxi_exact import OUT


def trusted_states(data: dict, legal: dict, depth: int) -> set[int]:
    """States of D_o whose learned values do not lean on an unfinished state: every applicable
    action tried there, and no state reached within ``depth`` steps along tried actions has an
    applicable action that was never tried (or was never acted in)."""
    from collections import defaultdict
    tried = defaultdict(set)
    for (i, a) in data:
        tried[i].add(a)
    bad = {i for i in tried if set(legal[i]) - tried[i]}
    frontier = set(bad)
    for _ in range(depth):  # predecessors of bad states become bad
        new = set()
        for (i, a), (j, _r, term) in data.items():
            if not term and (j in frontier or j not in tried) and i not in bad:
                new.add(i)
        bad |= new
        frontier = new
    return set(tried) - bad


def sampled_rows(op: str, learned: dict, legal: dict | None = None,
                 trusted: dict | None = None) -> list[tuple]:
    """Rows of D_o. With ``legal`` (actions the agent saw applicable), keep only states where
    every applicable kept action was tried, so availability of an abstract action is known."""
    keep = tp.ACTIONS_KEPT[op]
    rows = []
    for key, oq in learned.items():
        if not key.startswith(op + "("):
            continue
        p = key[key.index("(") + 1:-1]
        for i in oq.states:
            if legal is not None and {a for a in legal[i] if keep(Atom.parse(a), p)} - set(oq.q[i]):
                continue
            if trusted is not None and i not in trusted[key]:
                continue
            for a in oq.q[i]:
                if keep(Atom.parse(a), p):
                    rows.append((i, p, a, key))
    return rows


def pick(scores: dict, rule: str):  # noqa: ANN201
    ok = {k: v for k, v in scores.items() if "error" not in v}
    safe = {k: v for k, v in ok.items() if v["unsafe"] == 0}
    if rule == "dev":
        c = {k: v for k, v in safe.items() if v["mean_dev"] <= tp.DEV_MAX}
    else:
        c = safe
    if not c:
        return None
    return min(c, key=lambda k: (c[k]["abstract_states"], c[k]["abstract_actions"], c[k]["mean_dev"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--learned", required=True)
    ap.add_argument("--which", default="q_replay")
    ap.add_argument("--complete", action="store_true")
    ap.add_argument("--depth", type=int, default=-1, help="trusted-state depth (-1: off)")
    a = ap.parse_args(argv)
    saved = pickle.load(open(a.learned, "rb"))
    learned = saved[a.which]
    legal = saved["legal"] if a.complete else None
    trusted = None if a.depth < 0 else {k: trusted_states(saved["data"][k], saved["legal"], a.depth)
                                        for k in learned}
    if trusted:
        print("trusted", {k: f"{len(trusted[k])}/{len(learned[k].states)}" for k in learned})
    report = {}
    for op in ("pickup", "drop"):
        rows_x, data_x = tp.load_rows(op)
        data_s = {"model": data_x["model"], "q": learned}
        rows_s = sampled_rows(op, learned, legal, trusted)
        root = OUT / "proposals/main" / op
        ex, sa = {}, {}
        for f in sorted(root.glob(f"r*/answer_{op}.json")):
            for k, c in enumerate(json.loads(f.read_text())["candidates"]):
                name = f"{f.parent.name}c{k}"
                ex[name] = tp.score(op, c, rows_x, data_x)
                sa[name] = tp.score(op, c, rows_s, data_s)
        same_unsafe0 = sum(("error" in ex[n]) or ((ex[n]["unsafe"] == 0) == (sa[n]["unsafe"] == 0)) for n in ex)
        diff = [{"cand": n, "exact": {k: ex[n][k] for k in ("abstract_states", "unsafe", "mean_dev")},
                 "sampled": {k: sa[n][k] for k in ("abstract_states", "unsafe", "mean_dev")}}
                for n in ex if "error" not in ex[n] and (ex[n]["unsafe"] == 0) != (sa[n]["unsafe"] == 0)]
        report[op] = {"rows_exact": len(rows_x), "rows_sampled": len(rows_s),
                      "candidates": len(ex), "same_safe_verdict": same_unsafe0,
                      "pick_dev": [pick(ex, "dev"), pick(sa, "dev")],
                      "pick_smallest_safe": [pick(ex, "safe"), pick(sa, "safe")],
                      "verdict_changes": diff[:20]}
        for r in ("dev", "safe"):
            for nm, sc in (("exact", ex), ("sampled", sa)):
                p_ = pick(sc, r)
                if p_:
                    report[op][f"{r}_{nm}_scores"] = {k: sc[p_][k] for k in ("abstract_states", "unsafe", "mean_dev")}
        print(op, json.dumps({k: v for k, v in report[op].items() if k != "verdict_changes"}), flush=True)
    out = Path(a.learned).with_name(Path(a.learned).stem + ("_complete" if a.complete else "") + (f"_d{a.depth}" if a.depth >= 0 else "") + "_selection.json")
    out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    from reprel.rddl import sampled_select as _m

    raise SystemExit(_m.main())
