"""Strict zero-shot success of further proposer candidates (picked by success on a held-out
training map), and of Ours under other ways to read the action off the training table:
  mean_q   highest mean training Q* (the protocol of taxi_zeroshot_ties)
  votes    the abstract action optimal in the most training members of the abstract state;
           equal counts: the first in order, the highest mean Q*, or random at every visit

    uv run python -m reprel.rddl.taxi_rule2   # -> results/taxi/runs/zero_shot/zeroshot_rule2.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .taxi_exact import OUT
from .taxi_generalize import candidates, keys_of, test_rows
from .taxi_zeroshot_ties import SETS, evaluate
from .zeroshot_ties import tie_success

TOL = 1e-6
RULE2 = {"pickup": [(1, 3)], "drop": []}  # (round, index)


def votes(cand: dict, rows: list, data: dict) -> dict[tuple, Counter]:
    xs, bs = keys_of(cand, rows, data["model"])
    out: dict[tuple, Counter] = defaultdict(Counter)
    for k, (i, _p, a, key) in enumerate(rows):
        q = data["q"][key].q[i]
        out[xs[k]][bs[k]] += max(q.values()) - q[a] <= TOL
    return out


def by_votes(mdp: tf.TestMDP, count: dict, q: dict, tie: str) -> dict:
    choice = {}
    for s in mdp.states:
        c = count.get(mdp.x[s])
        if not c:
            continue
        top = [b for b in sorted(c) if c[b] == max(c.values())]
        if tie == "first":
            top = top[:1]
        elif tie == "mean_q":
            top = [max(top, key=lambda b: q[(mdp.x[s], b)])]
        choice[s] = [(s2, t or s2 not in mdp.x, bool(t and r > 0))
                     for b in top for _a, s2, r, t in sorted(mdp.acts[s].get(b, []))]
    return tie_success(choice, mdp.states, tf.MAX_STEPS)


def main() -> int:
    res: dict = {}
    for op in ("pickup", "drop"):
        rows, data = tp.load_rows(op)
        cands = {"Ours": next(c for n, c in candidates(op).items() if n.startswith("Haiku"))}
        for r, k in RULE2[op]:
            f = OUT / "proposals/main" / op / f"r{r}" / f"answer_{op}.json"
            cands[f"r{r}c{k}"] = json.loads(f.read_text())["candidates"][k]
        for n, c in cands.items():
            sc, q, count = tp.score(op, c, rows, data), tf.train_values(c, rows, data), votes(c, rows, data)
            ent = res.setdefault(op, {})[n] = {
                "abstract_states": sc["abstract_states"], "unsafe": sc["unsafe"], "sets": {}}
            sides = {"train": (rows, data), **{s: test_rows(op, s) for s in SETS}}
            for s, (r_, d_) in sides.items():
                mdp = tf.TestMDP(c, r_, d_)
                ent["sets"][s] = {"mean_q": evaluate(mdp, q), **{
                    f"votes_{t}": by_votes(mdp, count, q, t) for t in ("first", "mean_q", "random")}}
                print(op, n, sc["abstract_states"], sc["unsafe"], s, {
                    k: round(v["success_random"], 4) for k, v in ent["sets"][s].items()},
                    "cov", round(ent["sets"][s]["mean_q"]["coverage"], 3), flush=True)
    (OUT / "runs/zero_shot/zeroshot_rule2.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
