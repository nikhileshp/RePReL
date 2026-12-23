"""Strict zero-shot success of further proposer candidates (picked by success on a held-out
training map) next to Ours, under two ways to choose the action of an abstract state:
  least_loss  bw_eval.train (the protocol of bw_zeroshot_ties)
  votes       the abstract action optimal in the most training members (equal counts: random)
  *_available the highest mean training Q* / most votes among the abstract actions that exist in
              the current state (Taxi's protocol); least_loss and votes fix one action per
              abstract state and fail where it does not exist

    uv run python -m reprel.rddl.bw_rule2   # -> results/boxworld/runs/zero_shot/zeroshot_rule2.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from . import bw_eval as be
from .bw_eval_ours import candidates, ours, select
from .bw_zeroshot_ties import evaluate
from .zeroshot_ties import tie_success

RULE2 = {"unlock": [(1, 1)], "pick_key": [(10, 0)]}  # (round, index)


def vote_counts(m: be.Method, data: be.Data, op: str) -> dict[tuple, Counter]:
    count: dict[tuple, Counter] = defaultdict(Counter)
    for key, x, i, a, j in be.rows_of(data, op):
        count[m.phi(data, i, x)][m.psi(data, i, x, a, j)] += be._loss(data, key, i, a) <= be.TOL
    return count


def available(m: be.Method, value: dict, data: be.Data, op: str) -> dict:
    """value: {(abstract state, abstract action): number}; the best existing action, equal: random."""
    acts: dict[tuple, list] = defaultdict(list)
    x_of: dict[tuple, tuple] = {}
    for key, x, i, a, j in be.rows_of(data, op):
        x_of[(key, i)] = m.phi(data, i, x)
        acts[(key, i)].append((m.psi(data, i, x, a, j), key, j))
    choice = {}
    for s, moves in acts.items():
        have = [(value[(x_of[s], b)], k, j) for b, k, j in moves if (x_of[s], b) in value]
        choice[s] = [((k, j), bool(data.beta[k][j]) or (k, j) not in acts, bool(data.beta[k][j]))
                     for v, k, j in have if v >= max(h[0] for h in have) - be.TOL]
    return tie_success(choice, list(acts), be.MAX_STEPS)


def main() -> int:
    sets = {be.TRAIN: be.load(be.TRAIN), **{n: be.load(n) for n in be.TESTS}}
    res: dict = {}
    for op in be.OPS:
        picks = [("Ours", select(op))] + [
            (f"r{r}c{k}", next(h for h in candidates(op) if (h["round"], h["index"]) == (r, k)))
            for r, k in RULE2[op]]
        for n, sel in picks:
            m = ours(op, sel)
            table, st = be.train(m, sets[be.TRAIN], op)
            count = vote_counts(m, sets[be.TRAIN], op)
            top = {s: {b for b, c in cs.items() if c == max(cs.values())} for s, cs in count.items()}
            q = be.q_init(m, sets[be.TRAIN], op)
            flat = {(s, b): c for s, cs in count.items() for b, c in cs.items()}
            ent = res.setdefault(op, {})[n] = {**st, "sets": {}}
            for s, data in sets.items():
                r = evaluate(m, table, top, data, op)
                r["success_votes_random"] = r.pop("success_random_equal_q")
                r["mean_q_available"] = available(m, q, data, op)
                r["votes_available"] = available(m, flat, data, op)
                ent["sets"][s] = r
                print(op, n, st, s, {k: round(r[k], 4) for k in
                                     ("success_random", "success_first_move", "success_votes_random",
                                      "coverage", "seen")},
                      "available: mean_q", round(r["mean_q_available"]["success_random"], 4),
                      "votes", round(r["votes_available"]["success_random"], 4), flush=True)
    (be.OUT / "runs/zero_shot/zeroshot_rule2.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
