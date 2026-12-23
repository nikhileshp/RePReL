"""Q* closeness of each abstraction on the training maps: epsilon-a* and mean Q* deviation.

For every abstract state x (members = ground (grounding, state) pairs), take the abstract
action b available in all members that minimises
    eps(x, b) = max( max_s [V*(s) - Q*(s, b)],  max_s Q*(s, b) - min_s Q*(s, b) ),
with Q*(s, b) = best ground action under b in s. eps(x) = 0 means x is a*-irrelevant
(shared optimal action with equal Q*). Reported: max eps over abstract states (the epsilon of
epsilon-a*-irrelevance), mean eps over abstract states, mean eps over ground states, the share
of a*-exact abstract states, and the Dec 14 mean Q* deviation (per state, max over actions of
|Q*(s, a) - mean of its (x, b) group|, averaged over states).

    uv run python -m reprel.rddl.taxi_qdev
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

from .taxi_v1_generalize import OUT, TRAIN, builtin, from_candidate, load, rows_of

CANDS = OUT / "proposals/haiku_candidates"


def qdev(m, data, op: str) -> dict:  # noqa: ANN001
    rows = rows_of(data, op)
    members: dict[tuple, set] = defaultdict(set)
    acts: dict[tuple, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))
    xb = []
    for key, p, i, a, j in rows:
        x, b = m.phi(data, i, p), m.psi(data, i, p, a, j)
        members[x].add((key, i))
        acts[x][b].append((key, i, a))
        xb.append((x, b))
    eps = {}
    for x, by_b in acts.items():
        best = None
        for b, tr in by_b.items():
            if {(k, i) for k, i, _ in tr} != members[x]:
                continue
            qb: dict = {}
            loss = 0.0
            for k, i, a in tr:
                q = data.q[k].q[i]
                qb[(k, i)] = max(qb.get((k, i), -float("inf")), q[a])
                loss = max(loss, max(q.values()) - q[a])
            e = max(loss, max(qb.values()) - min(qb.values()))
            best = e if best is None else min(best, e)
        eps[x] = best if best is not None else float("inf")
    grp: dict[tuple, list] = defaultdict(list)
    for (key, p, i, a, j), g in zip(rows, xb):
        grp[g].append(data.q[key].q[i][a])
    mean = {g: statistics.fmean(v) for g, v in grp.items()}
    dev: dict[tuple, float] = defaultdict(float)
    for (key, p, i, a, j), g in zip(rows, xb):
        dev[(key, i)] = max(dev[(key, i)], abs(data.q[key].q[i][a] - mean[g]))
    finite = [e for e in eps.values() if e != float("inf")]
    return {
        "abstract_states": len(members),
        "eps_max": max(eps.values()),
        "eps_mean_abstract": statistics.fmean(finite) if finite else None,
        "eps_mean_ground": statistics.fmean(eps[x] for x in members for _ in members[x]),
        "a_star_share": sum(e <= 1e-6 for e in eps.values()) / len(eps),
        "mean_q_dev": statistics.fmean(dev.values()),
    }


def main() -> int:
    tr = load(TRAIN)
    out: dict = {}
    for op in ("pickup", "drop"):
        methods = [builtin(n, op) for n in ("none", "dfoci", "refined")]
        methods.append(from_candidate("ours", json.loads((CANDS / f"haiku_{op}.json").read_text())))
        if op == "drop":
            methods.append(from_candidate(
                "ours_minus_straight_clear",
                json.loads((CANDS / "haiku_pruned_drop.json").read_text())))
        for m in methods:
            r = qdev(m, tr, op)
            out.setdefault(m.name, {})[op] = r
            print(m.name, op, {k: (round(v, 3) if isinstance(v, float) else v)
                               for k, v in r.items()}, flush=True)
        for name, k in (("d2l", 9), ("d2l_k5", 5)):
            from .taxi_v1_d2l import d2l_method
            m = d2l_method(tr, [], op, OUT / "runs/zero_shot/generalize" / "d2l", k=k)
            r = qdev(m, tr, op)
            out.setdefault(name, {})[op] = r
            print(name, op, {k2: (round(v, 3) if isinstance(v, float) else v)
                             for k2, v in r.items()}, flush=True)
    Path(OUT / "runs/zero_shot/qdev.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
