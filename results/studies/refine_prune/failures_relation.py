"""Whole-task success of the picks against their safety and size (python, from the repository root)."""

import json, numpy as np
from scipy.stats import rankdata

P = "results/studies/refine_prune/proposals/"
tab = json.load(open(P + "table.json"))["runs"]
for d in ("blocksworld", "craftworld", "dungeon", "goldminer", "minigrid"):
    w = json.load(open(P + f"failures/{d}.json"))
    t = json.load(open(P + f"test/{d}.json"))
    print(
        d,
        "mismatch",
        sum(abs(r["done"] - t[m][s]["zero"][str(k)]) > 1e-9 for m, s, k, r in w["task"]),
    )
    for side in ("with", "without"):
        R = [r for m, s, k, r in w["task"] if m.startswith(side + "_")]
        print(
            "  ",
            side,
            {h: round(np.mean([r[h] for r in R]), 3) for h in ("done", "unseen", "failed", "slow")},
        )
    if d == "goldminer":
        for op in ("get", "reach", "mine"):
            for side in ("with", "without"):
                for s in ("6x6", "8x8"):
                    q = sorted(
                        (m, z)
                        for m, o, ss, z in w["ops"]
                        if o == op and ss == s and m.startswith(side + "_")
                    )
                    print(
                        "    ",
                        op,
                        side,
                        s,
                        "twice/unseen",
                        [(round(z["twice"], 2), round(z["unseen"], 2)) for _, z in q],
                        "states",
                        [r["states"] for r in tab[f"goldminer/{op}"][side].values()]
                        if s == "6x6"
                        else "",
                    )
# within-side relation: run level
rows = []
for d in ("taxi", "boxworld", "blocksworld", "craftworld", "dungeon", "goldminer", "minigrid"):
    t = json.load(open(P + f"test/{d}.json"))
    ops = [o for o in tab if o.startswith(d + "/")]
    for side in ("with", "without"):
        for n in range(5):
            m = f"{side}_{n}"
            if m not in t:
                continue
            rr = [
                {str(k).replace("run", ""): v for k, v in tab[o][side].items()}.get(str(n))
                for o in ops
            ]
            if None in rr:
                print("missing", m, d)
                continue
            rows.append(
                (
                    d,
                    side,
                    n,
                    sum(r["safe"] for r in rr),
                    len(rr),
                    np.mean([r["uncovered"] for r in rr]),
                    np.mean([np.log(r["states"]) for r in rr]),
                    np.mean([np.mean(list(v["zero"].values())) for v in t[m].values()]),
                    np.mean([np.mean(list(v["few"].values())) for v in t[m].values()]),
                )
            )
print(
    [
        (r[:5], round(r[5], 3), round(r[6], 1), round(r[7], 2), round(r[8], 2))
        for r in rows
        if r[0] in ("taxi", "boxworld", "craftworld", "blocksworld", "goldminer")
    ]
)
rng = np.random.default_rng(0)


def pooled(i, j, by):
    g = {}
    for r in rows:
        g.setdefault(tuple(r[k] for k in by), []).append(r)
    X = []
    Y = []
    for v in g.values():
        X += [(rankdata([r[i] for r in v]) - (len(v) + 1) / 2) / len(v)]
        Y += [(rankdata([r[j] for r in v]) - (len(v) + 1) / 2) / len(v)]
    f = lambda ys: np.corrcoef(np.concatenate(X), np.concatenate(ys))[0, 1]
    c = f(Y)
    null = [f([rng.permutation(y) for y in Y]) for _ in range(5000)]
    return round(c, 2), round(np.mean(np.abs(null) >= abs(c)), 3)


for i, n in ((3, "safe ops"), (5, "uncovered"), (6, "log states")):
    for j, z in ((7, "zero"), (8, "few")):
        print(n, z, "within domain+side", pooled(i, j, (0, 1)))
doms = sorted({r[0] for r in rows})


def fit(rs, j, size):
    # each run weighted so that every domain and side counts the same
    n = {}
    for r in rs:
        n[r[0], r[1]] = n.get((r[0], r[1]), 0) + 1
    X = [
        [float(r[0] == d) for d in doms] + [float(r[1] == "with")] + ([r[6]] if size else [])
        for r in rs
    ]
    w = np.sqrt([1 / n[r[0], r[1]] for r in rs])
    return np.linalg.lstsq(np.array(X) * w[:, None], np.array([r[j] for r in rs]) * w, rcond=None)[
        0
    ][len(doms) :]


groups = {}
for r in rows:
    groups.setdefault(r[:2], []).append(r)
for j, z in ((7, "zero"), (8, "few")):
    for size in (0, 1):
        b = [
            fit([v[k] for v in groups.values() for k in rng.integers(0, len(v), len(v))], j, size)
            for _ in range(3000)
        ]
        print(
            "FIT",
            z,
            "with log states" if size else "side only",
            np.round(fit(rows, j, size), 3),
            np.round(np.percentile(b, [1.25, 98.75], axis=0).T, 3).tolist(),
        )
