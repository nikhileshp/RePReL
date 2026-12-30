"""Zero-shot success on the new test maps, all domains (PLAN.md). Rules: now (rule so far),
now-fewest, held (validation, safe candidates first). D2L: greedy8, exact8, held.

    PYTHONPATH=. python results/studies/validation/summary.py
"""
import json
from pathlib import Path

import numpy as np

H = Path("results/studies/validation")
GRID = {"goldminer": "Gold Miner", "craftworld": "CraftWorld", "minigrid": "MiniGrid",
        "dungeon": "Dungeon World", "office": "Office"}
read = lambda f: json.loads(f.read_text())  # noqa: E731
rng = np.random.default_rng(0)


def grid(home, d):  # noqa: ANN001, ANN201
    f = home / "test" / f"{d}_zero.json"
    p = home / "test" / f"{d}_zero_picks.json"
    if not (f.exists() and p.exists()):
        return None
    res, P = read(f), read(p)
    out = {}
    for name, rule in (("now", "now"), ("fewest", "now-fewest"), ("held", "held3")):
        runs = []
        for n in range(5):  # a run without a working candidate counts as 0
            i = P.get(f"{rule}_{n}")
            by = {}
            for k, r in res.items():
                m, t, s = k.split("|")
                if m == i:
                    by.setdefault(t, []).append(r["done"])
            if i and (len({len(x) for x in by.values()}) != 1 or len(by) != len({
                    k.split("|")[1] for k in res})):
                return None
            runs.append(np.mean([np.mean(x) for x in by.values()]) if i else 0.0)
        out[name] = np.array(runs)
    return out


def exact(d, sets, picks):  # noqa: ANN001, ANN201
    fs = [H / "test" / f"{d}_through_{t}.json" for t in sets]
    if not all(f.exists() for f in [*fs, H / "test" / picks]):
        return None
    P = read(H / "test" / picks)
    out = {}
    for name, rule in (("now", "now"), ("fewest", "now-fewest"), ("held", "held-safe")):
        out[name] = np.array([np.mean([[read(f)[f"{P[f'{rule}_{n}']['id']}|{s}"] for s in range(5)]
                                       for f in fs]) if f"{rule}_{n}" in P else 0.0
                              for n in range(5)])
    return out


def d2l(d):  # noqa: ANN001, ANN201
    f = H / "d2l" / f"test_{d}.json"
    if not f.exists():
        return {}
    by = {}
    for k, x in read(f).items():
        i, t, _ = k.split("|")
        by.setdefault(i, {}).setdefault(t, []).append(x)
    return {r: (i, np.mean([np.mean(x) for x in by[i].values()]))
            for r, i in read(H / "d2l" / f"picks_{d}.json").items() if i in by}


D = {GRID[d]: (d, grid(H, d)) for d in GRID}
D["Box World"] = ("boxworld", exact("boxworld", ("three_new", "four_new", "ten_new"),
                                    "boxworld_through_new_picks.json"))
D["Taxi"] = ("taxi", exact("taxi", ("six_walls_2p",), "taxi_through_picks.json"))
D["Gold Miner, 40 validation maps"] = (None, grid(H / "goldminer_40", "goldminer"))
print("| | LLM: rule so far | LLM: fewest states | LLM: validation "
      "| D2L: greedy | D2L: exact | D2L: validation |\n|" + "---|" * 7)
for name, (d, x) in D.items():
    y = d2l(d) if d else {}
    print(f"| {name} | " + " | ".join(
        [f"{x[r].mean():.2f}" if x else "-" for r in ("now", "fewest", "held")]
        + [f"{y[r][1]:.2f}" if r in y else "-" for r in ("greedy8", "exact8", "held")]) + " |")
seven = [x for n, (d, x) in D.items() if d and x]
for r, base in (("held", "now"), ("held", "fewest")):
    d = [x[r] - x[base] for x in seven]
    b = np.mean([[v[rng.integers(0, 5, 5)].mean() for _ in range(10000)] for v in d], 0)
    print(f"{r} minus {base}, {len(d)} domains: {np.mean(d):+.3f}",
          np.quantile(b, [.025, .975]).round(3), [round(float(v.mean()), 3) for v in d])
for name, (_, x) in D.items():
    if x:
        print(name, {r: v.round(2).tolist() for r, v in x.items()})
print({name: d2l(d) for name, (d, _) in D.items() if d and d2l(d)})
