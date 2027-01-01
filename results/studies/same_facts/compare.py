"""Tables of results/studies/same_facts/PLAN.md: success per method, domain and version, and around
minus through with a 95% interval from resampling runs and seeds within each domain.

    python results/studies/same_facts/compare.py [score folder name]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HOME = Path(__file__).parent
DOMS = ("minigrid", "dungeon", "craftworld", "goldminer", "boxworld", "office", "taxi")
METHODS = ("llm", "llm-repeats", "llm-fewest", "greedy", "maxsat", "grl")


def load(version: str, folder: str) -> dict:
    """(mode, method, domain) -> run -> seed -> mean over the test sets."""
    raw, failed = defaultdict(list), defaultdict(set)
    for f in sorted((HOME / version / folder).glob("*.json")):
        dom, _, name = f.stem.partition("_")
        for k, x in json.loads(f.read_text()).items():
            m, *rest = k.split("|")
            if rest == ["failed"]:
                failed[dom].add(int(m.rpartition("_")[2]))
            if rest in (["train"], ["failed"]):
                continue
            mode, seed = rest[-2:]
            x = x[-1] if isinstance(x, list) else x
            x = x["done"] if isinstance(x, dict) else x
            method, _, run = m.rpartition("_") if m.startswith("llm") else (m, "", "0")
            raw[mode, method, dom, int(run), int(seed), name or rest[0]].append(x)
    out = defaultdict(lambda: defaultdict(dict))
    for (mode, method, dom, run, seed, _), x in raw.items():
        out[mode, method, dom][run].setdefault(seed, []).extend(x)
    for (_, method, dom), runs in out.items():
        for r in runs:
            runs[r] = [float(np.mean(v)) for _, v in sorted(runs[r].items())]
        if method.startswith("llm"):  # a run without a working candidate counts as 0
            for r in range(5):
                if r not in runs:
                    print("counted as 0:", version, method, dom, "run", r, file=sys.stderr)
                    runs[r] = [0.0]
    return {k: dict(v) for k, v in out.items()}


def values(runs: dict) -> np.ndarray:
    """One value per LLM run, or per seed of a method with one selection."""
    return np.array(runs[0] if len(runs) == 1 else [np.mean(v) for v in runs.values()])


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else "score"
    data = {v: load(v, folder) for v in ("through", "around")}
    rng = np.random.default_rng(0)
    for mode in ("zero", "warm"):
        print(f"\n{mode}: through / around")
        for m in METHODS:
            row, diff, boot = [], [], []
            for d in DOMS:
                got = [values(data[v][mode, m, d]) if (mode, m, d) in data[v] else None
                       for v in data]
                row.append("/".join("-" if g is None else f"{g.mean():.3f}" for g in got))
                if any(g is None for g in got):
                    continue
                diff.append(got[1].mean() - got[0].mean())
                a, b = (rng.choice(g, (10_000, len(g))).mean(1) for g in got)
                boot.append(b - a)
            lo, hi = np.percentile(np.mean(boot, 0), [2.5, 97.5])
            print(f"{m:12}", *(f"{x:12}" for x in row),
                  f"{np.mean(diff):+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(diff)}")


main()
