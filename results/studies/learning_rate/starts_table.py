"""python results/studies/learning_rate/starts_table.py: three starts and eight rates on the
validation maps (PLAN.md, third addendum), as tables."""

import json
from pathlib import Path

import numpy as np

HOME = Path(__file__).parent
DOMAINS = ("minigrid", "craftworld", "goldminer", "dungeon", "office", "boxworld", "taxi")
RATES = ("0.5/50", "1/1", "0.1", "0.1/250", "0.1/50", "0.1/10", "0.01", "0.001")
STARTS = ("warm", "low", "scratch")


def curves(dom: str) -> dict:
    """(start, rate, pick, seed) -> success within the normal limit at every checkpoint."""
    out = {}
    for k, r in json.loads((HOME / "starts_validation" / f"{dom}.json").read_text()).items():
        pick, _, rate, start, seed = k.split("|")
        # the first domains were run when ``low`` was called "level"
        out[start.replace("level", "low"), rate, pick, seed] = [
            x[0] if isinstance(x, list) else x for x in r]
    return out


def main() -> None:
    data = {d: curves(d) for d in DOMAINS}
    for d, x in data.items():
        pairs = [(r[0], x["low", *k[1:]][0]) for k, r in x.items() if k[0] == "warm"]
        print(f"step 0, {d}: low = warm in {sum(a == b for a, b in pairs)} of {len(pairs)}")
    for name, part in (("mean of the ten checkpoints", slice(1, None)),
                       ("after 5,000 steps", slice(1, 2)), ("after 50,000 steps", slice(-1, None))):
        print(f"\n{name}\n\n| start | rate | " + " | ".join(DOMAINS) + " | mean | lowest |\n"
              + "|---" * (len(DOMAINS) + 4) + "|")
        for s in STARTS:
            for c in RATES:
                v = [np.mean([r[part] for k, r in x.items() if k[:2] == (s, c)])
                     for x in data.values()]
                print(f"| {s} | {c} | " + " | ".join(f"{y:.3f}" for y in v)
                      + f" | {np.mean(v):.3f} | {min(v):.3f} |")
    print("\nbefore learning: " + ", ".join(
        f"{d} {np.mean([r[0] for k, r in x.items() if k[0] == 'warm']):.3f}"
        for d, x in data.items()))


if __name__ == "__main__":
    main()
