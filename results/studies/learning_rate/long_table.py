"""python results/studies/learning_rate/long_table.py [twice]: the runs up to 1M steps on the new
test maps (PLAN.md, fourth addendum), mean over maps, runs and seeds. Success within the normal
limit or, with ``twice``, within twice the plan's steps."""

import json
import sys
from pathlib import Path

import numpy as np

HOME = Path(__file__).parent
DOMAINS = ("minigrid", "craftworld", "goldminer", "dungeon", "office", "boxworld", "taxi")


def main(twice: bool) -> None:
    for part in ("long_llm", "long_ground", "long_d2l", "long_d2l-slack"):
        for start in ("low", "scratch", "warm"):
            rows = []
            for d in DOMAINS:
                f = HOME / part / f"{d}.json"
                res = json.loads(f.read_text()) if f.exists() else {}
                r = {k: [x[int(twice)] if isinstance(x, list) else x for x in v]
                     for k, v in res.items() if k != "steps" and k.split("|")[3] == start}
                if r:
                    m = np.mean(list(r.values()), 0)
                    rows.append((d, len(r), res["steps"], m))
            if rows:
                print(f"\n{part} {start}\n\n| domain | curves | "
                      + " | ".join(f"{s // 1000}k" for s in rows[0][2]) + " |\n"
                      + "|---" * (len(rows[0][2]) + 2) + "|")
                for d, n, _, m in rows:
                    print(f"| {d} | {n} | " + " | ".join(f"{x:.2f}" for x in m) + " |")
                if len(rows) == len(DOMAINS):
                    print("| **mean** | | " + " | ".join(
                        f"{x:.2f}" for x in np.mean([m for *_, m in rows], 0)) + " |")


if __name__ == "__main__":
    main("twice" in sys.argv[1:])
