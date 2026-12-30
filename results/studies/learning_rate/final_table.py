"""python results/studies/learning_rate/final_table.py [llm|d2l] [0|1]: the final test on the new maps
(``final/``) as a table. 0: normal step limit, 1: twice the plan's steps (five grid domains)."""

import json
import sys
from pathlib import Path

import numpy as np

HOME = Path(__file__).parent
DOMAINS = ("minigrid", "dungeon", "craftworld", "goldminer", "boxworld", "office", "taxi")
CASES = (("0.1", "warm"), ("shrink", "warm"), ("shrink", "scratch"))


def table(kind: str, w: int) -> None:
    print("| domain | pick | zero-shot | " + " | ".join(
        f"{n}: last / mean" for n in ("0.1", "shrink", "shrink, from scratch", "no abstraction")) + " |")
    print("|---|---|---|---|---|---|---|")
    total: dict = {}
    for d in DOMAINS:
        f = HOME / "final" / f"{d}.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        picks = json.loads((HOME / "picks" / f"{d}.json").read_text())
        two_ = d not in ("boxworld", "taxi")
        maps = sorted({k.split("|")[1] for k in res})
        for rule in ("now", "held") if kind == "llm" else ("d2l", "d2l-held"):
            names = ([f"llm{n}:" + ",".join(picks[f"{rule}_{n}"].values()) for n in range(5)]
                     if kind == "llm" else ["d2l:" + ",".join(picks[rule].values())])

            def get(c: str, start: str, names=names, maps=maps, res=res) -> np.ndarray | None:
                x = [res.get(f"{n}|{t}|{c}|{start}|{s}") for n in names for t in maps
                     for s in range(5)]
                if any(v is None for v in x):
                    return None
                a = np.array(x, float)  # [job, (checkpoint), (measure)]
                return a[..., w] if two_ else a  # noqa: B023
            z = get("-", "zero")
            if z is None:
                continue
            row = [z.mean()]
            for c in CASES:
                x = get(*c)
                row += [np.nan, np.nan] if x is None else [x[:, -1].mean(), x[:, 1:].mean()]
            g = np.array([[c[w] if two_ else c for c in r] for r in json.loads(
                (HOME / "ground_final" / f"{d}.json").read_text()).values()], float)
            row += [g[:, -1].mean(), g[:, 1:].mean()]
            total.setdefault(rule, []).append(row)
            print(f"| {d} | {rule} | {row[0]:.2f} | " + " | ".join(
                f"{row[i]:.2f} / {row[i + 1]:.2f}" for i in (1, 3, 5, 7)) + " |")
    for rule, rows in total.items():
        m = np.mean(rows, 0)
        print(f"| **mean of {len(rows)}** | {rule} | {m[0]:.2f} | " + " | ".join(
            f"{m[i]:.2f} / {m[i + 1]:.2f}" for i in (1, 3, 5, 7)) + " |")


if __name__ == "__main__":
    table(sys.argv[1] if len(sys.argv) > 1 else "llm", int(sys.argv[2]) if len(sys.argv) > 2 else 0)
