"""python results/studies/learning_rate/summary.py choose|test: the tables of RESULT.md."""

import json
import sys
from pathlib import Path

import numpy as np

HOME = Path(__file__).parent
DOMAINS = ("minigrid", "dungeon", "craftworld", "goldminer", "boxworld", "office", "taxi")
SETTINGS = ("0.1", "0.01", "shrink")


def curves(f: Path) -> dict:
    """(method, setting, start) -> array [run and seed and maps, checkpoint]."""
    out: dict = {}
    for k, r in json.loads(f.read_text()).items():
        m, _, _, c, start, _ = k.split("|")
        out.setdefault((m, c, start), []).append(r)
    return {k: np.array(v) for k, v in out.items()}


def choose() -> None:
    per = {c: [] for c in SETTINGS}
    print("| domain | method | start | " + " | ".join(SETTINGS) + " |\n|---|---|---|---|---|---|")
    for d in DOMAINS:
        x = curves(HOME / "choose" / f"{d}.json")
        for m in ("llm", "d2l"):
            v = [x[m, c, "warm"][:, 1:].mean() for c in SETTINGS]
            for c, y in zip(SETTINGS, v, strict=True):
                per[c].append(y)
            print(f"| {d} | {m} | {x[m, '0.1', 'warm'][:, 0].mean():.3f} | "
                  + " | ".join(f"{y:.3f}" for y in v) + " |")
    print("| **mean of 14** | | | " + " | ".join(f"**{np.mean(per[c]):.3f}**" for c in SETTINGS)
          + " |")
    for k, name in ((0, "LLM"), (1, "D2L")):
        print(f"| mean, {name} | | | " + " | ".join(
            f"{np.mean(per[c][k::2]):.3f}" for c in SETTINGS) + " |")
    print("| lowest pair | | | " + " | ".join(f"{min(per[c]):.3f}" for c in SETTINGS) + " |")


if __name__ == "__main__":
    choose()
