"""python results/studies/learning_rate/long_table.py [twice]: the runs up to 1M steps on the new
test maps (PLAN.md, fourth addendum), over maps, runs and seeds. Success within the normal limit
or, with ``twice``, within twice the plan's steps. Every domain has a line with the mean and one
with the median of its curves. "Fell": curves that are below .30 at a checkpoint after one with .30
or more; "low at end": curves below .30 at the last checkpoint."""

import json
import sys
from pathlib import Path

import numpy as np

HOME = Path(__file__).parent
DOMAINS = ("minigrid", "craftworld", "goldminer", "dungeon", "boxworld", "office")
LOW = 0.3


def curves(part: str, dom: str, start: str, twice: bool) -> tuple[list[int], np.ndarray]:
    """The checkpoints and [curve, checkpoint] success."""
    f = HOME / part / f"{dom}.json"
    res = json.loads(f.read_text()) if f.exists() else {"steps": []}
    return res["steps"], np.array([
        [x[int(twice)] if isinstance(x, list) else x for x in v]
        for k, v in res.items() if k != "steps" and k.split("|")[3] == start])


def fell(x: np.ndarray) -> int:
    was_high = np.maximum.accumulate(x >= LOW, 1)[:, :-1]
    return int((was_high & (x[:, 1:] < LOW)).any(1).sum())


def same(part: str, dom: str, start: str) -> str:
    """How many of the longer curves begin with the saved curve up to 1M steps."""
    new, old = (json.loads((HOME / p / f"{dom}.json").read_text())
                for p in (part, part.replace("more", "long")))
    ks = [k for k in new if k in old and k != "steps" and k.split("|")[3] == start]
    return f"{sum(new[k][:len(old[k])] == old[k] for k in ks)} of {len(ks)}"


def main(twice: bool) -> None:
    line = lambda v: " | ".join(f"{y:.2f}" for y in v)  # noqa: E731
    for part in (f"{x}_{m}" for x in ("long", "more")
                 for m in ("llm", "ground", "d2l", "d2l-slack")):
        for start in ("low", "scratch", "warm"):
            data = {d: curves(part, d, start, twice) for d in DOMAINS}
            data = {d: (s, x) for d, (s, x) in data.items() if len(x)}
            if not data:
                continue
            steps = next(iter(data.values()))[0]
            print(f"\n{part} {start}\n\n| domain | curves | | "
                  + " | ".join(f"{s // 1000}k" for s in steps) + " | fell | low at end |\n"
                  + "|---" * (len(steps) + 5) + "|")
            for d, (_, x) in data.items():
                print(f"| {d} | {len(x)} | mean | {line(x.mean(0))} | {fell(x)} | "
                      f"{(x[:, -1] < LOW).sum()} |")
                print(f"| | | median | {line(np.median(x, 0))} | | |")
                if part.startswith("more"):
                    print(f"| | | first 1M steps as before | {same(part, d, start)} |")
            if len(data) == len(DOMAINS):
                print(f"| **mean** | | mean | "
                      f"{line(np.mean([x.mean(0) for _, x in data.values()], 0))} | | |")


if __name__ == "__main__":
    main("twice" in sys.argv[1:])
