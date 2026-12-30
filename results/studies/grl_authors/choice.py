"""choice/ -> CHOICE.md: GRL's learning setting and feature size, chosen on the validation maps.

Fixed before the first score. Every network learns on the training maps only and is frozen on the
validation maps. The score is the success within the task's step limit, mean over seeds 0 to 2;
ties (to two decimals) are broken by the success of the frozen network on the training maps, then
by the smaller size, and between the settings by g10. First the setting at size 5, then the size
(4 to 7) with that setting; one choice per domain and learner. "choice.py DOMAIN LEARNER" prints
the setting, "choice.py DOMAIN LEARNER size" the size.

Added before any validation score of a per-operator learner existed: these learners have a third
setting, "goal", in which a failure ends the episode and costs 250, a full episode. Most of their
failures are broken preconditions of the operator, which exist only because we split the task; the
authors' tasks have nothing like them, and the waiting steps made up most of the learning."""

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SEEDS, SIZES = 3, (4, 5, 6, 7)
WORDS = {"g10": "discount 1.0, rate 0.8", "g09": "discount 0.9, rate 0.05",
         "goal": "discount 1.0, rate 0.8, a failure ends the episode"}


def settings(m: str) -> list[str]:
    return [g for g in WORDS if g != "goal" or m == "operators"]


def scores() -> dict:
    """(domain, learner, setting, size) -> (validation, training, seeds)."""
    runs: dict = {}
    for f in sorted((HERE / "choice/through").glob("*.json")):
        d, m, s, k, g = re.match(r"([a-z]+)_([a-z]+)_s(\d)(?:_k(\d))?_(g\d+|goal)$", f.stem).groups()
        if int(s) < SEEDS:
            r = json.loads(f.read_text())
            runs.setdefault((d, m, g, int(k or 5)), []).append(
                (r["validation"]["limit"], r["network_on_training"]["done"]))
    return {x: (*np.mean(v, 0).round(2).tolist(), len(v)) for x, v in runs.items()}


def pick(got: dict, d: str, m: str) -> tuple[str | None, int | None]:
    at5 = {g: got.get((d, m, g, 5), (0, 0, 0)) for g in settings(m)}
    if any(x[2] < SEEDS for x in at5.values()):
        return None, None
    g = max(at5, key=lambda g: at5[g][:2])  # the first one, g10, if they tie
    sizes = {k: got.get((d, m, g, k), (0, 0, 0)) for k in SIZES}
    if any(x[2] < SEEDS for x in sizes.values()):
        return g, None
    return g, max(SIZES, key=lambda k: sizes[k][:2])


def main(argv: list[str]) -> None:
    got = scores()
    if argv:
        x = pick(got, *argv[:2])[len(argv) > 2]
        if x is None:
            sys.exit(f"not chosen yet: {argv}")
        print(x)
        return
    out = ["# GRL's learning setting and feature size, chosen on the validation maps", "",
           __doc__.split("\n\n")[1].split(' "choice.py')[0].replace("\n", " "), "",
           __doc__.split("\n\n")[2].replace("\n", " "), "",
           "Each entry is the success on the validation maps / on the training maps. **Bold** is "
           "the choice.", "", "| Domain | Learner | " + " | ".join(
               [f"{w}, size 5" for w in WORDS.values()] + [f"size {k}" for k in SIZES if k != 5])
           + " | Chosen |", "|---" * (3 + len(WORDS) + len(SIZES) - 1) + "|"]
    for d, m in sorted({x[:2] for x in got}):
        g, k = pick(got, d, m)
        row = [(h, 5) for h in WORDS] + [(g, x) for x in SIZES if x != 5]
        cells = []
        for h, x in row:
            v = got.get((d, m, h, x))
            c = "-" if v is None else f"{v[0]:.2f} / {v[1]:.2f}"
            c += f" ({v[2]} seeds)" if v and v[2] < SEEDS else ""
            cells.append(f"**{c}**" if (h, x) == (g, k) else c)
        out.append(f"| {d} | {m} | " + " | ".join(cells) + f" | {g or '-'}, size {k or '-'} |")
    (HERE / "CHOICE.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
