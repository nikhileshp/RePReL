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
authors' tasks have nothing like them, and the waiting steps made up most of the learning.

Few-shot has its own choice, fixed before any few-shot score of these networks on a validation or
test map: zero-shot scores on the validation maps are 0 to 4% at size 5 and do not tell the
settings apart, and the setting matters for learning. The rule is the same, the setting at size 5
and then the size with that setting, but the score is the success after learning on the validation
maps for 50,000 steps, and ties are broken by the mean of the curve in place of the success on the
training maps.
"PICK=few" in the environment makes the script answer for this choice."""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
VERSION = os.environ.get("VERSION", "through")  # the distances: through or around obstacles
SEEDS, SIZES = 3, (4, 5, 6, 7)
WORDS = {"g10": "discount 1.0, rate 0.8", "g09": "discount 0.9, rate 0.05",
         "goal": "discount 1.0, rate 0.8, a failure ends the episode"}


def folder(d: str) -> str:
    """Office and Taxi have one version of the facts."""
    return "through" if d in ("office", "taxi") else VERSION


def settings(m: str) -> list[str]:
    return [g for g in WORDS if g != "goal" or m == "operators"]


VALIDATION = {"goldminer": "6x6_few", "craftworld": "8x8", "minigrid": "10x10_few",
              "taxi": "five_2p", "dungeon": "large_room", "office": "12x9", "boxworld": "eight_few"}
FEW_STEPS = 50_000


def few_scores() -> dict:
    """(domain, learner, setting, size) -> (validation at the end, mean of the curve, seeds)."""
    runs: dict = {}
    for d, t in VALIDATION.items():
        for f in sorted((HERE / "few" / folder(d)).glob(f"{d}_*_{t}.json")):
            x = re.match(rf"{d}_([a-z]+)_s(\d)(?:_k(\d))?_(g..|goal)_{t}$", f.stem)
            r = json.loads(f.read_text())
            if x and int(x[2]) < SEEDS and FEW_STEPS in r["steps"]:
                y = [v[0] for v in r["success"][:r["steps"].index(FEW_STEPS) + 1]]
                runs.setdefault((d, x[1], x[4], int(x[3] or 5)), []).append((y[-1], np.mean(y)))
    return {x: (*np.mean(v, 0).round(2).tolist(), len(v)) for x, v in runs.items()}


def scores() -> dict:
    """(domain, learner, setting, size) -> (validation, training, seeds)."""
    runs: dict = {}
    for f in sorted((HERE / "choice").glob("*/*.json")):
        d, m, s, k, g = re.match(r"([a-z]+)_([a-z]+)_s(\d)(?:_k(\d))?_(g..|goal)$", f.stem).groups()
        if int(s) < SEEDS and f.parent.name == folder(d):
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


def table(got: dict, second: str) -> list[str]:
    out = [f"Each entry is the success on the validation maps / {second}. **Bold** is the choice.",
           "", "| Domain | Learner | " + " | ".join(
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
    return [*out, ""]


def main(argv: list[str]) -> None:
    if argv:
        x = pick(few_scores() if os.environ.get("PICK") == "few" else scores(), *argv[:2])
        if x[len(argv) > 2] is None:
            sys.exit(f"not chosen yet: {argv}")
        print(x[len(argv) > 2])
        return
    text = [p.split(' "choice.py')[0].split('\n"PICK')[0].replace("\n", " ")
            for p in __doc__.split("\n\n")[1:]]
    out = ["# GRL's learning setting and feature size, chosen on the validation maps", "",
           f"Distances {VERSION} obstacles.", "",
           "## For zero-shot", "", text[0], "", text[1], "",
           *table(scores(), "on the training maps"), "## For few-shot", "", text[2], "",
           *table(few_scores(), "mean of the curve")]
    name = "CHOICE.md" if VERSION == "through" else f"CHOICE_{VERSION}.md"
    (HERE / name).write_text("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
