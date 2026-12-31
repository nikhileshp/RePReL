"""results/studies/grl_authors/zero -> ZERO.md, or with VERSION=around in the environment
ZERO_around.md, for the setting and size that choice.py names. Mean over the sizes of a domain; 95%
intervals from resampling the five networks and the maps of every size (same_no_feedback.both)."""

import json
import re
from pathlib import Path

import choice
import numpy as np

from reprel.rddl import same_no_feedback as nf

HERE = Path(__file__).parent
NAMES = {"minigrid": "MiniGrid", "dungeon": "Dungeon World", "craftworld": "CraftWorld",
         "goldminer": "Gold Miner", "boxworld": "Box World", "office": "Office", "taxi": "Taxi"}


def sizes(dom: str, mode: str, picked: tuple, who: list[str],
          what: str) -> tuple[list[str], list[np.ndarray]]:
    """The names of the sizes, and [network, map] success for each."""
    by: dict = {}
    setting, k = picked
    tag = ("" if k == 5 else f"_k{k}") + f"_{setting}"
    for t in nf.TESTS[dom]:
        f = HERE / "zero" / choice.folder(dom) / f"{dom}_{mode}{tag}_{t.replace(' ', '_')}.json"
        r = json.loads(f.read_text())[what]
        by.setdefault(re.sub(r" fresh.*|_h\d+$", "", t), []).append(
            np.array([r[w] for w in who]))
    return list(by), [np.concatenate(x, 1) for x in by.values()]


def show(x: list[list[np.ndarray]]) -> str:
    return "{:.3f} [{:.3f}, {:.3f}]".format(*nf.both(x))


text = ["# GRL with the authors' code: zero-shot on the final test maps", "",
        f"Distances {choice.VERSION} obstacles; Office and Taxi have one version of the facts. "
        "Setting and feature size chosen on the validation maps (choice.py).", "",
        "Success of the whole task without learning on the test maps, within the normal step "
        "limit: 300 steps, in Taxi and Box World the task's horizon "
        "(results/studies/no_feedback/FINAL_TEST.md). Five networks; mean over the sizes, 95% "
        "interval from resampling networks and maps. Made by table_zero.py.", "",
        "| domain | maps | per operator | whole task | random actions, per operator | "
        "highest single network, any size | setting and size, per operator / whole task |",
        "|" + "---|" * 7]
scores = choice.scores()
nets, rand, detail, total = [str(s) for s in range(5)], ["random"], [], {}
for dom, name in NAMES.items():
    planar = dom in ("taxi", "boxworld")
    main = "score" if planar else "horizon"
    picks = {m: choice.pick(scores, dom, m) for m in ("operators", "whole")}
    try:
        if any(k is None for _, k in picks.values()):
            raise FileNotFoundError
        got = {m: sizes(dom, m, picks[m], nets, main) for m in ("operators", "whole")}
    except FileNotFoundError:
        text.append(f"| {name} | not run | | | | | |")
        continue
    chance = sizes(dom, "operators", picks["operators"], rand, main)[1]
    for m, (_, x) in got.items():
        total.setdefault(m, []).append(x)
    text.append(f"| {name} | {sum(x.shape[1] for x in got['whole'][1])} | "
                + " | ".join(show([got[m][1]]) for m in got) + f" | {nf.middle(chance):.3f} | "
                f"{max(x.mean(1).max() for m in got for x in got[m][1]):.3f} | "
                + " / ".join(f"{g}, {k}" for g, k in picks.values()) + " |")
    short = {} if planar else {m: sizes(dom, m, picks[m], nets, "score")[1] for m in got}
    for k, t in enumerate(got["whole"][0]):
        detail.append(f"| {name} {t} | {got['whole'][1][k].shape[1]} | " + " | ".join(
            f"{got[m][1][k].mean():.3f}" for m in got) + " | " + " | ".join(
            f"{short[m][k].mean():.3f}" if short else "" for m in got) + " |")
if total:
    text.append(f"| Mean of {len(total['whole'])} domains | | " + " | ".join(
        show(total[m]) for m in ("operators", "whole")) + " | | | |")
text += ["", "| size | maps | per operator | whole task | per operator, within twice "
         "the plan's steps | whole task, within twice the plan's steps |",
         "|" + "---|" * 6, *detail, ""]
name = "ZERO.md" if choice.VERSION == "through" else f"ZERO_{choice.VERSION}.md"
(HERE / name).write_text("\n".join(text))
