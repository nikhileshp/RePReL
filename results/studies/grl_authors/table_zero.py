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


def file(dom: str, mode: str, picked: tuple, t: str) -> Path:
    setting, k = picked
    tag = ("" if k == 5 else f"_k{k}") + f"_{setting}"
    return HERE / "zero" / choice.folder(dom) / f"{dom}_{mode}{tag}_{t.replace(' ', '_')}.json"


def complete(dom: str, picks: dict) -> tuple[dict[str, list[str]], list[str]]:
    """The test sets of the sizes that both learners have finished, and the other sizes."""
    by: dict = {}
    for t in nf.TESTS[dom]:
        by.setdefault(re.sub(r" fresh.*|_h\d+$", "", t), []).append(t)
    done = {n: ts for n, ts in by.items()
            if all(p[1] and file(dom, m, p, t).exists() for m, p in picks.items() for t in ts)}
    return done, [n for n in by if n not in done]


def sizes(dom: str, mode: str, picked: tuple, who: list[str], what: str) -> list[np.ndarray]:
    """[network, map] success for each size."""
    return [np.concatenate([np.array([r[w] for w in who]) for r in (
        json.loads(file(dom, mode, picked, t).read_text())[what] for t in ts)], 1)
        for ts in SETS[dom].values()]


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
scores, SETS, missing = choice.scores(), {}, []
nets, rand, detail, total = [str(s) for s in range(5)], ["random"], [], {}
for dom, name in NAMES.items():
    planar = dom in ("taxi", "boxworld")
    main = "score" if planar else "horizon"
    picks = {m: choice.pick(scores, dom, m) for m in ("operators", "whole")}
    SETS[dom], left = complete(dom, picks)
    if not SETS[dom]:
        text.append(f"| {name} | not run | | | | | |")
        continue
    missing += [f"{name} {t}" for t in left]
    got = {m: sizes(dom, m, picks[m], nets, main) for m in ("operators", "whole")}
    chance = sizes(dom, "operators", picks["operators"], rand, main)
    for m, x in got.items():
        total.setdefault(m, []).append(x)
    text.append(f"| {name} | {sum(x.shape[1] for x in got['whole'])} | "
                + " | ".join(show([got[m]]) for m in got) + f" | {nf.middle(chance):.3f} | "
                f"{max(x.mean(1).max() for m in got for x in got[m]):.3f} | "
                + " / ".join(f"{g}, {k}" for g, k in picks.values()) + " |")
    short = {} if planar else {m: sizes(dom, m, picks[m], nets, "score") for m in got}
    for k, t in enumerate(SETS[dom]):
        detail.append(f"| {name} {t} | {got['whole'][k].shape[1]} | " + " | ".join(
            f"{got[m][k].mean():.3f}" for m in got) + " | " + " | ".join(
            f"{short[m][k].mean():.3f}" if short else "" for m in got) + " |")
if total:
    text.append(f"| Mean of {len(total['whole'])} domains | | " + " | ".join(
        show(total[m]) for m in ("operators", "whole")) + " | | | |")
if missing:
    text += ["", f"Not finished, left out: {', '.join(missing)}."]
text += ["", "| size | maps | per operator | whole task | per operator, within twice "
         "the plan's steps | whole task, within twice the plan's steps |",
         "|" + "---|" * 6, *detail, ""]
name = "ZERO.md" if choice.VERSION == "through" else f"ZERO_{choice.VERSION}.md"
(HERE / name).write_text("\n".join(text))
