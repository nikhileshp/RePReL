"""The extra row in which larger validation maps choose between the distances "through" and "around"
(PLAN.md, ninth addendum). No LLM call, no learning.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/choice_maps.py build [K ...]        # Box World's models
    python results/studies/learning_rate/choice_maps.py check DOMAIN         # maps in no other set?
    python results/studies/learning_rate/choice_maps.py picks boxworld around
    python results/studies/learning_rate/choice_maps.py score DOMAIN VERSION choice|final
    python results/studies/learning_rate/choice_maps.py choose                 # writes choices.json

``score ... final`` refuses to run before ``choices.json`` is committed.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys

import around as ar
import new_maps as nm
import numpy as np

from reprel.rddl import bw_exact as be
from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_task as gt
from reprel.rddl import same_exact as se
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_validate as sv

OUT = nm.HOME / "choice"
DOMAINS = ("minigrid", "dungeon", "craftworld", "goldminer", "boxworld")
MAPS, SEEDS = 16, range(900, 916)
LABEL = "choice"  # in the names of the sets; ``both.py`` has its own maps
BOX = {"three": (200, 7, 3), "four": (220, 8, 4), "ten": (240, 10, 2)}  # first seed, size, boxes
SETS = {"craftworld": ("10x10", "12x12", "14x14"), "minigrid": ("14x14", "18x18"),
        "goldminer": ("8x8", "10x10"), "dungeon": ("large room", "3 enemies"),
        "office": ("15x12", "18x15", "21x18")}  # Office: for ``both.py`` only


def box_sets() -> tuple[str, ...]:
    """Every map is a set of its own, as in the final test."""
    for w, (first, size, boxes) in BOX.items():
        for k in range(MAPS):
            name = f"{w}_choice_s{first + k}"
            be.LAYOUTS[name] = (first + k, size, boxes)
            be.SETS[f"{w} {LABEL} {k}"] = [name]
    return tuple(f"{w} {LABEL} {k}" for w in BOX for k in range(MAPS))


def grid_sets(dom: str) -> tuple[str, ...]:
    """The choice maps of a grid domain. From now on this process must not build another set."""
    gd.NEW_SEEDS = gd.FRESH_SEEDS = SEEDS
    names = tuple(f"{t} {LABEL} new" for t in SETS[dom])
    for t in names:
        old = t.replace(f"{LABEL} ", "")
        if dom == "craftworld":
            gd.CW_TESTS[t] = gd.CW_TESTS[old]
        elif dom == "minigrid":
            gd.MG_SETS[t] = [(int(t.split("x")[0]), 1, MAPS)]
        elif dom == "goldminer":
            gd.GM_SETS[t] = [(*gd.GM_SETS[old][0][:2], MAPS)]
        elif dom == "office":
            gd.OF_SETS[t] = [(rooms, MAPS, items) for rooms, _, items in gd.OF_SETS[old]]
        else:
            gd.DU_SETS[t] = [(*x[:-1], MAPS) for x in gd.DU_SETS[old]]
    return names


def looks(dom: str, name: str, boards: list | None = None) -> set:
    """Every map of a set as its atoms without the agent."""
    out = set()
    for starts in gt.Task(dom, name, boards).layouts:
        s = starts[0]
        me = {o.name for o in s.objects if o.type == "agent"} | {"agent", "robot"}
        out.add(frozenset(a for a in s.atoms if a.pred not in ("facing", "hp", "agitated")
                          and not (a.args and a.args[0] in me)))
    return out


def check(dom: str) -> None:
    if dom == "boxworld":
        box_sets()
        layout = {n: frozenset(be.start_states(n)[0][0].atoms) for n in be.LAYOUTS}
        fixed = {n: frozenset(a for a in x if not (a.pred == "at" and a.args[0] in ("agent", "k1")))
                 for n, x in layout.items()}
        mine = {x for n, x in fixed.items() if "choice" in n}
        other = {x for n, x in fixed.items() if "choice" not in n}
        print("CHECK", dom, len(mine), "maps, in another set:", len(mine & other), flush=True)
        return
    other = {}
    table = {"craftworld": gd.CW_TESTS, "minigrid": gd.MG_SETS, "goldminer": gd.GM_SETS,
             "dungeon": gd.DU_SETS}[dom]
    for t in list(table):
        if t != "train":
            other[t] = looks(dom, t)
    other["train"] = looks(dom, "train", gd.resets(dom, "go_to") if dom == "craftworld" else None)
    if dom in nm.RATE_MAPS:
        nm.rate_maps()
        other |= {t: looks(dom, t) for t in nm.RATE_MAPS[dom]}
    for t in grid_sets(dom):
        got = looks(dom, t)
        print("CHECK", dom, t, len(got), "maps, in another set:",
              {k: len(got & v) for k, v in other.items() if got & v}, "of", len(other), flush=True)


def tables(dom: str, version: str) -> dict:
    """name -> operator -> training values: the LLM's validation picks and D2L greedy, size 8."""
    llm = ar.setup(dom, version)
    p = ar.read(f"picks_{dom}_{version}")["picks"] if version == "around" or dom != "boxworld" \
        else {str(n): json.loads((nm.HOME / "picks" / f"{dom}.json").read_text())[f"held_{n}"]
              for n in llm}
    out = {f"llm{n}": {op: nm.values(dom, op, "llm", next(
        h for h in hs if sv.cid(h) == p[str(n)][op])) for op, hs in ops.items()}
        for n, ops in llm.items()}
    out["d2l"] = {op: nm.values(dom, op, "d2l", json.loads(
        nm.sr.d2l_file(version, dom, op).read_text())["greedy"]) for op in next(iter(llm.values()))}
    return out


def score(dom: str, version: str, part: str) -> None:
    """name|maps -> per map [solved, twice, loop, limit, unseen, broken, episodes]."""
    if part == "final":
        state = subprocess.run(["git", "status", "--porcelain", "--", str(OUT / "choices.json")],
                               capture_output=True, text=True, check=True).stdout
        if state or not (OUT / "choices.json").exists():
            raise SystemExit("commit choices.json first")
    names = tables(dom, version)
    if part == "final":
        sets = tuple(nf.TESTS[dom])
    elif dom == "boxworld":
        sets = box_sets()
    else:
        sets = grid_sets(dom)
    res = {}
    for t in sets:
        nm.wait_for_memory()
        if dom == "boxworld":
            task = se.Task(dom, t)
        for name, vs in names.items():
            agents = {op: gt.Table(v, "zero") for op, v in vs.items()}
            if dom == "boxworld":
                x = [se.success(task, agents, random.Random(s)) for s in range(5)]
                res[f"{name}|{t}"] = [[float(np.mean(x)), 0, 0, 0, 0, 0, 1]]
            else:
                task, by, memo = gt.Task(dom, t), {}, {}
                starts = [(k, task.enter(k, s), c) for k, s, c in gt.saved_starts(dom, t)]
                for seed in range(5):
                    for i, (k, node, c) in enumerate(starts):
                        by.setdefault(k, []).append(ar.episode(
                            task, agents, node, c, random.Random(1000 * seed + i), memo))
                res[f"{name}|{t}"] = [np.sum(by[k], 0).tolist() + [len(by[k])] for k in sorted(by)]
            x = np.sum(res[f"{name}|{t}"], 0)
            print(dom, version, part, name, t, "scored" if part == "final" else round(
                float(x[0] / x[-1]), 3), flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{part}_{dom}_{version}.json").write_text(json.dumps(res))


def success(dom: str, version: str, part: str, k: int = 0) -> dict[str, float]:
    """name -> success, mean over the maps of a size, then over the sizes."""
    by: dict = {}
    for key, m in json.loads((OUT / f"{part}_{dom}_{version}.json").read_text()).items():
        name, t = key.split("|")
        size = re.split(r" choice| fresh", t)[0]
        by.setdefault(name, {}).setdefault(size, []).extend(x[k] / x[-1] for x in m)
    return {n: float(np.mean([np.mean(v) for v in s.values()])) for n, s in by.items()}


def build(ks: list[int]) -> None:
    box_sets()
    for w in BOX:
        for k in ks or range(MAPS):
            if not (be.OUT / "models" / f"{w} {LABEL} {k}" / "model.pkl").exists():
                be.main(["--set", f"{w} {LABEL} {k}"])


def choose() -> None:
    out = {}
    for dom in DOMAINS:
        a, b = (success(dom, v, "choice") for v in ar.VERSIONS)
        out[dom] = {n: {"through": round(a[n], 4), "around": round(b[n], 4),
                        "chosen": "around" if round(b[n], 2) > round(a[n], 2) else "through"}
                    for n in a}
        print(dom, {n: (x["through"], x["around"], x["chosen"]) for n, x in out[dom].items()})
    (OUT / "choices.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "build":
        build([int(x) for x in a])
    else:
        {"check": check, "picks": ar.picks, "score": score, "choose": choose}[cmd](*a)
