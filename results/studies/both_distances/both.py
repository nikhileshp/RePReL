"""One abstraction with both distances (PLAN.md): Gold Miner and CraftWorld first, then the others.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/both_distances/both.py same         # old candidates in the new version
    python results/studies/both_distances/both.py check DOMAIN     # new maps in no other set?
    python results/studies/both_distances/both.py ask [jobs]   # at most 250 Haiku calls in all
    python results/studies/both_distances/both.py again       # rounds 4 to 6, two runs
    python results/studies/both_distances/both.py build K ...      # Box World's models
    python results/studies/both_distances/both.py picks DOMAIN     # loop test, then the picks
    python results/studies/both_distances/both.py score DOMAIN both|around
    python results/studies/both_distances/both.py choices      # final/choices.json, to be committed
    python results/studies/both_distances/both.py final DOMAIN     # the extra row on the final maps
    python results/studies/both_distances/both.py table        # "both", "around", "through"
    python results/studies/both_distances/both.py result       # decision rules 1 and 2
"""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "learning_rate"))

import choice_maps as cm  # noqa: E402
import loop_free as lf  # noqa: E402
import loop_free_score as ls  # noqa: E402
import new_maps as nm  # noqa: E402

from reprel.rddl import prompt_ablation as pa  # noqa: E402
from reprel.rddl import same_exact as se  # noqa: E402
from reprel.rddl import same_no_feedback as nf  # noqa: E402
from reprel.rddl import same_no_loops as nl  # noqa: E402
from reprel.rddl import same_planar as sl  # noqa: E402
from reprel.rddl import same_prompt as sp  # noqa: E402
from reprel.rddl import same_validate as sv  # noqa: E402

FIRST = ("goldminer", "craftworld")
DOMAINS = (*FIRST, "minigrid", "dungeon", "boxworld", "office")
RUNS, ROUNDS, MOST = 5, 3, 250
NEW, MORE = HERE / "proposals", HERE / "proposals_more"
AGAIN, MOST_AGAIN = (("dungeon", "attack_enemy", 4), ("goldminer", "mine", 4)), 6
SCORES = "scores_new_maps"  # "scores": the maps before the two runs were asked again
AROUND = lf.OUT  # the picks of "around"


def use(dom: str, version: str = "both") -> None:
    """From now on ``loop_free`` reads and writes here."""
    if version == "both":
        sv.PROPOSALS |= dict.fromkeys(DOMAINS, NEW)
        lf.OUT, lf.DOMAINS = HERE, DOMAINS
    lf.NEW, lf.MOST, lf.LATER = MORE, MOST_AGAIN, version == "both"
    lf.use(version, dom)


def maps() -> None:
    """16 new maps per size, seeds 940 to 955; Box World 320 to 375. (The maps of ``scores``: 920 to
    935 and 260 to 315, "choice2".)"""
    cm.SEEDS, cm.LABEL = range(940, 956), "choice3"
    cm.BOX = {"three": (320, 7, 3), "four": (340, 8, 4), "ten": (360, 10, 2)}


def build(*ks: str) -> None:
    maps()
    cm.build([int(k) for k in ks])


# ------------------------------------------------------------------ checks before the calls
def same() -> None:
    """A candidate of one distance must score the same with the function of the new version."""
    for dom in DOMAINS:
        for version in ("through", "around"):
            for op in nf.OPS[dom]:
                lf.use(version, dom)
                h = next(h for h in nf.history("feedback", dom, op, 0) if nf.works(h)
                         and "dist(" in json.dumps(h["cand"]))
                cand = json.loads(json.dumps(h["cand"]).replace("dist(", f"dist_{version}("))
                old = nf.score(dom, op, h["cand"])
                lf.use("both", dom)
                new = nf.score(dom, op, cand)
                wrong = nf.score(dom, op, h["cand"])
                print("SAME", old == new, "and the old name fails", "error" in wrong, dom, op,
                      version, sv.cid(h), flush=True)


def check(dom: str) -> None:
    """One domain per process: the seeds of the sets are changed for good."""
    if dom == "boxworld":
        cm.box_sets()
        cm.LABEL, cm.BOX = "choice2", {"three": (260, 7, 3), "four": (280, 8, 4),
                                       "ten": (300, 10, 2)}
        cm.box_sets()
        maps()
        cm.check(dom)
        return
    table = {"craftworld": "CW_TESTS", "goldminer": "GM_SETS", "minigrid": "MG_SETS",
             "dungeon": "DU_SETS", "office": "OF_SETS"}[dom]
    other = {t: cm.looks(dom, t) for t in list(getattr(cm.gd, table)) if t != "train"}
    other["train"] = cm.looks(dom, "train", cm.gd.resets(
        dom, "go_to") if dom == "craftworld" else None)
    if dom in nm.RATE_MAPS:
        nm.rate_maps()
        other |= {t: cm.looks(dom, t) for t in nm.RATE_MAPS[dom]}
    if dom != "office":  # no maps of the first choice
        other |= {t: cm.looks(dom, t) for t in cm.grid_sets(dom)}
    cm.SEEDS, cm.LABEL = range(920, 936), "choice2"
    other |= {t: cm.looks(dom, t) for t in cm.grid_sets(dom)}
    maps()
    for t in cm.grid_sets(dom):
        got = cm.looks(dom, t)
        print("CHECK", dom, t, len(got), "maps, in another set:",
              {k: len(got & v) for k, v in other.items() if got & v}, "of", len(other),
              flush=True)


# ------------------------------------------------------------------ the calls
def chain(job: tuple) -> str:
    dom, op, n = job
    use(dom)
    lf.NEW, lf.MOST = NEW, MOST
    run, name = NEW / dom / op / "both" / f"run{n}", pa.tag(dom, op)
    try:
        for r in range(1, ROUNDS + 1):
            rd = run / f"r{r}"
            f = rd / f"answer_{name}.json"
            if (rd / f"scores_{name}.json").exists():
                continue
            if not f.exists():
                text = (sl if dom in se.OPS else sp).prompt(dom, op, "both", run)
                rd.mkdir(parents=True, exist_ok=True)
                (rd / f"prompt_{name}.txt").write_text(text)
                f.write_text(json.dumps(lf.ask(text, rd, name), indent=1))
            res = [nf.score(dom, op, c) for c in json.loads(f.read_text())["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
            print(dom, op, n, "round", r, "crashed", sum("error" in x for x in res), "of", len(res),
                  flush=True)
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"FAILED {dom} {op} {n}: {type(e).__name__}: {str(e)[:300]}"
    return f"OK {dom} {op} {n}"


def ask(jobs: int) -> None:
    NEW.mkdir(parents=True, exist_ok=True)
    for dom in DOMAINS:
        use(dom)
        for op in nf.OPS[dom]:
            nf.ready(dom, op)
    todo = [(d, o, n) for n in range(RUNS) for d in DOMAINS for o in nf.OPS[d]]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, todo, chunksize=1):
            print(line, flush=True)
    print(len((NEW / "calls.txt").read_text().splitlines()), "calls", flush=True)


def again() -> None:
    """The two runs without a loop-free candidate: the prompt with loops as feedback, up to round 6,
    until a candidate passes "plan starts"."""
    MORE.mkdir(exist_ok=True)
    for dom, op, n in AGAIN:
        use(dom)
        nf.ready(dom, op)
        plan, name, found = lf.begins(dom, op)[1], pa.tag(dom, op), []
        run = lf.copy(dom, op, n, MORE)
        for r in range(4, lf.LAST + 1):
            rd = run / f"r{r}"
            f = rd / f"answer_{name}.json"
            if not f.exists():
                text = nl.prompt(dom, op, run)
                rd.mkdir(parents=True, exist_ok=True)
                (rd / f"prompt_{name}.txt").write_text(text)
                f.write_text(json.dumps(lf.ask(text, rd, name), indent=1))
            cands = json.loads(f.read_text())["candidates"]
            res = [nf.score(dom, op, c) for c in cands]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
            found.append([None if "error" in x else round(float(
                lf.lost(dom, op, c)[plan].mean()), 4) for c, x in zip(cands, res, strict=True)])
            print(dom, op, n, "round", r, "stuck from the plans' starts", found[-1], flush=True)
            if 0 in found[-1]:
                break
        print("FOUND" if 0 in found[-1] else "NONE", dom, op, n, flush=True)
    print(len((MORE / "calls.txt").read_text().splitlines()), "calls", flush=True)


# ------------------------------------------------------------------ picks and scores
def picks(dom: str) -> None:
    use(dom)
    lf.DOMAINS = (dom,)
    lf.OUT = HERE / dom
    lf.judge("both")
    lf.starts("both")
    lf.picks(dom, "both", "plans")
    p = sv.read(lf.OUT / f"picks_{dom}_both_plans.json")["picks"]
    for n in range(RUNS):
        print("USES", dom, n, {op: uses(dom, op, n, p[str(n)][op]) for op in nf.OPS[dom]})


def uses(dom: str, op: str, n: int, cid: str | None) -> list[str]:
    """The distances in the code of a pick."""
    if cid is None:
        return ["no loop-free candidate"]
    h = next(h for h in lf.history(dom, op, n) if sv.cid(h) == cid)
    return sorted(set(re.findall(r"dist_(through|around)\(", json.dumps(h["cand"]))))


def table(dom: str, version: str) -> dict:
    use(dom, version)
    nm.sd.candidates = lambda _: {}
    nm.setup(dom)
    f = (HERE / dom if version == "both" else AROUND) / f"picks_{dom}_{version}_plans.json"
    out = {}
    for n, q in sv.read(f)["picks"].items():
        if all(q.values()):
            hs = {op: {sv.cid(h): h for h in lf.history(dom, op, int(n))} for op in q}
            out[ls.name(q, int(n))] = {op: nm.values(dom, op, "llm", hs[op][c])
                                       for op, c in q.items()}
    return out


def score(dom: str, version: str) -> None:
    maps()
    cm.OUT, cm.tables, ls.ar.episode = HERE / SCORES, table, ls.episode
    cm.score(dom, version, "choice")


def choices() -> None:
    """The picks of the second decision, for the final maps."""
    out = {dom: sv.read(HERE / dom / f"picks_{dom}_both_plans.json")["picks"] for dom in DOMAINS}
    sv.write(HERE / "final" / "choices.json", out)


def final(dom: str) -> None:
    """Zero-shot on the final maps. ``choice_maps.score`` wants the choices committed."""
    if json.loads((HERE / "final" / "choices.json").read_text())[dom] != sv.read(
            HERE / dom / f"picks_{dom}_both_plans.json")["picks"]:
        raise SystemExit("the picks are not the committed choices")
    cm.OUT, cm.tables, ls.ar.episode = HERE / "final", table, ls.episode
    cm.score(dom, "both", "final")


def final_table() -> None:
    """Means over 5 runs, a run without a pick counts as 0; and how the episodes end."""
    rows: dict = {}
    for dom in DOMAINS:
        for k, limit in enumerate(("normal limit", "twice the plan")):
            if k and dom == "boxworld":
                continue
            cm.OUT = HERE / "final"
            new = cm.success(dom, "both", "final", k)
            cm.OUT = AROUND
            a, t = (cm.success(dom, v, "final", k) for v in ("around", "through"))
            p = sv.read(AROUND / f"picks_{dom}_around_plans.json")["picks"]
            rows[dom, limit] = (
                sum(new.values()) / RUNS, len(new), sum(new.values()) / len(new),
                sum(a[ls.name(q, int(n))] for n, q in p.items()) / RUNS,
                sum(t[ls.name(q, n)] for n, q in ls.old_picks(dom).items()) / RUNS,
                {n[0]: round(float(x), 2) for n, x in new.items()})
    print("| domain, limit | both (complete runs) | complete runs only | around | through, "
          "old picks | runs of both |\n" + "|---" * 6 + "|")
    for (dom, limit), (b, n, c, a, t, runs) in rows.items():
        print(f"| {dom}, {limit} | {b:.2f} ({n}) | {c:.2f} | {a:.2f} | {t:.2f} | {runs} |")
    m = [x for (_, limit), x in rows.items() if limit == "normal limit"]
    print("mean of six domains, normal limit: both, around, through",
          *(round(float(sum(x[i] for x in m) / len(m)), 3) for i in (0, 3, 4)))
    for dom in DOMAINS[:-2] + DOMAINS[-1:]:  # Box World's scores have no outcomes
        by: dict = {}
        for m in sv.read(HERE / "final" / f"final_{dom}_both.json").values():
            n = sum(r[-1] for r in m)
            for i, op in enumerate(nf.OPS[dom]):
                for j, how in enumerate(ls.FAILS):
                    by.setdefault(f"{op} {how}", []).append(sum(r[6 + 4 * i + j] for r in m) / n)
        print(dom, "episodes that fail:", {k: round(sum(x) / len(x), 3) for k, x in by.items()
                                           if sum(x) / len(x) >= .0005})


def result() -> None:
    cm.OUT, mean = HERE / SCORES, {}
    for dom in DOMAINS:
        if not (cm.OUT / f"choice_{dom}_both.json").exists():
            continue
        for v in ("around", "both"):
            got = cm.success(dom, v, "choice")
            mean[dom, v] = float(sum(got.values())) / RUNS
            print(dom, v, len(got), "complete runs, mean", round(mean[dom, v], 3),
                  {k: round(float(x), 3) for k, x in got.items()})
    done = [d for d in DOMAINS if (d, "both") in mean]
    gain = {d: mean[d, "both"] - mean[d, "around"] for d in done}
    print("GAIN", {d: round(x, 3) for d, x in gain.items()})
    if set(FIRST) <= set(done):
        print("RULE 1:", "go on" if gain["goldminer"] >= .10 and gain["craftworld"] >= -.02
              else "stop")
    if set(done) == set(DOMAINS):
        a, b = (sum(mean[d, v] for d in DOMAINS) / len(DOMAINS) for v in ("around", "both"))
        print("RULE 2: around", round(a, 3), "both", round(b, 3), "lowest gain",
              round(min(gain.values()), 3), "-> main method:",
              "both" if b > a and min(gain.values()) >= -.05 else "around")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "ask":
        ask(int(a[0]) if a else 2)
    else:
        {"same": same, "check": check, "again": again, "build": build, "picks": picks,
         "score": score, "result": result, "choices": choices, "final": final,
         "table": final_table}[cmd](*a)
