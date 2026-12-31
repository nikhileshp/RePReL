"""The recordings as the files the page reads.

    PYTHONHASHSEED=0 GRID_SAMPLED=1 python -m reprel.viz.pack <folder> [domain ...]

Writes ``index.json`` (domains, test sets, methods, success), one JSON file per test set and kind
of method (Ours, D2L, no abstraction; per test set in the older domains) under ``episodes/`` and
the page itself. With domains named, the index keeps the others as they are. In a recording file
every atom, action, abstract action, decision and row of Q-values stands once and is referred to
by its position.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import re
import shutil
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from . import record as rc

PAGE = Path(__file__).parent / "page"
STATIC = ("wall", "smaller")  # atoms that never change, kept once per layout
MANY, SHOWN = 60, 40  # with more state features than MANY, the SHOWN that vary most are kept

# recorded by ``current``: the same facts and pick rule for every method, on the final test maps
CURRENT = {"minigrid": "MiniGrid", "craftworld": "CraftWorld", "goldminer": "Gold Miner",
           "dungeon": "Dungeon World", "office": "Office", "boxworld": "Box World", "taxi": "Taxi",
           "taxifuel": "Taxi with fuel"}
# not in the current runs; recorded by ``planning`` with the facts and rules of December 24
OLDER = {"blocksworld": "Blocksworld", "hanoi": "Hanoi", "logistics": "Logistics"}
SETS = {
    "minigrid": {"12x12 fresh": "12x12", "16x16 fresh": "16x16", "20x20 fresh": "20x20"},
    "craftworld": {"10x10 fresh": "10x10", "12x12 fresh": "12x12", "14x14 fresh": "14x14"},
    "goldminer": {"8x8 fresh": "8x8", "10x10 fresh": "10x10", "12x12 fresh": "12x12"},
    "dungeon": {"large room fresh": "larger room", "3 enemies fresh": "3 enemies"},
    "office": {"15x12 fresh": "15x12, 6 items", "18x15 fresh": "18x15, 6 items",
               "21x18 fresh": "21x18, 6 items"},
    "boxworld": {"three fresh": "7x7, 3 boxes", "four fresh": "8x8, 4 boxes",
                 "ten fresh": "10x10, 2 boxes"},
    "taxi": {"eight": "8x8", "ten": "10x10", "twelve": "12x12", "ten8": "10x10, 8 places",
             "twenty": "20x20, 4 passengers"},
    "taxifuel": {"10x10 fresh": "10x10", "12x12 fresh": "12x12",
                 "10x10 8 places fresh": "10x10, 8 places",
                 "20x20 4 passengers fresh": "20x20, 4 passengers"}}
# two versions of the distance features, the main one first; both Taxis have one
DISTANCES = {"around": "around obstacles", "through": "through obstacles"}
BOTH = ("minigrid", "craftworld", "goldminer", "dungeon", "office", "boxworld")
# what a success is the mean of: zero-shot, then after learning
_GRID = ("96 starts, 5 seeds", "96 starts, 4 learners on separate maps")
TESTED = {**dict.fromkeys(CURRENT, _GRID),
          "boxworld": ("8 maps, 5 seeds", "8 maps, one learner per map"),
          "taxi": ("12 maps, 5 seeds", "8 maps, one learner per map")}
LIMIT = {**dict.fromkeys(("minigrid", "craftworld", "goldminer", "dungeon", "taxifuel"), 300),
         "office": 600, "taxifuel, 20x20 4 passengers fresh": 900}
WORDS = {"blocks6": "6 blocks", "disks6": "6 disks", "disks7": "7 disks",
         "c4b3": "4 cities, 3 boxes", "c6b4": "6 cities, 4 boxes"}
# the same methods in the same order for every domain; where one has versions, a second menu
METHODS = ("Ours", "D2L (greedy)", "D2L (greedy) with slack", "D2L with slack", "GRL",
           "Expert-written", "PDDL with refinement", "No abstraction")
NAMES = {"d2l": "D2L (greedy)", "d2l_greedy_slack": "D2L (greedy) with slack",
         "d2l_slack": "D2L with slack", "none": "No abstraction"}
# the solver gets more time for some of the operators of these domains
PROVISIONAL = {("goldminer", "d2l_slack"), ("office", "d2l_slack")}
LATER = {"GRL": "being rerun",
         "Expert-written": "not rerun yet", "PDDL with refinement": "not rerun yet"}
LATER_IN = {"taxifuel": {"D2L (greedy)": "not scored", "D2L with slack": "not scored",
                         "GRL": "not run", "Expert-written": "not run",
                         "PDDL with refinement": "not run"}}
LATER_AROUND = {"D2L with slack": "not run"}
# zero-shot over the five runs of greedy D2L with slack, results/studies/d2l_runs/RESULT.md
FIVE = {"goldminer": ".28", "minigrid": ".75", "dungeon": ".46"}
VERSION = {("taxifuel", "d2l_greedy_slack"): "tolerance 0"}
NOTE = {("around", "Ours"): "The abstraction is chosen among the candidates that never loop from "
        "the states where the training plans begin an operator. With the distance through "
        "obstacles, candidates were not filtered for loops.",
        ("taxifuel", "D2L (greedy) with slack"): "Tolerance 0, chosen on the validation maps. With "
        "the tolerance of the other domains (.01) it selects no feature for drop."}
# why the recordings of a domain are old, after results/STATUS.md; "" once they are current
OLD = dict.fromkeys(OLDER, "Old runs of December 24: other facts and prompts than now, and not "
                    "part of the current experiments.")
OLD_METHODS = ("Ours", "PDDL with refinement", "D2L MaxSAT", "GRL", "No abstraction")
# the K of D2L MaxSAT with the most success after few-shot; on a tie the best zero-shot, then K = 9
BEST_K = {"blocksworld": 5, "hanoi": 9, "logistics": 9}


def label(domain: str, method: str) -> tuple[tuple, str, str] | None:
    """Place in the menus, method and version, or None for a recording the page leaves out."""
    if domain in CURRENT:
        method = method.removeprefix("around_")
        n = method.removeprefix("llm_")
        group = NAMES.get(method, "Ours")
        version = f"LLM run {int(n) + 1}" if group == "Ours" else (
            "provisional" if (domain, method) in PROVISIONAL else
            VERSION.get((domain, method), ""))
        return (METHODS.index(group), version), group, version
    if m := re.fullmatch(r"haiku_(?:named_)?(\d)", method):
        group, version = "Ours", f"LLM run {int(m[1]) + 1}"
    elif method == f"d2l_maxsat_k{BEST_K[domain]}":
        group, version = "D2L MaxSAT", f"K = {BEST_K[domain]}"
    elif method in ("refined", "grl", "none", "flat"):
        group, version = {"refined": ("PDDL with refinement", ""), "grl": ("GRL", "K = 9"),
                          "none": ("No abstraction", "with operators"),
                          "flat": ("No abstraction", "without operators")}[method]
    else:
        return None
    return (OLD_METHODS.index(group), "without" in version, version), group, version


def set_title(domain: str, s: str) -> str:
    if domain in OLDER:
        op, t = s.split(", ")
        return f"{op}, {WORDS[t]}"
    return SETS.get(domain, {}).get(s, s)


# ------------------------------------------------------------------------------ feature code
@functools.cache
def _planning(domain: str, op: str) -> dict:
    from reprel.rddl import planning_haiku_table as ht
    from reprel.rddl.paths import LEARNED_Q, place
    from reprel.rddl.planning_practice import expert
    out = {"expert": expert(op)}
    picks = json.loads(place(domain, LEARNED_Q, f"check_{domain}_{op}.json").read_text())
    for kind, dirs in ht.runs(op).items():
        for i, d in enumerate(dirs):
            name = picks[f"{kind} {d.name}"]["sampled"]["candidate"]
            hist = ht.allowed_first(d, op, set(ht.EXCLUDED))[1]
            out[f"haiku_{kind}_{i}"] = next(h for h in hist if ht.name(h) == name)["cand"]
    return out


def candidate(r: rc.Recording, op: str) -> dict[str, dict[str, str]]:
    """The code of the proposed features by name, {} for the other methods."""
    if r.domain in CURRENT:
        return r.features[op].get("code", {})
    c = _planning(r.domain, op).get(r.method, {}) if r.method.startswith("haiku") else {}
    return {k: {x["name"]: x["code"].strip() for x in c.get(k, [])} for k in ("phi", "psi")}


ROLES = {"pick_key": ("K",), "pickup": ("P",), "drop": ("P",)}  # Taxi and Box World
BOX = {"unlock": ("L",)}


def roles(domain: str, op: str) -> tuple[str, ...]:
    """The names of the operator's parameters."""
    if op in ("", "task"):
        return ()
    if domain in ("taxi", "boxworld"):
        return (ROLES | BOX)[op]
    if domain in OLDER:
        from reprel.rddl.planning_domains import DOMS
        return next(o for o in DOMS[domain].operators if o.name == op).roles
    from reprel.rddl import grid_domains as gd
    return gd.grid(domain).operators[op].roles


def used(code: str, names: tuple[str, ...]) -> list[str]:
    """The operator's parameters that a feature's code reads: P["X"], or P where there is one."""
    body = code.split(":", 1)[1]
    found = [n for n in names if re.search(rf"P\[['\"]{n}['\"]\]", body)]
    return found or (list(names) if re.search(r"\bP\b", body) else [])


# --------------------------------------------------------------------------------- recordings
class Table(dict):
    """Position of every distinct value, in the order of first use."""

    def __call__(self, v: object) -> int:
        return self.setdefault(v, len(self))


def columns(r: rc.Recording) -> dict[str, list[int]]:
    """The state features kept per operator, where there are too many to list."""
    out = {}
    for op, f in r.features.items():
        n = len(f["phi"])
        if n <= MANY:
            continue
        rows = {d.abstract for e in r.episodes for d, _, _ in e.steps
                if d.abstract and (d.operator or op).split("(")[0] == op}
        rare = []
        for c in range(n):
            vals = Counter(x[c] for x in rows)
            rare.append((len(rows) - max(vals.values(), default=0), -c))
        out[op] = sorted(-c for _, c in sorted(rare, reverse=True)[:SHOWN])
    return out


def pack(r: rc.Recording) -> dict:
    maps = r.maps
    keep = columns(r)
    atoms, names, acts, decisions, qs, layouts = *(Table() for _ in range(5)), {}
    alone = next(iter(r.features))
    signs = {op: len(f["psi"]) - 1 for op, f in r.features.items()
             if f["psi"][-1] == "sign of each change"}

    def moving(state: tuple[str, ...]) -> tuple[int, ...]:
        return tuple(atoms(a) for a in state if not a.startswith(STATIC))

    def action(op: str, b: tuple[str, ...]) -> tuple:
        """Of a D2L action only the features that change: "name", then +i or -i per feature."""
        if op not in signs:
            return b
        k, sel = signs[op], keep.get(op)
        cols = range(len(b) - k) if sel is None else sel
        return (*b[:k], *(("+" if b[k + c][0] != "-" else "-") + str(n + 1)
                          for n, c in enumerate(cols) if b[k + c] != "0"))

    def decision(d: rc.Decision) -> int:
        op = (d.operator or alone).split("(")[0]
        if d.layout not in layouts:
            layouts[d.layout] = maps[d.layout] | {
                "static": [a for a in d.atoms if a.startswith(STATIC)]}
        x = d.abstract
        if x is not None and op in keep:
            x = tuple(x[c] for c in keep[op])
        return decisions((d.operator, d.layout, moving(d.atoms), x, int(d.seen), tuple(
            (names(g), -1 if d.abstract is None else acts(action(op, b)), int(k))
            for g, b, k in d.actions)))

    episodes = [[e.mode, e.seed, e.start, e.fewest, e.end, moving(e.last),
                 [(decision(d), a, qs(tuple(q))) for d, a, q in e.steps]]
                for e in sorted(r.episodes, key=lambda e: (e.mode, e.seed, e.start))]
    features = {}
    for op, f in r.features.items():
        c, role = candidate(r, op), roles(r.domain, op)
        features[op] = {
            "phi": [f["phi"][i] for i in keep[op]] if op in keep else f["phi"],
            "psi": f["psi"][:signs[op]] if op in signs else f["psi"], "signs": op in signs,
            "of": len(f["phi"]), "roles": role,
            "uses": {k: {n: used(x, role) for n, x in c.get(k, {}).items()}
                     for k in ("phi", "psi")},
            "code": {k: c.get(k, {}) for k in ("phi", "psi")}}
    return {"domain": r.domain, "set": r.set, "method": r.method, "note": r.note,
            "features": features, "maps": layouts, "atoms": list(atoms),
            "names": list(names), "acts": list(acts),
            "decisions": list(decisions), "q": list(qs), "episodes": episodes}


def _lines(d: dict) -> str:
    """JSON with one entry of the long lists per line."""
    dump = functools.partial(json.dumps, separators=(",", ":"))
    parts = []
    for k, v in d.items():
        many = isinstance(v, list) and v and isinstance(v[0], list | tuple | dict)
        parts.append(f"{dump(k)}:" + ("[\n" + ",\n".join(map(dump, v)) + "\n]" if many
                                      else dump(v)))
    return "{" + ",\n".join(parts) + "}\n"


def together(files: list[Path]) -> rc.Recording:
    """One recording of the files of a method's modes."""
    r = rc.load(files[0])
    r.episodes, r.maps = [], {}
    for f in files:
        x = rc.load(f)
        mode = next(iter(x.success))
        r.success |= x.success
        r.maps |= {f"{mode} {n}": m for n, m in x.maps.items()}
        for e in x.episodes:
            e.steps = [(dataclasses.replace(d, layout=f"{mode} {d.layout}"), a, q)
                       for d, a, q in e.steps]
        r.episodes += x.episodes
    return r


def recordings(domain: str) -> Iterator[rc.Recording]:
    if domain in OLDER:
        yield from rc.recordings(domain)
        return
    by: dict = {}
    for f in sorted((rc.STORE / "final/raw" / domain).glob("*.pkl.gz")):
        by.setdefault(f.name.rpartition("__")[0], []).append(f)
    yield from map(together, by.values())


def shares(r: rc.Recording, i: int) -> dict[str, float]:
    """Mode -> mean over the seeds. Current runs have [within the step limit, within twice the
    plan's steps]; the older ones only the second."""
    return {m: round(sum(x[i] if isinstance(x, list) else x for x in v.values()) / len(v), 3)
            for m, v in sorted(r.success.items(), reverse=True)}


def file_name(*parts: str) -> str:
    return "episodes/" + re.sub(r"[^a-z0-9]+", "-", " ".join(parts).lower()).strip("-") + ".json"


def note(domain: str, distance: str, group: str) -> str:
    if (distance, group) == ("around", "D2L (greedy) with slack") and domain in FIVE:
        return f"The first of five D2L runs. Zero-shot success over the five: {FIVE[domain]}."
    return NOTE.get((domain, group), NOTE.get((distance, group), ""))


def entry(domain: str) -> tuple[dict, dict[str, str]]:
    """The domain's part of the index, and its episode files."""
    sets: dict[str, list] = {}
    for r in recordings(domain):
        if (named := label(domain, r.method)) is None:
            continue
        place, group, version = named
        distance = "" if domain not in BOTH or r.method == "none" else (
            "around" if r.method.startswith("around_") else "through")
        sets.setdefault(r.set, []).append((place, {
            "method": group, "version": version, "distance": distance,
            "note": note(domain, distance, group),
            "success": shares(r, 0), "twice": shares(r, 1)}, _lines(pack(r))))
    entries, files = [], {}
    for s in [s for s in SETS.get(domain, sets) if s in sets]:
        rows = sorted(sets[s], key=lambda x: x[0])
        for _, m, text in rows:  # small older domains: a file per set, else one per kind of method
            kind = "" if domain in OLDER else m["method"].split(" ")[0]
            m["file"] = file_name(domain, s, m["distance"].replace("through", ""), kind)
            m["at"] = len(files.setdefault(m["file"], []))
            files[m["file"]].append(text)
        entries.append({"title": set_title(domain, s),
                        "limit": LIMIT.get(f"{domain}, {s}", LIMIT.get(domain)),
                        "methods": [m for _, m, _ in rows]})
    old = domain in OLDER
    print(domain, {e["title"]: len(e["methods"]) for e in entries}, flush=True)
    return {"id": domain, "title": (CURRENT | OLDER)[domain], "older": old, "sets": entries,
            "methods": OLD_METHODS if old else METHODS, "later": {} if old else
            LATER_IN.get(domain, LATER), "laterAround": LATER_AROUND,
            "distances": DISTANCES if domain in BOTH else {},
            "old": OLD.get(domain, ""), "tested": TESTED.get(domain)}, {
                n: "[\n" + ",\n".join(ts) + "]\n" for n, ts in files.items()}


def main(argv: list[str]) -> int:
    out = Path(argv[0])
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    f = out / "index.json"
    index = {d["id"]: d for d in json.loads(f.read_text())["domains"]} if f.exists() else {}
    for domain in argv[1:] or (*CURRENT, *OLDER):
        index[domain], files = entry(domain)
        for name, text in files.items():
            (out / name).write_text(text)
    f.write_text(_lines({"domains": [index[d] for d in (*CURRENT, *OLDER) if d in index]}))
    for p in PAGE.iterdir():
        shutil.copy(p, out / p.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
