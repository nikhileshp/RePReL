"""The recordings as the files the page reads.

    PYTHONHASHSEED=0 GRID_SAMPLED=1 python -m reprel.viz.pack <folder> [domain ...]

Writes ``index.json`` (domains, test sets, methods, success), one JSON file per test set under
``episodes/`` and the page itself. Packed recordings are kept in the store, so only new ones are
packed. In a recording file every atom, abstract action, decision and
row of Q-values stands once and is referred to by its position.
"""

from __future__ import annotations

import functools
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from . import record as rc

PAGE = Path(__file__).parent / "page"
STATIC = ("wall", "smaller")  # atoms that never change, kept once per layout
MANY, SHOWN = 60, 40  # with more state features than MANY, the SHOWN that vary most are kept

DOMAINS = {"taxi": "Taxi", "boxworld": "Box World", "minigrid": "MiniGrid",
           "dungeon": "Dungeon World", "office": "Office", "craftworld": "CraftWorld",
           "goldminer": "Gold Miner", "blocksworld": "Blocksworld", "hanoi": "Hanoi",
           "logistics": "Logistics"}
SETS = {
    "taxi": {"walls_new_2p": "4x4, new walls", "five_2p": "5x5", "six_open_2p": "6x6, open",
             "six_walls_2p": "6x6, walls", "four_open_3p": "4x4, 3 passengers"},
    "boxworld": {"new6": "6x6, new layouts", "eight": "8x8", "three": "3 boxes",
                 "four": "4 boxes", "five": "5 boxes", "ten": "10x10", "twelve": "12x12"}}
WORDS = {"blocks6": "6 blocks", "disks6": "6 disks", "disks7": "7 disks",
         "c4b3": "4 cities, 3 boxes", "c6b4": "6 cities, 4 boxes"}
# the same methods in the same order for every domain; where one has versions, a second menu
METHODS = ("Ours", "Expert-written", "PDDL with refinement", "D2L MaxSAT", "GRL", "No abstraction")
# the K of D2L MaxSAT with the most success after few-shot (the mean over the domain's test sets of
# the whole task, or of the operators); on a tie the best zero-shot, then K = 9
BEST_K = dict.fromkeys(DOMAINS, 9) | {"taxi": 12, "blocksworld": 5}
ONE = {"ours": "one chosen candidate", "dfoci": "", "expert": "", "refined": "",
       "maxsat_qual": "K = 12", "grl": "K = 9", "none": "with operators",
       "flat": "without operators"}
GROUP = {"ours": "Ours", "haiku": "Ours", "dfoci": "Expert-written", "expert": "Expert-written",
         "refined": "PDDL with refinement", "maxsat": "D2L MaxSAT", "grl": "GRL",
         "none": "No abstraction", "flat": "No abstraction"}
# no published abstraction exists for the first three, and none is defined yet for the others
MISSING = {"Expert-written": ("minigrid", "dungeon", "goldminer",
                              "blocksworld", "hanoi", "logistics")}


def label(domain: str, method: str) -> tuple[tuple, str, str] | None:
    """Place in the menus, method and version, or None for a recording the page leaves out."""
    name, _, kind = method.partition(" / ")
    alone = kind == "no operators"
    if m := re.fullmatch(r"haiku_(?:named_)?(\d)", name):
        group, version = "Ours", f"proposal run {int(m[1]) + 1}"
    elif m := re.fullmatch(r"(?:maxsat_chg|d2l_maxsat)_k(\d+)", name):
        group, version = "D2L MaxSAT", f"K = {m[1]}"
    elif name in ONE:
        group, version = GROUP[name.partition("_")[0]], ONE[name]
    else:
        return None
    if domain in MISSING.get(group, ()):
        return None
    if group == "D2L MaxSAT" and (alone or version != f"K = {BEST_K[domain]}"):
        return None
    if alone:
        version = "without operators" if name == "none" else f"{version}, without operators"
    return (METHODS.index(group), "without" in version, version), group, version


def set_title(domain: str, s: str) -> str:
    if ", " in s and domain in ("blocksworld", "hanoi", "logistics"):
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


@functools.cache
def _grid(domain: str, op: str) -> dict:
    from reprel.rddl import grid_run as gr
    return {n: h["cand"] for n, h in gr.haiku_runs(domain, op).items()}


def candidate(domain: str, method: str, op: str) -> dict:
    """The proposed or written features of a method, {} for the others."""
    name = method.split(" / ")[0]
    if domain == "taxi":
        from reprel.rddl import taxi_cells as tc
        return tc.table_candidate(op, name) if name.startswith(("ours", "haiku")) else {}
    if domain == "boxworld":
        from reprel.rddl import bw_eval_ours as bo
        from reprel.rddl import bw_larger as bl
        if name.startswith("haiku"):
            from reprel.rddl.proposal_picks import ROUNDS, picks
            return picks("boxworld")[ROUNDS][op][int(name[6:])]["cand"]
        if not name.startswith("ours"):
            return {}
        c = bo.select(op) if name == "ours" else next(
            h for h in bo.candidates(op) if (h["round"], h["index"]) == bl.PICKS[name][op])
        return c["cand"]
    if domain in ("blocksworld", "hanoi", "logistics"):
        return _planning(domain, op).get(name, {}) if name.startswith(("haiku", "expert")) else {}
    return _grid(domain, op).get(name, {}) if name.startswith("haiku") else {}


ROLES = {"pick_key": ("K",), "pickup": ("P",), "drop": ("P",)}  # Taxi and Box World
BOX = {"unlock": ("L",)}


def roles(domain: str, op: str) -> tuple[str, ...]:
    """The names of the operator's parameters."""
    if op in ("", "task"):
        return ()
    if domain in ("taxi", "boxworld"):
        return (ROLES | BOX)[op]
    if domain in ("blocksworld", "hanoi", "logistics"):
        from reprel.rddl.planning_domains import DOMS
        return next(o for o in DOMS[domain].operators if o.name == op).roles
    from reprel.rddl import grid_domains as gd
    return gd.grid(domain).operators[op].roles


def used(code: str, names: tuple[str, ...]) -> list[str]:
    """The operator's parameters that a feature's code reads: P["X"], or P where there is one."""
    body = code.split(":", 1)[1]
    found = [n for n in names if re.search(rf"P\[['\"]{n}['\"]\]", body)]
    return found or (list(names) if re.search(r"\bP\b", body) else [])


# --------------------------------------------------------------------------------------- maps
@functools.cache
def _grid_maps(domain: str, s: str) -> dict[str, dict]:
    from reprel.rddl import grid_task as gt
    return {str(i): rc.layout_map(starts[:1]) for i, starts in
            enumerate(gt.Task(domain, s).layouts)}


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
    maps = getattr(r, "maps", None) or _grid_maps(r.domain, r.set)
    keep = columns(r)
    atoms, acts, decisions, qs, layouts = Table(), Table(), Table(), Table(), {}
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
            (g, -1 if d.abstract is None else acts(action(op, b)), int(k))
            for g, b, k in d.actions)))

    episodes = [[e.mode, e.seed, e.start, e.fewest, e.end, moving(e.last),
                 [(decision(d), a, qs(tuple(q))) for d, a, q in e.steps]]
                for e in sorted(r.episodes, key=lambda e: (e.mode, e.seed, e.start))]
    features = {}
    for op, f in r.features.items():
        c, names = candidate(r.domain, r.method, op), roles(r.domain, op)
        features[op] = {
            "phi": [f["phi"][i] for i in keep[op]] if op in keep else f["phi"],
            "psi": f["psi"][:signs[op]] if op in signs else f["psi"], "signs": op in signs,
            "of": len(f["phi"]), "roles": names,
            "uses": {k: {x["name"]: used(x["code"], names) for x in c.get(k, [])}
                     for k in ("phi", "psi")},
            "code": {k: {x["name"]: x["code"].strip() for x in c.get(k, [])}
                     for k in ("phi", "psi")}}
    return {"domain": r.domain, "set": r.set, "method": r.method, "note": r.note,
            "features": features, "maps": layouts, "atoms": list(atoms), "acts": list(acts),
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


def packed(f: Path, domain: str) -> str:
    """The packed text of a recording, from the store if it is newer than the recording."""
    to = rc.STORE / "packed" / domain / f.name.replace(".pkl.gz", ".json")
    if not to.exists() or to.stat().st_mtime < f.stat().st_mtime:
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(_lines(pack(rc.load(f))))
    return to.read_text()


def main(argv: list[str]) -> int:
    out = Path(argv[0])
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    index = []
    for domain, title in DOMAINS.items():
        sets: dict[str, list] = {}
        for f in sorted((rc.STORE / "raw" / domain).glob("*.pkl.gz")):
            r = rc.load(f)
            if (named := label(domain, r.method)) is None:
                continue
            place, group, version = named
            sets.setdefault(r.set, []).append((place, {
                "method": group, "version": version, "success": {
                    m: round(sum(v.values()) / len(v), 3)
                    for m, v in sorted(r.success.items(), reverse=True)}}, packed(f, domain)))
        entries = []
        for s in [s for s in SETS.get(domain, sets) if s in sets]:
            rows = sorted(sets[s], key=lambda x: x[0])
            name = "episodes/" + re.sub(r"[^a-z0-9]+", "-", f"{domain} {s}".lower()) + ".json"
            (out / name).write_text("[\n" + ",\n".join(t for *_, t in rows) + "]\n")
            entries.append({"title": set_title(domain, s), "file": name,
                            "methods": [m for _, m, _ in rows]})
        if entries:
            index.append({"id": domain, "title": title, "sets": entries,
                          "missing": [m for m, where in MISSING.items() if domain in where]})
        print(domain, {e["title"]: len(e["methods"]) for e in entries}, flush=True)
    (out / "index.json").write_text(_lines({"methods": METHODS, "domains": index}))
    for f in PAGE.iterdir():
        shutil.copy(f, out / f.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
