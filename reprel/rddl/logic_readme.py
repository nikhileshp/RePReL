"""Writes the definitions and abstractions of ``logic_library`` out (results/studies/logic).

    python -m reprel.rddl.logic_readme

definitions.json, abstractions.json and README.md come from the formulas that ``logic_check``
evaluates. Whether a feature states a distance is read off its expanded formulas.
"""

# ruff: noqa: E501 - text for tables
from __future__ import annotations

import json
import re
from collections import Counter

from . import logic_library as lib
from . import prompt_ablation as pa
from .logic import DEFINED, PLACES, show
from .logic_check import HOME, formulas, written

DISTANCE, SECOND, OTHER = "distance", "second cell", ""
MEANING = {
    "at(T, l)": "T is on cell l", "here": "the agent's cell",
    "next(l, d)": "the cell next to l in direction d",
    "go(k, d)": "the cell k steps from the agent in direction d",
    "beyond(l, d, m)": "cell m lies further in direction d than l: the order of rows or columns",
    "within(l, k, m)": "m is at most k steps from l, ignoring walls",
    "longer(d, l)": "l is further away along d's axis than along the other axis",
    "closer(m, l), lessFar(a, b, c, e)": "comparisons of two distances",
    "right(d), left(d), back(d)": "d after a turn", "to, arg, way": "the action's cell, object and "
    "turn direction", "act(x)": "the action's name is x",
    "hp(o), dmg(o)": "hit points; damage of one strike (skeleton 1, dragon 2, wraith 3)",
    "∃≥k x (F)": "F holds for at least k values of x", "Σx: F (t)": "the sum of t over all x with F",
    "listed(m, l)": "m comes before l in the simulator's list: not a property of the state",
}
DOMAINS = {"taxi": "Taxi", "boxworld": "Box World", "minigrid": "MiniGrid",
           "dungeon": "Dungeon World", "office": "Office", "craftworld": "CraftWorld",
           "goldminer": "Gold Miner"}


def expanded(text: str) -> str:
    """The formula with the auxiliary predicates and places it uses, for searching."""
    done, todo, out = set(), [text], []
    while todo:
        t = todo.pop()
        out.append(t)
        for w in set(re.findall(r"\w+", t)) - done:
            done.add(w)
            todo += [DEFINED[w][1]] if w in DEFINED else [PLACES[w]] if w in PLACES else []
    return " ; ".join(out)


def kind(fs: list[str]) -> str:
    text = expanded(" ; ".join(fs))
    if "atleast" in text and "near5x5" in text:  # counts what is in the window, not a gap to T
        return SECOND
    if re.search(r"beyond\(go\(|within\(\w+, [2-9]|\blonger\(|\bcloser\(|\blessFar\(", text):
        return DISTANCE
    two = r"go\(2|wall\(go\(1|wall\(to|within\(to, 1|eastPart"
    return SECOND if re.search(two, text) else OTHER


def compact(fs: list[str]) -> list[str]:
    """One line for formulas that differ only in the direction or the axis."""
    out: dict[str, set] = {}
    for f in fs:
        ways = set(re.findall(r"\b[NSWE]\b", f))
        t = re.sub(r"\b[NSWE]\b", "D", f) if len(ways) == 1 else f
        out.setdefault(t, set()).update(ways)
    lines: list[str] = []
    for t, ways in out.items():
        if " D" in t or "(D" in t:
            lines.append(f"D = {', '.join(sorted(ways, key='NSWE'.index))}: {show(t)}")
        else:
            lines.append(show(t))
    swap = lambda s: re.sub("vertical|horizontal", lambda m: {  # noqa: E731
        "vertical": "horizontal", "horizontal": "vertical"}[m[0]], s)
    short, seen = [], set()
    for x in lines:
        if x in seen:
            continue
        if swap(x) != x and swap(x) in lines:
            seen.add(swap(x))
            x = "both axes: " + x
        short.append(x)
    return short


def base(use: str) -> str:
    return use.partition("(")[0]


def main() -> int:
    ops = written()
    check = json.loads((HOME / "check.json").read_text())
    kinds = {n: kind(fs) for t in (lib.FEATURES, lib.ACTIONS) for n, (_, _, fs) in t.items()}
    # a feature applied to a place that compares distances states one itself
    use_kind = lambda u: DISTANCE if "earest" in u else kinds[base(u)]  # noqa: E731
    used = Counter(base(u) for op in ops.values() for x in op.values()
                   for u in {base(u) for u in x["phi"] + x["psi"]})
    defs = {n: {"part": part, "parameters": list(p), "meaning": m, "formulas": fs,
                "printed": compact(fs), "states": kinds[n], "picks": used[n]}
            for part, t in (("state", lib.FEATURES), ("action", lib.ACTIONS))
            for n, (p, m, fs) in t.items() if used[n]}
    needed = expanded(" ; ".join(f for d in defs.values() for f in d["formulas"])
                      + " " + " ".join(u for op in ops.values() for x in op.values()
                                       for u in x["phi"] + x["psi"]))
    words = set(re.findall(r"\w+", needed))
    aux = {n: {"parameters": list(p), "formula": f} for n, (p, f) in DEFINED.items() if n in words}
    places = {n: f for n, f in PLACES.items() if n in words}
    (HOME / "definitions.json").write_text(json.dumps(
        {"features": defs, "auxiliary": aux, "places": places}, indent=1))

    table, out, safe = [], {}, {}
    for key, runs in ops.items():
        dom, op = key.split("/")
        for n, x in runs.items():
            pick = min(pa.history(pa.HOME / "proposals", dom, op, "with", n),
                       key=lambda h: pa.least(h["result"]))
            r, c = pick["result"], check[key][str(n)]
            uses = x["phi"] + x["psi"]
            far = [u for u in uses if use_kind(u) == DISTANCE]
            two = [u for u in uses if use_kind(u) == SECOND]
            same = all(not c[s][k][w] for s in c for k in ("states", "actions", "pairs")
                       for w in ("coarser", "finer")) and not any(c[s]["code_errors"] for s in c)
            order = any(y in " ".join(uses) for y in ("firstNearest", "firstListed"))
            out[f"{key}/run{n}"] = {
                "name": x["name"], "candidate": f"r{pick['round']}c{pick['index']}",
                "phi": x["phi"], "psi": x["psi"], "distance": far, "second_cell": two,
                "uses_list_order": order, "matches": same, "abstract_states": r["abstract_states"],
                "unsafe": r["unsafe"], "checked": {s: {k: c[s][k]["n"] for k in (
                    "states", "actions")} for s in c}}
            safe[key, n] = pa.least(r)
            table.append(f"| {n} | {x['name']} | {', '.join(x['phi'])} | {', '.join(x['psi'])} | "
                         f"{len(far)} | {len(two)} | {r['abstract_states']} | {r['unsafe']} |")
    (HOME / "abstractions.json").write_text(json.dumps(out, indent=1))

    total = {s: {k: sum(x["checked"][s][k] for x in out.values()) for k in ("states", "actions")}
             for s in ("train", "test")}
    free = [x for x in out.values() if not x["distance"]]
    lines = [
        "# The LLM's picked abstractions in first-order logic", "",
        "The picks of `studies/refine_prune` (prompt with the refined abstraction, the rule so far, "
        f"five runs per operator): {len(out)} abstractions of {len(ops)} operators. Blocksworld, "
        "Hanoi and Logistics are not included.", "",
        f"- **Match:** {sum(x['matches'] for x in out.values())} of {len(out)} abstractions group "
        "states, actions and pairs exactly as the LLM's code does, in both directions, on the "
        "training states and on larger test maps.",
        f"- **Compared:** {total['train']['states']:,} states and {total['train']['actions']:,} "
        f"actions in training, {total['test']['states']:,} and {total['test']['actions']:,} on "
        "larger maps, summed over the abstractions (at most 20,000 states per operator and map set; "
        "on larger maps of the grid domains, states met on random walks). No Q-value of a test map "
        "is used. This is a test on these states, not a proof for all states.",
        f"- **Distances:** {len(out) - len(free)} abstractions use at least one feature that states "
        f"a distance, {len(free)} use none. Of these {len(free)}, "
        f"{sum(not x['second_cell'] for x in free)} also never look at a second cell.",
        f"- **Safe on the training data:** {sum(x['unsafe'] == 0 for x in free)} of the "
        f"{len(free)} without a distance, {sum(x['unsafe'] == 0 for x in out.values() if x['distance'])}"
        f" of the {len(out) - len(free)} with one.", "",
        "## What is not plain first-order logic", "",
        "- **The simulator's list order.** " + ", ".join(
            f"{k} ({v['name']})" for k, v in out.items() if v["uses_list_order"])
        + ". Coffee can be on two cells. These features take the closest one, and on a tie the first "
        "in the list, or simply the first in the list. The relation `listed` stands for that order.",
        "- **Comparisons of two distances** (`longer`, `closer`, `lessFar`) hold for maps of any "
        "size only with addition on row and column numbers.",
        "- **Sums of damage** in Dungeon World (`Σ`) need numbers. The values are small and "
        "capped, but hit points are compared with a sum.",
        "- **One laser, one bomb supply, one gold.** The Gold Miner code takes the first object of "
        "a kind. The formulas use the names Laser, Bomb and Gold for it.", "",
        "## Reading the formulas", "",
        "A feature is a finite family of formulas; its value says which of them hold. An abstract "
        "state is the vector of the state features, an abstract action the action's name with the "
        "vector of the action features. T is the feature's target. Directions: N, S, W, E. "
        "`states` says **distance** if a formula states a gap of two or more, a number of steps "
        "or a comparison of distances, and **second cell** if it does not, but looks two cells ahead.",
        "", "| symbol | meaning |", "|---|---|",
        *(f"| `{k}` | {v} |" for k, v in MEANING.items()), "",
        "Everything else (holding, locked, open, soft, facing, ...) is a fact of the domain, with "
        "`open(l)`: the agent can enter l. `next` and `beyond` come from the cells' row and column "
        "numbers, which the features' code reads.", "",
        "| auxiliary predicate | formula |", "|---|---|",
        *(f"| `{n}({', '.join(x['parameters'])})` | {show(x['formula'])} |" for n, x in aux.items()),
        "", "| place | meaning | l is this place if |", "|---|---|---|",
        *(f"| `{n}` | {lib.PLACE_MEANING[n]} | {show(f)} |" for n, f in places.items()),
        "| `goal` | the destination of passenger P | |",
        "| `ring`, `eastPart` | the 8 cells around the agent; the window's cells to the east | |",
    ]
    for dom, title in DOMAINS.items():
        mine = {k: v for k, v in ops.items() if k.startswith(dom + "/")}
        count = Counter(n for op in mine.values() for x in op.values()
                        for n in {base(u) for u in x["phi"] + x["psi"]})
        lines += ["", f"## {title}", "", "| feature | meaning | formulas | states | picks |",
                  "|---|---|---|---|---|"]
        for n in sorted(count, key=lambda n: (defs[n]["part"] != "state", -count[n], n)):
            d = defs[n]
            args = f"({', '.join(d['parameters'])})" if d["parameters"] else ""
            lines.append(f"| `{n}{args}`"
                         f"{' (action)' if d['part'] == 'action' else ''} | {d['meaning']} | "
                         f"{'<br>'.join(d['printed'])} | {d['states']} | {count[n]} |")
        for key, runs in mine.items():
            lines += ["", f"### {key}", "", "| run | name | state features | action features | "
                      "distance features | second cell | abstract states | unsafe |",
                      "|---|---|---|---|---|---|---|---|",
                      *(t for t, k in zip(table, [k for k, v in ops.items() for _ in v],
                                          strict=True) if k == key)]
            n = min(runs, key=lambda n, key=key: safe[key, n])
            lines += ["", f"Best of the five by the rule so far: run {n}, "
                      f"**{runs[n]['name']}**.", ""]
            for part, t in (("phi", lib.FEATURES), ("psi", lib.ACTIONS)):
                for u in runs[n][part]:
                    lines.append(f"- `{u}`: " + "; ".join(compact(formulas(u, t))))
    (HOME / "README.md").write_text("\n".join(lines).replace("|| ", "| ") + "\n")
    per = {dom: len({base(u) for k, op in ops.items() if k.startswith(dom + "/")
                     for x in op.values() for u in x["phi"] + x["psi"]}) for dom in DOMAINS}
    print("features", len(defs), per, Counter(d["states"] for d in defs.values()))
    print("\n".join(lines[4:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
