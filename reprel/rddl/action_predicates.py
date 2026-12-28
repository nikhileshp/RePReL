"""The refined abstraction of every operator when Refine starts from the action predicates over the
operator's object P and any other object Q, and no predicate names an object
(results/studies/action_predicates/README.md).

    python -m reprel.rddl.action_predicates refine <domain> <operator> [--named]
    python -m reprel.rddl.action_predicates table

``refine`` also counts the state predicates that the a* test alone would remove: a predicate can go
if every abstract state still has a shared optimal abstract action with one Q-value. ``--named``
keeps the names of objects in the state predicates, to tell the two changes apart.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from . import abstraction as ab
from . import grid_domains as gd
from . import grid_methods as gm
from . import planning_eval as pe
from .planning_domains import DOMS

HOME = Path("results/studies/action_predicates")
OLD = Path("results/studies/refine_prune/abstractions.json")
OPS = [*gd.OPS, ("logistics", "load"), ("logistics", "deliver")]


def shrink(fails, phi: list[str]) -> dict:  # noqa: ANN001
    """The predicates that can go one at a time, and those left when they go one after another
    (each time the one that leaves the fewest abstract states). ``fails(phi)``: (ground states that
    fail the a* test, abstract states)."""
    start = fails(phi)
    single = [p for p in phi if fails([q for q in phi if q != p])[0] <= start[0]]
    left, size = list(phi), start[1]
    while True:
        tried = [(f[1], p) for p in left
                 if (f := fails([q for q in left if q != p]))[0] <= start[0]]
        if not tried:
            return {"fail_a_star": start[0], "each_can_go": single, "left": left,
                    "left_states": size}
        size, p = min(tried)
        left.remove(p)


def table_of(dom: str, op: str, named: bool):  # noqa: ANN201
    """(rows, Q-values, their key, state and action predicates of Refine and Prune, removed
    abstract actions, conflicting rows left, PDDL start)."""
    quiet = lambda s: print("   ", s.strip(), flush=True)  # noqa: E731
    if dom in DOMS:
        return pe.refined_table(DOMS[dom], op, log=quiet)
    train = gm_train(dom, op)
    if named:
        train.env.dom = replace(train.env.dom, things=frozenset())
    return gm.refine_and_prune(gm.lifted_table(train), quiet)


def gm_train(dom: str, op: str) -> gm.Train:
    if dom == "goldminer":  # its exact training set is too large
        from .grid_sampled import saved
        out = saved(dom, op)
        out.env.dom = gd.grid(dom)  # the pickled one predates ``Grid.things``
        return out
    g = gd.grid(dom)
    return gm.Train(gd.Env(g, op, g.instances(op, "train")))


def refine(dom: str, op: str, named: bool) -> dict:
    t0 = time.time()
    rows, qs, key, phi, psi, pruned, conflicts, start = table_of(dom, op, named)

    def fails(ph: list[str]) -> tuple[int, int]:
        e = ab.evaluate_astar(rows, qs, ph, psi, key)
        return e["ground_states_failing_a_star"], e["abstract_states"]

    e = ab.evaluate_astar(rows, qs, phi, psi, key)
    out = {"phi": phi, "psi": psi, "states": e["abstract_states"], "unsafe": e["unsafe_states"],
           "pruned": [str(b) for b in pruned], "start": start, "conflicts": conflicts,
           "actions": sorted({str(b) for b in ab.keys(rows, psi)}),
           "a_star_test": shrink(fails, phi), "seconds": round(time.time() - t0)}
    place = HOME / ("named" if named else "lifted") / f"{dom}_{op}.json"
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return out


def stages(dom: str, op: str) -> dict:
    """Taxi and Box World, from the files that ``taxi_stages`` and ``bw_stages`` wrote."""
    d = json.loads((HOME / f"stages_{dom}.json").read_text())["operators"][op]["stages"]
    s = d["prune+refine"]
    return {"phi": s["phi"], "psi": s["psi"], "states": s["abstract_states"],
            "unsafe": s["unsafe_abstract_states"], "conflicts": s["conflicting_rows"],
            "pruned": [[b["name"], b["role(0)"]] for b in s["pruned"]]}


def table() -> dict:
    """abstractions.json, in the form that ``prompt_ablation`` reads, and old against new."""
    old, new = json.loads(OLD.read_text()), {}
    for dom, op in [("taxi", "pickup"), ("taxi", "drop"), ("boxworld", "pick_key"),
                    ("boxworld", "unlock"), *OPS]:
        r = stages(dom, op) if dom in ("taxi", "boxworld") else json.loads(
            (HOME / "lifted" / f"{dom}_{op}.json").read_text())
        new[f"{dom}/{op}"] = {k: r[k] for k in ("phi", "psi", "states", "unsafe", "pruned")}
    (HOME / "abstractions.json").write_text(json.dumps(new, indent=1))
    print("| operator | state predicates | abstract states, before / now | unsafe, before / now |")
    print("|---|---|---|---|")
    for k, v in new.items():
        o = old.get(k, {})
        print(f"| {k} | {', '.join(v['phi'])} | {o.get('states', '-')} / {v['states']} "
              f"| {o.get('unsafe', '-')} / {v['unsafe']} |")
    return new


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["refine", "table"])
    ap.add_argument("domain", nargs="?")
    ap.add_argument("operator", nargs="?")
    ap.add_argument("--named", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "table":
        table()
    else:
        refine(a.domain, a.operator, a.named)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
