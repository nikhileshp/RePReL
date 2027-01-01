"""(phi_o, psi_o) of each Taxi operator at each stage, on an exact RDDL Taxi model.

Stages:
  0. Initial: phi^0 = the operator's PDDL DBN columns (``reprel.llm_start.pddl_start``),
     psi^0 = action name + role-or-other of each object argument (moves are not told apart).
  1. Refine: counterexample refinement of (phi, psi) on all rows (``abstraction.refine``).
  1b. Refine+Drop: the refined pair without the state columns about other passengers.
  (2. LLM proposals: next step.)
Each stage reports abstract states/actions, conflicting rows (model-irrelevance) and the
pi*-irrelevance check against exact Q*.

Usage (after ``python -m reprel.rddl.taxi_exact --layout five --passengers 2``):
    uv run python -m reprel.rddl.taxi_stages --layout five --passengers 2
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import asdict
from pathlib import Path

from reprel.abstraction.nodes import build_node_sets
from reprel.domains.taxi import TaxiDomain
from reprel.domains.taxi_planning import TAXI_OPERATORS, make_taxi_planner
from reprel.llm_start.pddl_start import pddl_starts
from reprel.planning.operators import OperatorInstance

from . import abstraction as ab
from .bridge import RDDLEnv, split_key
from .taxi import INSTANCE_DIR, adapter_for
from .taxi_exact import OUT, TERMINAL_REWARD

LOCATION_COLS = ("at(taxi,Location)", "at(P,Location)", "dest(P,Location)")


def static_relations(env: RDDLEnv) -> dict[str, set[tuple[str, str, str]]]:
    """Ternary boolean non-fluents of the instance, e.g. NBR(l, d, c)."""
    rel: dict[str, set[tuple[str, str, str]]] = {}
    for key, v in env._static.items():
        name, args = split_key(key)
        if len(args) == 3 and str(v) in ("True", "False") and bool(v):
            rel.setdefault(name, set()).add(args)  # type: ignore[arg-type]
    return rel


def run(layout: str, passengers: int, out_root: Path, log=print, suffix: str = "") -> dict:  # noqa: ANN001
    """``suffix``: of the folder, "_sampled" for the sampled states and learned Q-values."""
    d = out_root / f"{layout}_{passengers}p{suffix}"
    with open(d / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model, qs = saved["model"], saved["q"]
    layouts = getattr(model, "layouts", [layout])
    if len(layouts) > 1:
        from .taxi_exact import four_wall_layouts
        four_wall_layouts(len(layouts) - 1)
    dom = TaxiDomain(num_passengers=passengers, layout=layouts[0])
    relations: dict[str, set] = {}
    for name in layouts:  # static relations of every layout (union)
        env = RDDLEnv(adapter_for(dom), INSTANCE_DIR / f"{name}_{passengers}p.rddl")
        for r, triples in static_relations(env).items():
            relations.setdefault(r, set()).update(triples)
    nodes = build_node_sets(dom, TAXI_OPERATORS, states=model.states[:200])
    starts = pddl_starts(dom, make_taxi_planner())
    sig = TaxiDomain.predicates
    report: dict = {"layout": layout, "passengers": passengers, "operators": {}}
    for spec in TAXI_OPERATORS:
        log(f"== {spec.name}(P) on {layout}, {passengers} passengers")
        ns = nodes[spec.name]
        scols = ab.state_columns(ns)
        loc_cols = [c for c in scols if c.name in LOCATION_COLS]
        acols = ab.action_columns(["move", "pickup", "drop"], {"move": 1, "pickup": 1, "drop": 1},
                                  loc_cols, relations)
        cols = scols + ab.static_columns(ns, loc_cols) + acols
        groundings = []
        cache: dict[str, tuple[list[bool], list[bool]]] = {}
        for key, oq in qs.items():
            if not key.startswith(spec.name + "("):
                continue
            p = key[key.index("(") + 1:-1]
            inst: OperatorInstance = spec.instantiate((p,))
            cache[key] = ([inst.is_terminated(s, signature=sig) for s in model.states],
                          [inst.precondition_holds(s, signature=sig) for s in model.states])
            groundings.append((oq, {"P": p}))

        def outcome(oq, j):  # noqa: ANN001, ANN202
            beta, pre = cache[oq.op]
            return ab.COMPLETES if beta[j] else (ab.FAILS if not pre[j] else ab.CONTINUES)

        def reward(oq, i, r, j):  # noqa: ANN001, ANN202
            beta, pre = cache[oq.op]
            return r + (TERMINAL_REWARD if beta[j] else 0.0) - (
                TERMINAL_REWARD if (not beta[j] and not pre[j]) else 0.0)

        rows = ab.build_rows(spec.name, groundings, model, outcome, reward, cols,
                             instance_of=lambda s: frozenset(a for a in s.atoms
                                                             if a.pred == "wall"))
        dbn = starts[spec.name].dbn
        phi0 = sorted({a for a, _ in dbn.edges() if a in {c.name for c in scols}})
        psi0 = ["name", "role(0)"]
        op_key = lambda b, n=spec.name: f"{n}({b['P']})"  # noqa: E731
        stages = {}

        def record(stage: str, phi, psi, steps=None):  # noqa: ANN001, ANN202
            ev = ab.evaluate(rows, qs, phi, psi, op_key)
            stages[stage] = {
                "phi": list(phi), "psi": list(psi),
                "conflicting_rows": ab.n_conflicting(rows, phi, psi),
                **{k: v for k, v in asdict(ev).items()}, "pi_star": ev.pi_star,
                "steps": [asdict(s) for s in steps] if steps else [],
                "a_star": ab.evaluate_astar(rows, qs, phi, psi, op_key),
            }
            log(f"  [{stage}] phi={list(phi)} psi={list(psi)}: {ev.abstract_states} abstract "
                f"states, {ev.abstract_actions} abstract actions, conflicts "
                f"{stages[stage]['conflicting_rows']}, unsafe {ev.unsafe_abstract_states} "
                f"({ev.unsafe_ground_states} ground), max loss {ev.max_loss:.3g}")

        record("initial", phi0, psi0)
        phi1, psi1, steps = ab.refine(rows, cols, phi0, psi0, model=model, log=log, fixed=psi0)
        record("refine", phi1, psi1, steps)
        other = {c.name for c in scols if c.other}
        phi1b = [c for c in phi1 if c not in other]
        record("refine+drop", phi1b, psi1)
        # Action pruning: remove abstract actions that are never optimal (exact Q*), then
        # refine again on the rows that are left, starting from the PDDL phi^0 and psi^1.
        pruned = ab.never_optimal(rows, qs, psi1, op_key)
        bs = ab.keys(rows, psi1)
        kept = [k for k in range(len(rows)) if bs[k] not in pruned]
        log(f"  prune: never optimal {[dict(zip(psi1, b)) for b in pruned]}")
        sub = ab.restrict(rows, kept)
        phi2, psi2, steps2 = ab.refine(sub, cols, phi0, psi1, model=model, log=log, fixed=psi1)
        ev = ab.evaluate(sub, qs, phi2, psi2, op_key)
        stages["prune+refine"] = {
            "pruned": [dict(zip(psi1, b)) | {"rows": n} for b, n in pruned.items()],
            "phi": phi2, "psi": psi2, "conflicting_rows": ab.n_conflicting(sub, phi2, psi2),
            **asdict(ev), "pi_star": ev.pi_star, "steps": [asdict(x) for x in steps2],
            "a_star": ab.evaluate_astar(sub, qs, phi2, psi2, op_key),
        }
        log(f"  [prune+refine] phi={phi2} psi={psi2}: {ev.abstract_states} abstract states, "
            f"{ev.abstract_actions} abstract actions, conflicts "
            f"{stages['prune+refine']['conflicting_rows']}, unsafe {ev.unsafe_abstract_states}")
        # Per-instance model-irrelevance (counterexample pairs only within one instance), then
        # pi*-irrelevance across instances (static columns enter only here).
        phi3, psi3, steps3 = ab.refine(sub, cols, phi0, psi1, model=model, log=log,
                                       by_instance=True, fixed=psi1)
        phi3, steps3b = ab.pi_refine(sub, qs, cols, phi3, psi3, op_key, log=log)
        ev = ab.evaluate(sub, qs, phi3, psi3, op_key)
        stages["prune+refine/instance"] = {
            "phi": phi3, "psi": psi3,
            "conflicting_rows_within_instance": ab.n_conflicting(sub, phi3, psi3,
                                                                 by_instance=True),
            **asdict(ev), "pi_star": ev.pi_star,
            "steps": [asdict(x) for x in steps3 + steps3b],
            "a_star": ab.evaluate_astar(sub, qs, phi3, psi3, op_key),
        }
        log(f"  [prune+refine/instance] phi={phi3} psi={psi3}: {ev.abstract_states} abstract "
            f"states, unsafe {ev.unsafe_abstract_states} ({ev.unsafe_ground_states} ground)")
        report["operators"][spec.name] = {"rows": len(rows), "groundings": len(groundings),
                                          "stages": stages}
    (d / "stages.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layout", default="five")
    ap.add_argument("--passengers", type=int, default=2)
    ap.add_argument("--out", default=str(OUT / "models"))
    a = ap.parse_args(argv)
    run(a.layout, a.passengers, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
