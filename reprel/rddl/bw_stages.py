"""(phi_o, psi_o) of each Box World operator at each stage, on the exact RDDL Box World model.

Same stages and tests as Taxi (reprel.rddl.taxi_stages, Nick's Dec 21 flow):
  0. Initial: phi^0 = the operator's PDDL DBN columns, psi^0 = action name + role of the target.
  1. Refine: counterexample refinement (model-irrelevance).
  1b. Refine+Drop: without the columns about other objects of the operator's type.
  2. Prune+Refine: drop abstract actions never optimal under exact Q*, refine again.
  3. Per instance: counterexamples paired within one layout, then add columns until the
     abstraction is a*-irrelevant across layouts (equal Q* of the shared optimal action).
Each stage reports pi*- and a*-irrelevance against exact Q*.

    uv run python -m reprel.rddl.bw_stages --set train
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import asdict, replace
from pathlib import Path

from reprel.abstraction.nodes import build_node_sets
from reprel.domains.boxworld import DYNAMIC_PREDS, BoxWorldDomain
from reprel.domains.boxworld_planning import BOXWORLD_OPERATORS, make_boxworld_planner
from reprel.llm_start.pddl_start import pddl_starts
from reprel.planning.operators import OperatorInstance

from . import abstraction as ab
from .boxworld import ADAPTER, INSTANCE_DIR, to_rddl_state
from .bridge import RDDLEnv
from .bw_exact import OUT, SIG
from .taxi_exact import TERMINAL_REWARD
from .taxi_stages import static_relations

THINGS = ("key", "lock")  # no predicate names a key or a lock


class RddlBoxWorld(BoxWorldDomain):
    """The Python domain seen through the RDDL fluents: no sensor atoms, colour-free names."""

    predicates = {k: v for k, v in BoxWorldDomain.predicates.items() if k not in DYNAMIC_PREDS}

    def reset(self, rng):  # noqa: ANN001, ANN201
        return to_rddl_state(super().reset(rng), self.cfg.goal_length)

    def step(self, state, action, rng):  # noqa: ANN001, ANN201
        tr = super().step(state, action, rng)
        ns = tr.next_state.with_atoms(
            remove=[a for a in tr.next_state.atoms if a.pred in DYNAMIC_PREDS])
        return replace(tr, next_state=ns)


def run(set_name: str, out_root: Path, log=print) -> dict:  # noqa: ANN001
    d = out_root / set_name
    with open(d / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model, qs = saved["model"], saved["q"]
    layouts = model.layouts
    relations: dict[str, set] = {}
    for name in layouts:
        env = RDDLEnv(ADAPTER, INSTANCE_DIR / f"{name}.rddl")
        for r, triples in static_relations(env).items():
            relations.setdefault(r, set()).update(triples)
    layout_of = {model.states[i]: n for lo, hi, n in model.bounds for i in range(lo, hi)}
    dom = RddlBoxWorld(size=6, goal_length=2, fixed_colours=True)
    nodes = build_node_sets(dom, BOXWORLD_OPERATORS, states=model.states[:400] + model.states[-400:])
    starts = pddl_starts(dom, make_boxworld_planner())
    report: dict = {"set": set_name, "layouts": layouts, "operators": {}}
    for spec in BOXWORLD_OPERATORS:
        log(f"== {spec.name} on {set_name}")
        ns = nodes[spec.name]
        scols = ab.state_columns(ns, THINGS)
        loc_cols = [c for c in scols if c.name.startswith("at(") and not c.other]
        acols = ab.action_columns(["move"], {"move": 1}, loc_cols, relations)
        cols = scols + ab.static_columns(ns, loc_cols, nameless=THINGS) + acols
        groundings, cache = [], {}
        param = spec.params[0][0]
        for key, oq in qs.items():
            if not key.startswith(spec.name + "(") or not oq.states:
                continue
            x = key[key.index("(") + 1:-1]
            inst: OperatorInstance = spec.instantiate((x,))
            cache[key] = ([inst.is_terminated(s, signature=SIG) for s in model.states],
                          [inst.precondition_holds(s, signature=SIG) for s in model.states])
            groundings.append((oq, {param: x}))

        def outcome(oq, j):  # noqa: ANN001, ANN202
            beta, pre = cache[oq.op]
            return ab.COMPLETES if beta[j] else (ab.FAILS if not pre[j] else ab.CONTINUES)

        def reward(oq, i, r, j):  # noqa: ANN001, ANN202
            beta, pre = cache[oq.op]
            return r + (TERMINAL_REWARD if beta[j] else 0.0) - (
                TERMINAL_REWARD if (not beta[j] and not pre[j]) else 0.0)

        rows = ab.build_rows(spec.name, groundings, model, outcome, reward, cols,
                             instance_of=layout_of.__getitem__)
        dbn = starts[spec.name].dbn
        phi0 = sorted({a for a, _ in dbn.edges() if a in {c.name for c in scols}})
        psi0 = ["name", "role(0)"]
        op_key = lambda b, n=spec.name, p=param: f"{n}({b[p]})"  # noqa: E731
        stages = {}

        def record(stage, phi, psi, sub=rows, steps=None, extra=None):  # noqa: ANN001, ANN202
            ev = ab.evaluate(sub, qs, phi, psi, op_key)
            st = {"phi": list(phi), "psi": list(psi),
                  "conflicting_rows": ab.n_conflicting(sub, phi, psi),
                  **asdict(ev), "pi_star": ev.pi_star,
                  "steps": [asdict(s) for s in steps] if steps else [],
                  "a_star": ab.evaluate_astar(sub, qs, phi, psi, op_key), **(extra or {})}
            stages[stage] = st
            log(f"  [{stage}] phi={list(phi)} psi={list(psi)}: {ev.abstract_states} abstract "
                f"states, {ev.abstract_actions} abstract actions, conflicts "
                f"{st['conflicting_rows']}, unsafe {ev.unsafe_abstract_states}, "
                f"a* {st['a_star']['a_star']} (eps {st['a_star']['max_q_spread']:.3g})")

        record("initial", phi0, psi0)
        phi1, psi1, steps = ab.refine(rows, cols, phi0, psi0, model=model, log=log, fixed=psi0)
        record("refine", phi1, psi1, steps=steps)
        other = {c.name for c in scols if c.other}
        record("refine+drop", [c for c in phi1 if c not in other], psi1)
        pruned = ab.never_optimal(rows, qs, psi1, op_key)
        bs = ab.keys(rows, psi1)
        sub = ab.restrict(rows, [k for k in range(len(rows)) if bs[k] not in pruned])
        log(f"  prune: never optimal {[dict(zip(psi1, b)) for b in pruned]}")
        phi2, psi2, steps2 = ab.refine(sub, cols, phi0, psi1, model=model, log=log, fixed=psi1)
        record("prune+refine", phi2, psi2, sub=sub, steps=steps2,
               extra={"pruned": [dict(zip(psi1, b)) | {"rows": n} for b, n in pruned.items()]})
        phi3, psi3, steps3 = ab.refine(sub, cols, phi0, psi1, model=model, log=log,
                                       by_instance=True, fixed=psi1)
        phi3, steps3b = ab.pi_refine(sub, qs, cols, phi3, psi3, op_key, log=log)
        record("prune+refine/instance", phi3, psi3, sub=sub, steps=steps3 + steps3b)
        report["operators"][spec.name] = {"rows": len(rows), "groundings": len(groundings),
                                          "stages": stages}
    (d / "stages.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default="train")
    ap.add_argument("--out", default=str(OUT / "models"))
    a = ap.parse_args(argv)
    run(a.set, Path(a.out))
    return 0


if __name__ == "__main__":
    from reprel.rddl import bw_stages as _module

    raise SystemExit(_module.main())
