"""Audit of the answer key (simulator check), with two optional restricted versions.

The answer key (``scripts/dynabs_exp1_key.py``, ``reprel.data_driven.truth.derive_truth``)
enumerates every legal state, takes every instance of the operator whose precondition
holds, steps every action and compares situations that differ in one predicate. This
script computes, per operator, the true parents under one variant:

- default (no flag): the check as it is (recomputed; it must equal the stored key);
- ``--region`` (option A): only instances whose termination does not hold yet, plus the
  extra literals of ``reprel.data_driven.restricted.REGION_EXTRA`` (Office: ``not
  delivered(X)`` in ``pickup`` and ``deliver``);
- ``--reachable`` (option B): only (ground state, instance) pairs among the in-scope rows
  of a run's trajectories (all rounds), one key per run;
- both flags: A and B together;
- ``--same-context`` (option B', with ``--reachable``): as B, but two situations are
  compared only when they also agree on the out-of-scope part of the state (the other
  objects), i.e. as two recorded ground states that differ in one predicate only.

Runs: Office ``1b`` and ``1d`` seed 3000 (``office``); Taxi 2 and 3 passengers at 10,000
steps per round (``followups/patience3/steps_10000``, 1b and 1g; ``followups/1c/
steps_10000``), every seed.

With ``--pairs`` (Office, default check only) it also writes, per operator and target
asked for, one pair of situations that makes the edge needed: both ground states, the
action and both outcomes.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_key_audit.py --setting office \
        [--region] [--reachable] [--pairs]

Writes ``results/dynabs/exp1/key_audit/<setting>/<variant>.json``. No training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1_key import all_states
from dynabs_problems import make_problem

from reprel.core.state import State
from reprel.data_driven.instrument import DONE, REWARD
from reprel.data_driven.restricted import (
    CONTEXT,
    ContextLifter,
    RestrictedLifter,
    both,
    extra_for,
    reachable,
    region,
    without_context,
)
from reprel.data_driven.rows import GroundStep
from reprel.data_driven.truth import derive_truth
from reprel.dynabs.rows import out_of_scope
from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/exp1")
RUNS = {
    "office": [OUT / "office" / "runs" / f"{c}_office_3000.json" for c in ("1b", "1d")],
    **{f"taxi_p{p}": sorted(
        [*(OUT / "followups/patience3/steps_10000/runs").glob(f"1[bg]_taxi_p{p}_*.json"),
         *(OUT / "followups/1c/steps_10000/runs").glob(f"1c_taxi_p{p}_*.json")])
       for p in (2, 3)},
}  # fmt: skip
# Office edges asked about in the audit: (operator, parent, target).
PAIRS = [("pickup", "delivered(X)", DONE), ("deliver", "at(X,Location)", REWARD),
         ("deliver", "delivered(X)", DONE)]  # fmt: skip


def problem_of(setting: str) -> Any:
    if setting == "office":
        return make_problem("office")
    return make_problem("taxi", int(setting.split("_p")[1]))


def run_digests(record_path: Path, operator: str) -> set[str]:
    """Digests of the in-scope rows of one operator, every round of the run."""
    raw = record_path.parent.parent / "raw" / record_path.stem
    found: set[str] = set()
    for path in sorted(raw.glob(f"round_*_{operator}.npz")):
        z = np.load(path)
        ids = pickle.load(path.with_suffix(".pkl").open("rb"))["ground_ids"]  # noqa: S301
        found |= {ids[g] for g in z["ground"][z["scope"].astype(bool)]}
    return found


def digest_parts(state: State) -> str:
    return "\n".join(sorted(str(atom) for atom in state.atoms)) + "|"


class Digests:
    """``ground_digest`` with the state's text computed once per state."""

    def __init__(self) -> None:
        self._state: State | None = None
        self._text = ""

    def __call__(self, state: State, args: Any) -> str:
        if state is not self._state:
            self._state, self._text = state, digest_parts(state)
        return hashlib.sha256((self._text + ",".join(args)).encode()).hexdigest()[:16]


def parents_of(truth: Any) -> dict[str, list[str]]:
    return without_context(truth.extended())


def reachable_states(problem: Any, wanted: dict[str, set[str]], operator: str,
                     lifter: Any) -> Iterator[tuple[str, State]]:  # fmt: skip
    """(run, state) for every enumerated state with an in-scope instance a run recorded."""
    digest = Digests()
    for state in all_states(problem):
        for op in lifter.instances(state, in_scope=True):
            d = digest(state, op.args)
            for run, digests in wanted.items():
                if d in digests:
                    yield run, state


def witness_pairs(problem: Any) -> list[dict[str, Any]]:
    """Office, default check: one pair of situations per edge of ``PAIRS``."""
    node_sets = problem.node_sets()
    out = []
    for operator, parent, target in PAIRS:
        lifter = problem.lifters(node_sets)[operator]
        k = list(lifter.columns).index(parent)
        seen: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        found = None
        for state in all_states(problem):
            for op in lifter.instances(state, in_scope=True):
                for action in problem.domain.actions:
                    tr = problem.domain.step(state, action, np.random.default_rng([0, 0]))
                    row = lifter.lift(GroundStep(0, 0, state, action, tr.next_state,
                                                 tr.reward, tr.done), op)  # fmt: skip
                    outcome = {REWARD: row.reward, DONE: row.done}[target]
                    rest = ((*row.now[:k], *row.now[k + 1:]), row.action)
                    for value, (other, out_o, s_o, op_o) in seen.get(rest, {}).items():
                        if value != row.now[k] and out_o != outcome:
                            found = (other, out_o, s_o, op_o, row, outcome, state, op)
                            break
                    if found:
                        break
                    seen.setdefault(rest, {}).setdefault(row.now[k], (row, outcome, state, op))
                if found:
                    break
            if found:
                break
        if found is None:
            out.append({"operator": operator, "parent": parent, "target": target,
                        "pair": None})  # fmt: skip
            continue
        a, out_a, s_a, op_a, b, out_b, s_b, op_b = found

        shown = ("agent", *op_a.args, *op_b.args)

        def text(state: State, shown: tuple[str, ...] = shown) -> list[str]:
            return sorted(str(x) for x in state.atoms
                          if x.pred not in ("wall", "plant", "office") and
                          not (x.pred == "at" and x.args[0] not in shown))  # fmt: skip

        out.append({
            "operator": operator, "parent": parent, "target": target,
            "columns": list(lifter.columns),
            "A": {"instance": f"{operator}({','.join(op_a.args)})", "state": text(s_a),
                  "values": [repr(v) for v in a.now], "action": a.action,
                  "outcome": repr(out_a)},
            "B": {"instance": f"{operator}({','.join(op_b.args)})", "state": text(s_b),
                  "values": [repr(v) for v in b.now], "action": b.action,
                  "outcome": repr(out_b)},
        })  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--setting", required=True, choices=sorted(RUNS))
    parser.add_argument("--region", action="store_true", help="option A")
    parser.add_argument("--reachable", action="store_true", help="option B (per run)")
    parser.add_argument("--same-context", action="store_true",
                        help="option B': with --reachable, compare within one context")
    parser.add_argument("--pairs", action="store_true", help="Office: example pairs")
    parser.add_argument("--out", type=Path, default=OUT / "key_audit")
    args = parser.parse_args(argv)
    variant = {(False, False): "current", (True, False): "A_region",
               (False, True): "B_reachable", (True, True): "AB"}[(args.region, args.reachable)]
    if args.same_context:
        if not args.reachable:
            parser.error("--same-context needs --reachable")
        variant = {"B_reachable": "B2_same_context", "AB": "AB2"}[variant]
    folder = args.out / args.setting
    folder.mkdir(parents=True, exist_ok=True)
    with run_log("dynabs_exp1_key_audit", folder, argv):
        problem = problem_of(args.setting)
        node_sets = problem.node_sets()
        domain_name = "office" if args.setting == "office" else "taxi"
        result: dict[str, Any] = {"setting": args.setting, "variant": variant,
                                  "operators": {}}  # fmt: skip
        for operator in problem.lifters(node_sets):
            began = time.monotonic()
            lifter = problem.lifters(node_sets)[operator]
            keep_a = region(problem.domain, extra_for(domain_name, operator))
            entry: dict[str, Any] = {"variables": list(lifter.columns),
                                     "region_extra": list(extra_for(domain_name, operator))}
            if not args.reachable:
                wrapped = RestrictedLifter(lifter, keep_a) if args.region else lifter
                truth = derive_truth(problem.domain, wrapped, all_states(problem),
                                     in_scope=True)  # fmt: skip
                entry.update({"true_parents": parents_of(truth),
                              "constant": sorted(truth.constant),
                              "situations": truth.situations})  # fmt: skip
                if isinstance(wrapped, RestrictedLifter):
                    entry.update({"instances_kept": wrapped.kept,
                                  "instances_dropped": wrapped.dropped})  # fmt: skip
            else:
                wanted = {str(p): run_digests(p, operator) for p in RUNS[args.setting]}
                states: dict[str, list[State]] = {run: [] for run in wanted}
                for run, state in reachable_states(problem, wanted, operator, lifter):
                    if not states[run] or states[run][-1] is not state:
                        states[run].append(state)
                entry["runs"] = {}
                for run, found in states.items():
                    keep = reachable(wanted[run], Digests())
                    if args.region:
                        keep = both(keep_a, keep)
                    inner = lifter
                    if args.same_context:
                        static = problem.domain.static_predicates
                        inner = ContextLifter(
                            lifter, lambda st, op, static=static: out_of_scope(st, op, static))
                    wrapped = RestrictedLifter(inner, keep)
                    truth = derive_truth(problem.domain, wrapped, found, in_scope=True)
                    entry["runs"][run] = {
                        "true_parents": parents_of(truth),
                        "constant": sorted(c for c in truth.constant if c != CONTEXT),
                        "situations": truth.situations, "recorded_pairs": len(wanted[run]),
                        "matched_states": len(found), "instances_kept": wrapped.kept,
                    }  # fmt: skip
            entry["seconds"] = round(time.monotonic() - began, 1)
            result["operators"][operator] = entry
            note(f"{args.setting} {variant} {operator}: {entry['seconds']} s")
        if args.pairs and args.setting == "office" and variant == "current":
            result["pairs"] = witness_pairs(problem)
        (folder / f"{variant}.json").write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
