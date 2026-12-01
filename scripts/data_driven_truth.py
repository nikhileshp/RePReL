"""Print the true parents of every target on the synthetic domains (experiment E0, step 0).

THIS SCRIPT SETS STATE: it lists every state of each domain and steps the simulator from
it. It produces the ground truth the instrument is compared with, nothing else.

For each domain, operator and failure setting it prints two derivations: over the rows a log
can contain (instances whose precondition holds), and over every instance in every state.
The second shows parents that cannot vary in scope.

    uv run python scripts/data_driven_truth.py [--out results/data_driven/e0/truth] \
        [--on-cell any|required] [--only LABEL ...]

``--on-cell`` selects the definition of ``others:on_agent_cell`` (default: the E0 one).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.rows import DomainHints, Lifter
from reprel.data_driven.synthetic import SWITCHES_HINTS, grabber_hints
from reprel.data_driven.truth import Truth, derive_truth
from reprel.execution.subtask import SubtaskSemantics
from reprel.logging.runlog import note, run_log, traced
from reprel.verification.adapter import make_adapter
from tests.synthetic_domains import Grabber, GrabberPlanner, Noisy, Switches, SwitchesPlanner

# Draws per (state, action) for the stochastic domain; its outcome is the set of outcomes.
NOISY_DRAWS = 64
# Step cost of the intrinsic reward on the synthetic domains.
STEP_COST = -1.0


def settings() -> list[tuple[str, Any, Any, DomainHints, int]]:
    """(label, domain, planner, hints, draws) for every domain variant of E0."""
    grabber = GrabberPlanner()
    return [
        ("switches", Switches(n=3), SwitchesPlanner(), SWITCHES_HINTS, 1),
        ("noisy", Noisy(n=3), SwitchesPlanner(), SWITCHES_HINTS, NOISY_DRAWS),
        ("grabber_distinct", Grabber(n_items=3, distinct=True), grabber, grabber_hints(), 1),
        ("grabber_shared", Grabber(n_items=3, distinct=False), grabber, grabber_hints(), 1),
    ]


def as_data(truth: Truth) -> dict[str, Any]:
    """A truth record as JSON-ready data."""
    return {
        "columns": list(truth.columns),
        "parents": {t: sorted(p) for t, p in truth.parents.items()},
        "not_a_function": sorted(truth.not_a_function),
        "constant": sorted(truth.constant),
        "never_alone": sorted(truth.never_alone),
        # Added for E0b: parents that only change together, and the parents with them added.
        "group_parents": {t: [list(g) for g in gs] for t, gs in truth.group_parents.items()},
        "extended_parents": {t: sorted(p) for t, p in truth.extended().items()},
        "situations": truth.situations,
    }


@traced
def run(out: Path, on_cell: str = "any", only: tuple[str, ...] = ()) -> dict[str, Any]:
    """Derive and print every truth table; write them to ``out/truth.json``."""
    result: dict[str, Any] = {}
    for label, domain, planner, hints, draws in settings():
        if only and label not in only:
            continue
        states = list(make_adapter(domain).enumerate_states())  # type: ignore[attr-defined]
        node_sets = build_node_sets(domain, planner.operator_specs)
        for spec in planner.operator_specs:
            for failing in (False, True):
                semantics = SubtaskSemantics(
                    reward="intrinsic", step_cost=STEP_COST, fail_on_precondition_break=failing
                )
                nodes = node_sets[spec.name]
                lifter = Lifter(domain, spec, nodes, semantics, hints, on_cell=on_cell)
                for in_scope in (True, False):
                    truth = derive_truth(domain, lifter, states, in_scope=in_scope, draws=draws)
                    key = f"{label}/{spec.name}/fail={failing}/{'in_scope' if in_scope else 'all'}"
                    result[key] = as_data(truth)
                    note(f"derived {key}: {truth.situations} situations")
                    print(f"\n== {key}  ({len(states)} states, {truth.situations} situations)")
                    for target, parents in truth.parents.items():
                        flag = (
                            "  [NOT A FUNCTION OF THE COLUMNS]"
                            if target in truth.not_a_function
                            else ""
                        )
                        listed = ", ".join(sorted(parents)) or "(action only)"
                        print(f"   {target:<26} <- {listed}{flag}")
                    for target, groups in truth.group_parents.items():
                        for group in groups:
                            print(f"   group parent of {target}: {' & '.join(group)}")
                    print(f"   constant: {sorted(truth.constant)}")
                    print(f"   never differs alone: {sorted(truth.never_alone)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "truth.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e0/truth")
    parser.add_argument("--on-cell", default="any", choices=("any", "required"))
    parser.add_argument("--only", nargs="*", default=[], help="domain labels to derive")
    args = parser.parse_args(argv)
    with run_log("data_driven_truth", args.out, argv):
        run(Path(args.out), args.on_cell, tuple(args.only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
