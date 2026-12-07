"""The fitted final training for runs recorded with the domain's schedule only.

Runs written before the fitted schedule became the default (README 1.2) report the final
training with the domain's exploration schedule. This script trains each such run's final
abstraction again with the fitted schedule (``dynabs_exp1.fitted_training``: the same
seeds and steps; exploration falls to 0.01 by 80% of the episodes the stored final training
had) and writes the result next to the record, without changing it:

    <out>/fitted/<run>.json

Nothing existing is replaced. Usage (one folder of records):
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_fitted.py \
        --out results/dynabs/exp1/sweep/steps_2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dynabs_exp1 import EMPTY, fitted_training, problem_of

from reprel.abstraction.dbn import make_dbn
from reprel.dynabs.model import ModelSet, restrict
from reprel.logging.runlog import note, run_log


def model_of(problem: Any, record: dict[str, Any]) -> ModelSet:
    """The final DBNs of a run (the abstraction its final training used).

    The LLM conditions use the node set the LLM sees (``restrict``); the empty start (1g)
    uses the full node set, as ``dynabs_exp1.starting`` does.
    """
    nodes = problem.node_sets()

    def scope(op: str) -> Any:
        return nodes[op] if record["condition"] == EMPTY else restrict(nodes[op])

    return ModelSet({op: make_dbn(scope(op), record["final"][op]["dbn"]["parents"])
                     for op in problem.operators})  # fmt: skip


def one(record: dict[str, Any]) -> dict[str, Any]:
    """The fitted final training of one recorded run."""
    stored = record["final_training"]
    if stored.get("schedule", "domain") != "domain":
        raise ValueError(f"{record['run']}: its final training is already {stored['schedule']}")
    problem = problem_of(record["domain"], record["passengers"] or 1, record["condition"])
    steps = stored.get("steps") or record["settings"]["steps_per_round"]
    episodes = stored["evaluations"][-1]["episodes"]
    found = fitted_training(problem, model_of(problem, record), steps, record["seed"], episodes)
    return {"run": record["run"], "domain_schedule_success": stored["final_success"], **found}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="folder holding runs/")
    parser.add_argument("--runs", nargs="*", default=None, help="default: every record")
    args = parser.parse_args(argv)
    out = Path(args.out)
    names = args.runs or sorted(p.stem for p in (out / "runs").glob("*.json"))
    with run_log("dynabs_exp1_fitted", out, sys.argv[1:] if argv is None else argv):
        (out / "fitted").mkdir(exist_ok=True)
        for name in names:
            path = out / "fitted" / f"{name}.json"
            if path.exists():
                raise FileExistsError(f"{path} exists; nothing is replaced")
            record = json.loads((out / "runs" / f"{name}.json").read_text())
            path.write_text(json.dumps(one(record), indent=1))
            note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
