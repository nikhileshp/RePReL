"""Verify the abstraction of a config against the simulator.

    python -m reprel.scripts.verify --config CFG [--out DIR] [--set key=value ...]

Writes ``<out>/report.json`` with one report per operator, and the same again for a held-out
pass with seed + 10_007. Exit code 0 when every operator passes both, 1 otherwise, 2 when the
config or a DBN file is invalid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from reprel.config import RunConfig, load_config, parse_overrides
from reprel.logging.runlog import note, run_log, traced
from reprel.verification.report import OperatorReport

from .common import build_abstraction, build_domain, build_planner, build_verifier, results_folder

# Added to the verification seed for the second, held-out pass. A different seed gives
# different explored states and different pairs, so a pass cannot be an accident of one sample.
HELD_OUT_OFFSET = 10_007
# Description, in words, of how the verifier chooses the pairs of states it compares. It is
# stored in report.json so that a reader of the report knows what a "pass" was tested on.
SAMPLING = (
    "base states from the planner with a uniformly random low-level agent; second states by "
    "donor transplant from states of the same operator instance, single edits and collisions"
)


def verify_config(cfg: RunConfig, seed: int) -> dict[str, OperatorReport]:
    """One report per operator of the config's planner."""
    # The domain is the simulator; the planner supplies the operators (the subtasks).
    domain = build_domain(cfg)
    planner = build_planner(cfg)
    # The abstraction under test: the function that turns a full state into a state key.
    abstraction = build_abstraction(cfg, domain, planner)
    # The verifier explores with ``seed`` and looks for two states with the same key that
    # behave differently (reward, ending or next key) for some action.
    verifier = build_verifier(cfg, domain, planner, seed=seed)
    # Test every operator separately, because each operator has its own key.
    return {spec.name: verifier.verify(spec, abstraction) for spec in planner.operator_specs}


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, open the run log and call :func:`run`. Returns the exit code."""
    # The module docstring doubles as the help text printed by ``--help``.
    parser = argparse.ArgumentParser(description=__doc__)
    # The experiment config naming the domain, the condition and the abstraction to verify.
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=None, help="output folder (default: <output_dir>/verify)")
    # Config values changed from the command line, e.g. ``verification.pairs=500``.
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    # Fix the output folder now, so that the log is written beside the results.
    args.out = args.out or str(results_folder(args.config, args.set, "verify"))
    with run_log("verify", args.out, argv):
        code = run(args)
        # Record the outcome in the log, so the log alone tells whether the check passed.
        note(f"exit code {code}")
        return code


# ``@traced`` writes one log line when ``run`` starts and one when it returns or raises.
@traced
def run(args: argparse.Namespace) -> int:
    """The script's work, given parsed arguments. Returns the process exit code."""
    try:
        # Read the YAML config and apply the ``--set`` overrides on top of it.
        cfg = load_config(args.config, parse_overrides(args.set))
        seed = cfg.verification.seed
        # First pass with the configured seed, second pass with the held-out seed. The two
        # passes are independent: each builds its own domain, abstraction and verifier.
        first = verify_config(cfg, seed)
        held_out = verify_config(cfg, seed + HELD_OUT_OFFSET)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        # A bad config or DBN file is the user's input error: say so and exit with code 2
        # instead of showing a traceback.
        print(f"invalid config or DBN: {exc}", file=sys.stderr)
        return 2
    # Output folder: ``--out`` if given, otherwise ``<output_dir>/verify/<config name>``.
    out = Path(args.out or Path(cfg.output_dir) / "verify" / cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    # Everything needed to interpret or repeat the check: the resolved config, both seeds,
    # the sampling description, and the reports of both passes keyed by operator name.
    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "seed": seed,
        "held_out_seed": seed + HELD_OUT_OFFSET,
        "sampling": SAMPLING,
        "reports": {name: r.to_dict() for name, r in first.items()},
        "held_out": {name: r.to_dict() for name, r in held_out.items()},
    }
    (out / "report.json").write_text(json.dumps(payload, indent=2))
    # Print one summary line per operator; the details are in report.json.
    for name, report in first.items():
        # The held-out report of the same operator.
        other = held_out[name]
        # An operator passes only if both passes pass. "exceptions" are the violations caused
        # by an action taking effect on an object the operator is not about.
        print(
            f"{name}: {'pass' if report.passed and other.passed else 'FAIL'} "
            f"violations {report.violations} (exceptions {report.exception_violations}), "
            f"pairs {report.pairs_tested}, held-out violations {other.violations}"
        )
    # Exit code 0 only when every operator passed in both passes.
    passed = all(r.passed for r in first.values()) and all(r.passed for r in held_out.values())
    return 0 if passed else 1


# Run the command when the file is executed as ``python -m reprel.scripts.verify``.
if __name__ == "__main__":
    raise SystemExit(main())
