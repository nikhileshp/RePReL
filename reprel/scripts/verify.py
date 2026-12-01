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

from .common import build_abstraction, build_domain, build_planner, build_verifier

HELD_OUT_OFFSET = 10_007
SAMPLING = (
    "base states from the planner with a uniformly random low-level agent; second states by "
    "donor transplant from states of the same operator instance, single edits and collisions"
)


def verify_config(cfg: RunConfig, seed: int) -> dict[str, OperatorReport]:
    """One report per operator of the config's planner."""
    domain = build_domain(cfg)
    planner = build_planner(cfg)
    abstraction = build_abstraction(cfg, domain, planner)
    verifier = build_verifier(cfg, domain, planner, seed=seed)
    return {spec.name: verifier.verify(spec, abstraction) for spec in planner.operator_specs}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=None, help="output folder (default: <output_dir>/verify)")
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    with run_log("verify", args.out or "outputs/verify", argv):
        code = run(args)
        note(f"exit code {code}")
        return code


@traced
def run(args: argparse.Namespace) -> int:
    """The script's work, given parsed arguments. Returns the process exit code."""
    try:
        cfg = load_config(args.config, parse_overrides(args.set))
        seed = cfg.verification.seed
        first = verify_config(cfg, seed)
        held_out = verify_config(cfg, seed + HELD_OUT_OFFSET)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"invalid config or DBN: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out or Path(cfg.output_dir) / "verify" / cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "seed": seed,
        "held_out_seed": seed + HELD_OUT_OFFSET,
        "sampling": SAMPLING,
        "reports": {name: r.to_dict() for name, r in first.items()},
        "held_out": {name: r.to_dict() for name, r in held_out.items()},
    }
    (out / "report.json").write_text(json.dumps(payload, indent=2))
    for name, report in first.items():
        other = held_out[name]
        print(
            f"{name}: {'pass' if report.passed and other.passed else 'FAIL'} "
            f"violations {report.violations} (exceptions {report.exception_violations}), "
            f"pairs {report.pairs_tested}, held-out violations {other.violations}"
        )
    passed = all(r.passed for r in first.values()) and all(r.passed for r in held_out.values())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
