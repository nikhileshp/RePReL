"""Collect exploration-only transition data inside planned subtasks (input for M7).

python -m reprel.scripts.explore --config reprel/configs/taxi_explore.yaml [--out outputs]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from reprel.config import load_config, parse_overrides
from reprel.execution import ExplorationCollector
from reprel.logging import write_run_metadata
from reprel.logging.runlog import note, run_log, traced
from reprel.seeding import seed_everything

from .common import build_domain, build_planner, results_folder


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, open the run log and call :func:`run`. Returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    # The log file is created under ``<out>/logs/``.
    # Fix the output folder now, so that the log is written beside the results.
    args.out = args.out or str(results_folder(args.config, args.set, None))
    with run_log("explore", args.out, argv):
        # ``run`` does the work; main only parses arguments and owns the log.
        code = run(args)
        # Record the outcome in the log, so the log alone tells how the run ended.
        note(f"exit code {code}")
        return code


# ``@traced`` writes one log line when ``run`` starts and one when it returns or raises.
@traced
def run(args: argparse.Namespace) -> int:
    """The script's work, given parsed arguments. Returns the process exit code."""
    cfg = load_config(args.config, parse_overrides(args.set))
    out = Path(args.out or cfg.output_dir)
    for seed in cfg.seeds:
        run_dir = out / cfg.name / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        write_run_metadata(run_dir, cfg.to_dict(), seed)
        rng = seed_everything(seed)
        domain = build_domain(cfg)
        collector = ExplorationCollector(
            domain, build_planner(cfg), max_operator_steps=cfg.explore.max_operator_steps
        )
        stats = collector.collect(
            rng,
            cfg.explore.episodes,
            run_dir / "transitions.parquet",
            run_id=f"{cfg.name}/{seed}",
            seed=seed,
        )
        (run_dir / "stats.json").write_text(json.dumps(stats, indent=2))
        print(f"[{cfg.name}/seed_{seed}] {stats}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
