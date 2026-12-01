"""Summarise the learning runs of scripts/run_taxi_semantics.sh (plan step C3).

For each experiment and for the baselines in results/taxi/metrics it prints, over 5 seeds:
steps to 90% success (median), final success and return (mean and standard deviation), and
the number of dips after convergence (an evaluation with success below 0.9 after the first
one at or above 0.9). With --failures it also loads the saved agents and counts subtask
failures and wrong pickups per evaluation episode.

    uv run python scripts/summarise_taxi_semantics.py [--failures]
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Experiment name -> (folder with the per-seed CSVs, file prefix).
RUNS = {
    "baseline p2 (env, no failure, tR 10)": (ROOT / "results/taxi/metrics", "taxi_p2"),
    "taxi_p2_fail": (ROOT / "results/taxi_semantics/metrics", "taxi_p2_fail"),
    "taxi_p2_intrinsic": (ROOT / "results/taxi_semantics/metrics", "taxi_p2_intrinsic"),
    "taxi_p2_both": (ROOT / "results/taxi_semantics/metrics", "taxi_p2_both"),
    "baseline p3 (env, no failure, tR 10)": (ROOT / "results/taxi/metrics", "taxi_p3"),
    # The baseline subtask (env reward, no failure) rerun with terminal reward 11, so that
    # the comparison with taxi_p3_fail differs in failure termination only.
    "taxi_p3_env_tr11": (ROOT / "results/taxi_semantics/metrics", "taxi_p3_env_tr11"),
    "taxi_p3_fail": (ROOT / "results/taxi_semantics/metrics", "taxi_p3_fail"),
    "taxi_p3_both": (ROOT / "results/taxi_semantics/metrics", "taxi_p3_both"),
}


def read(folder: Path, prefix: str, seed: int) -> list[dict[str, str]]:
    """Rows of one seed's metrics file."""
    with open(folder / f"{prefix}__reprel_dfoci__seed_{seed}.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def summarise(folder: Path, prefix: str) -> dict[str, object]:
    """The numbers of one experiment over its five seeds."""
    first_ok: list[float] = []  # steps at the first evaluation with success >= 0.9
    dips: list[int] = []  # later evaluations below 0.9, per seed
    final_success: list[float] = []
    final_return: list[float] = []
    for seed in range(5):
        rows = read(folder, prefix, seed)
        success = [float(r["success_rate"]) for r in rows]
        steps = [int(r["env_steps"]) for r in rows]
        reached = next((i for i, s in enumerate(success) if s >= 0.9), None)
        first_ok.append(steps[reached] if reached is not None else float("inf"))
        dips.append(sum(s < 0.9 for s in success[reached + 1 :]) if reached is not None else 0)
        final_success.append(success[-1])
        final_return.append(float(rows[-1]["eval_return_mean"]))
    return {
        "steps_to_90": statistics.median(first_ok),
        "final_success": (statistics.mean(final_success), statistics.pstdev(final_success)),
        "final_return": (statistics.mean(final_return), statistics.pstdev(final_return)),
        "dips": dips,
    }


def failures(name: str, episodes: int = 50) -> tuple[float, float]:
    """(subtask failures, wrong pickups) per greedy evaluation episode, over the 5 seeds."""
    import numpy as np

    from reprel.config import load_config
    from reprel.scripts.common import build_domain, build_runner

    failed = wrong = 0
    for seed in range(5):
        run_dir = ROOT / "outputs" / name / "reprel_dfoci" / f"seed_{seed}"
        cfg = load_config(run_dir / "config.yaml")
        domain = build_domain(cfg)
        runner, pool = build_runner(cfg, domain)
        pool.load(run_dir / "agents.pkl")
        rng = np.random.default_rng(seed + 10_007)
        for _ in range(episodes):
            result = runner.run_episode(rng, epsilon=0.01, learn=False)
            failed += result.subtask_failures
            # A wrong pickup shows as the planner being asked to drop a passenger it had
            # not planned to carry yet: more operators run than two per passenger.
            wrong += max(0, len(result.operators_run) - 2 * cfg.domain.params["num_passengers"])
    return failed / (5 * episodes), wrong / (5 * episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failures", action="store_true")
    args = parser.parse_args()
    for label, (folder, prefix) in RUNS.items():
        s = summarise(folder, prefix)
        line = (
            f"{label:<38} steps to 90%: {s['steps_to_90']:>8} | final success "
            f"{s['final_success'][0]:.2f} +/- {s['final_success'][1]:.2f} | final return "  # type: ignore[index]
            f"{s['final_return'][0]:.1f} +/- {s['final_return'][1]:.1f} | dips per seed {s['dips']}"  # type: ignore[index]
        )
        if args.failures and not label.startswith("baseline"):
            per_episode, extra_ops = failures(prefix)
            line += f" | failures/episode {per_episode:.3f}"
            line += f" | extra operators/episode {extra_ops:.3f}"
        print(line)


if __name__ == "__main__":
    main()
