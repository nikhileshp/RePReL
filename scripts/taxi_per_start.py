"""Per-start-state comparison on Taxi: the loop's final policy vs D-FOCI, same seed.

For each (passengers, seed): the loop's final abstraction (a stored Llama 3.3 70B run,
``results/dynabs/exp1/llm/llama3.3-70b/runs/<condition>_taxi_p<p>_<seed>.json``) and the
hand-written D-FOCI abstraction are each trained as the reported final training: 100,000
steps, fitted schedule (exploration to 0.01 by 80% of the episodes of the same training
with the domain's schedule), seeds ``[seed, FINAL_RUN]``, evaluations every 5,000 steps.
Each trained policy is then run once from every start state of ``reset``'s support (taxi on
a free non-depot cell, each passenger at a depot of its own, destination another depot),
no learning, at the evaluation exploration rate (0.01). Episode ``i`` uses the random
generator ``[EVAL_SEED, i]`` for both policies, so they face the same exploration draws.

Optimal length per start state (environment steps, pickup and dropoff count as one step
each): capacity is one and pickups are distinct depots, so an optimal episode serves the
passengers one at a time; its length is the minimum over passenger orders of
sum(d(taxi, pickup) + 1 + d(pickup, dest) + 1), with d the BFS distance on the grid
(walls included). Reported for any order and for the planner's order (p1, p2, ...). The
formula is checked against a brute-force BFS over ``TaxiDomain.step`` on ``--check``
sampled start states before any training.

The trained D-FOCI history is compared with ``results/dynabs/dfoci_budget/fitted`` (same
run); the loop's with the D-FOCI one (same seed): both comparisons are recorded.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/taxi_per_start.py --passengers 2 3 \
        --seeds 3000-3009 [--condition 1b] [--limit N] [--out results/dynabs/per_start]

Writes ``<out>/starts_p<p>_<seed>.csv`` (one row per start state) and
``<out>/runs.json`` (history checks). ``--limit`` evaluates only the first N start states
(smoke test; write elsewhere). The run log goes to ``<out>/logs``.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from collections import deque
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import FINAL_RUN, history_of, problem_of
from dynabs_exp1_eval_missing import model_of, start_states
from dynabs_problems import STEPS, make_problem

from reprel.abstraction.abstraction import make_abstraction
from reprel.dynabs.actions import learner
from reprel.dynabs.fitted import fitted_schedule
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.dynabs.unroll import abstraction
from reprel.execution.evaluation import train
from reprel.logging.runlog import note, run_log

LOOP_DIR = Path("results/dynabs/exp1/llm/llama3.3-70b/runs")
BUDGET_DIR = Path("results/dynabs/dfoci_budget/fitted")
EVAL_SEED = 11


# ------------------------------------------------------------------ optimal lengths
def all_distances(domain: Any) -> dict[tuple, dict[tuple, int]]:
    """BFS from every free cell, with the domain's own wall atoms."""
    from reprel.domains.taxi import loc_name
    from reprel.domains.taxi_layouts import DIRECTIONS

    walls = {(a.args[0], a.args[1]) for a in domain._static_atoms if a.pred == "wall"}
    grid = domain.grid
    dist: dict[tuple, dict[tuple, int]] = {}
    for src in grid.free_cells:
        seen = {src: 0}
        queue = deque([src])
        while queue:
            cell = queue.popleft()
            for d in DIRECTIONS:
                if (loc_name(cell), d) in walls:
                    continue
                nxt = grid.neighbour(cell, d)
                if nxt not in grid.free_cells or nxt in seen:
                    continue
                seen[nxt] = seen[cell] + 1
                queue.append(nxt)
        dist[src] = seen
    return dist


def optimal(dist: Any, taxi: tuple, picks: list[tuple], dests: list[tuple]) -> tuple[int, int]:
    """(optimal length over any order, optimal length in the order p1, p2, ...)."""
    def cost(order: tuple[int, ...]) -> int:
        here, total = taxi, 0
        for i in order:
            total += dist[here][picks[i]] + 1 + dist[picks[i]][dests[i]] + 1
            here = dests[i]
        return total

    n = len(picks)
    return min(cost(o) for o in permutations(range(n))), cost(tuple(range(n)))


def brute_force(domain: Any, state: Any, limit: int = 200) -> int | None:
    """Shortest number of steps to success by BFS over ``domain.step`` (deterministic)."""
    rng = np.random.default_rng(0)
    seen = {state.atoms}
    frontier, depth = [state], 0
    while frontier and depth < limit:
        depth += 1
        nxt = []
        for s in frontier:
            for a in domain.actions:
                t = domain.step(s, a, rng)
                if t.done:
                    return depth
                if t.next_state.atoms not in seen:
                    seen.add(t.next_state.atoms)
                    nxt.append(t.next_state)
        frontier = nxt
    return None


# ------------------------------------------------------------------ training
def fitted_train(problem: Any, made: Any, seed: int, steps: int) -> tuple[Any, list, int]:
    """Domain-schedule run (episode count), then the fitted run; executor of the latter."""
    run_seed = [seed, FINAL_RUN]
    executor, _, _ = learner(problem, made)
    hist = train(executor, np.random.default_rng(run_seed), total_steps=steps,
                 eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
                 eval_epsilon=problem.eval_epsilon, schedule=problem.schedule,
                 eval_rng=np.random.default_rng([*run_seed, EVAL_OFFSET]))  # fmt: skip
    episodes = history_of(hist)[-1]["episodes"]
    fitted = dataclasses.replace(problem, schedule=fitted_schedule(problem.schedule, episodes))
    executor, _, _ = learner(fitted, made)
    hist = train(executor, np.random.default_rng(run_seed), total_steps=steps,
                 eval_every=fitted.eval_every, eval_episodes=fitted.eval_episodes,
                 eval_epsilon=fitted.eval_epsilon, schedule=fitted.schedule,
                 eval_rng=np.random.default_rng([*run_seed, EVAL_OFFSET]))  # fmt: skip
    return executor, history_of(hist), episodes


def policies(p: int, seed: int, condition: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trained executors (loop, dfoci) and their history checks."""
    problem = problem_of("taxi", p, condition)  # evaluations every 5,000 steps
    record = json.loads((LOOP_DIR / f"{condition}_taxi_p{p}_{seed}.json").read_text())
    loop_made = abstraction(model_of(record, problem))
    dfoci_made = make_abstraction("dfoci", signature=problem.domain.predicates, spec="taxi")
    steps = record["final_training"]["steps"]
    assert steps == STEPS["taxi"]
    ex_l, h_l, ep_l = fitted_train(problem, loop_made, seed, steps)
    ex_d, h_d, ep_d = fitted_train(problem, dfoci_made, seed, steps)
    stored = BUDGET_DIR / f"dfoci_taxi_p{p}_b{steps}_{seed}.json"
    stored_h = json.loads(stored.read_text())["evaluations"] if stored.exists() else None
    checks = {"passengers": p, "seed": seed, "condition": condition,
              "loop_domain_episodes": ep_l, "dfoci_domain_episodes": ep_d,
              "loop_history_equals_dfoci": h_l == h_d,
              "dfoci_history_equals_stored": (h_d == stored_h) if stored_h else "no stored run",
              "loop_final_success": h_l[-1]["success"], "dfoci_final_success": h_d[-1]["success"]}
    return {"loop": ex_l, "dfoci": ex_d}, checks


# ------------------------------------------------------------------ main
def one(p: int, seed: int, condition: str, out: Path, limit: int | None) -> dict[str, Any]:
    execs, checks = policies(p, seed, condition)
    problem = make_problem("taxi", p)
    domain = problem.domain
    combos, build = start_states(domain)
    combos = combos[:limit] if limit else combos
    grid = domain.grid
    depots = [grid.depots[k] for k in sorted(grid.depots)]
    cells = sorted(grid.free_cells - set(depots))
    dist = all_distances(domain)
    rows = []
    for i, combo in enumerate(combos):
        taxi = cells[combo[0]]
        picks = [depots[combo[1 + k]] for k in range(p)]
        dests = [depots[combo[1 + p + k]] for k in range(p)]
        best, plan = optimal(dist, taxi, picks, dests)
        row = {"start": i, "taxi": taxi, "pickups": picks, "dests": dests,
               "optimal_any_order": best, "optimal_plan_order": plan}
        for name, ex in execs.items():
            ex.domain, ex.planner = domain, problem.planner
            r = ex.run_episode(np.random.default_rng([EVAL_SEED, i]), problem.eval_epsilon,
                               learn=False, initial_state=build(combo))  # fmt: skip
            row[f"{name}_success"] = int(r.success)
            row[f"{name}_length"] = r.env_steps
            row[f"{name}_return"] = round(r.env_return, 4)
        rows.append(row)
    path = out / f"starts_p{p}_{seed}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    note(f"wrote {path} ({len(rows)} start states)")
    return {**checks, "start_states": len(rows), "file": str(path)}


def check_optimal(p: int, n: int) -> list[str]:
    """Formula vs brute-force BFS over the simulator on ``n`` sampled start states."""
    domain = make_problem("taxi", p).domain
    combos, build = start_states(domain)
    dist = all_distances(domain)
    grid = domain.grid
    depots = [grid.depots[k] for k in sorted(grid.depots)]
    cells = sorted(grid.free_cells - set(depots))
    bad = []
    for j in np.random.default_rng(0).choice(len(combos), n, replace=False):
        combo = combos[int(j)]
        picks = [depots[combo[1 + k]] for k in range(p)]
        dests = [depots[combo[1 + p + k]] for k in range(p)]
        best, _ = optimal(dist, cells[combo[0]], picks, dests)
        truth = brute_force(domain, build(combo))
        if truth != best:
            bad.append(f"p{p} start {int(j)}: formula {best}, BFS {truth}")
    return bad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--passengers", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--seeds", default="3000-3009")
    parser.add_argument("--condition", default="1b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--check", type=int, default=30, help="start states checked by BFS")
    parser.add_argument("--out", type=Path, default=Path("results/dynabs/per_start"))
    args = parser.parse_args(argv)
    lo, _, hi = args.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    with run_log("taxi_per_start", args.out, sys.argv[1:] if argv is None else argv):
        for p in args.passengers:
            bad = check_optimal(p, args.check)
            note(f"optimal-length check p{p}: {args.check} states, {len(bad)} mismatches {bad}")
            if bad:
                raise SystemExit(f"optimal-length formula disagrees with BFS: {bad}")
        runs = [one(p, s, args.condition, args.out, args.limit)
                for p in args.passengers for s in seeds]  # fmt: skip
        (args.out / "runs.json").write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
