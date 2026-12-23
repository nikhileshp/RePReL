"""Train RePReL's Q-learners on LARGO's final vectors and compare with D-FOCI and no abstraction.

The abstraction of condition ``largo`` keeps, per operator, the final vector of
``largo_run`` (read from its ``kept.json``; one seed/start chosen with ``--pick``), with
other objects' names erased. Learning curves go to ``curves.json`` and ``summary.md``.
Optionally the trained agents are evaluated on Taxi with more passengers (``--eval-passengers``)
without further training: the generalization check of a fixed-size vector.

Usage:
    uv run python -m reprel.scripts.largo_learn --domain taxi --passengers 3 \
        --kept results/archive/largo/taxi/kept.json --steps 300000 --seeds 0,1,2,3,4 \
        --eval-passengers 4,5 --out results/archive/largo/taxi/learn
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from reprel.abstraction import NodeAbstraction, make_abstraction
from reprel.abstraction.abstraction import Abstraction
from reprel.abstraction.nodes import build_node_sets
from reprel.agents.agent_pool import AgentPool
from reprel.agents.q_learning import QLearningAgent
from reprel.execution.evaluation import evaluate, train
from reprel.execution.executor import RePReLExecutor
from reprel.problems import Problem, make_problem

CONDITIONS = ("largo", "reprel_dfoci", "reprel_none")
# What the instance size counts in the summary table, per domain (passengers otherwise).
UNITS = {"boxworld": "boxes", "blocksworld": "blocks"}
# With --features: condition "largo_fixed", the fixed-size state of largo_substitute.


def pick_kept(path: str | Path, pick: str, use: str = "kept") -> dict[str, frozenset[str]]:
    """Operator -> final vector. ``pick``: ``majority`` (most common over seeds and starts)
    or ``<start>`` (the most common final vector of that start)."""
    records = json.loads(Path(path).read_text())
    out: dict[str, frozenset[str]] = {}
    for op in sorted({r["operator"] for r in records}):
        rows = [r for r in records if r["operator"] == op and pick in ("majority", r["start"])]
        # Join nodes are functions of their kept bases, so the key needs only the bases.
        sets = (frozenset(x for x in r[use] if not x.startswith("exists ")) for r in rows)
        out[op] = Counter(sets).most_common(1)[0][0]
    return out


def _located_types(problem: Problem) -> list[str]:
    """Types of objects that sit on a cell (``at`` atoms) in a fresh state, the agent's
    own type excluded."""
    state = problem.domain.reset(np.random.default_rng(0))
    count = Counter(state.type_of(a.args[0]) for a in state.atoms_with("at"))
    return sorted(t for t in count if t != "agent")


def feature_abstraction(problem: Problem, features: dict[str, list[str]]) -> Abstraction:
    """Key = values of the named columns (scope, join and ``any`` columns) per operator."""
    from reprel.largo.scope import conditioned_join_columns, join_columns
    from reprel.largo.substitute import (
        FeatureAbstraction,
        any_columns,
        nearest_columns,
        object_types,
        offset_column,
    )
    from reprel.largo.table import scope_columns

    nodes = build_node_sets(problem.domain, problem.planner.operator_specs)
    objects = object_types(nodes)
    cols = {}
    sig = problem.domain.predicates
    for op, names in features.items():
        size = {"dir": 4, "sensed": 8}
        extra = []
        if any(n.startswith(("nearest(", "offset(")) for n in names):
            types = _located_types(problem)
            extra = nearest_columns(sig, types) + [
                offset_column(r) for r, _ in {s.name: s for s in
                                              problem.planner.operator_specs}[op].params]
        avail = {
            c.name: c
            for c in scope_columns(nodes[op]) + join_columns(nodes[op])
            + any_columns(nodes[op], objects, size) + conditioned_join_columns(nodes[op])
            + extra
        }
        cols[op] = [avail[n] for n in names]
    return FeatureAbstraction(cols)


def make_instance(
    domain: str, n: int, variant: str = "", floors: int = 4, max_steps: int = 0
) -> Problem:
    """Taxi with n passengers, Miconic with n passengers on ``floors`` floors, Blocksworld
    with n blocks or Box World with n boxes (layouts that do not fit the grid are redrawn);
    other domains ignore n. ``variant``: see
    ``make_problem``."""
    if domain == "blocksworld":
        return make_problem(domain, blocks=n, variant=variant)
    if domain == "miconic":
        return make_problem(domain, passengers=n, floors=floors, max_steps=max_steps)
    if domain != "boxworld":
        return make_problem(domain, passengers=n, variant=variant)
    from reprel.problems import GridSetup, boxworld_problem

    problem = boxworld_problem(
        GridSetup(box_goal_length=n, box_random_side=variant == "random_side")
    )
    base_reset = problem.domain.reset

    def reset(rng):  # noqa: ANN001, ANN202
        for _ in range(100):
            try:
                return base_reset(rng)
            except RuntimeError:
                continue
        raise RuntimeError("no layout fits")

    problem.domain.reset = reset  # type: ignore[method-assign]
    return problem


def size_arg(args: argparse.Namespace) -> int:
    """The instance size flag of the domain: boxes, blocks or (all others) passengers."""
    return {"boxworld": args.boxes, "blocksworld": args.blocks}.get(args.domain, args.passengers)


def abstraction_for(
    condition: str,
    problem: Problem,
    kept: dict[str, frozenset[str]] | None,
    features: dict[str, list[str]] | None = None,
    dfoci_spec: str = "",
) -> Abstraction:
    if condition == "grounded":
        from reprel.scripts.largo_ground import GroundedAbstraction

        assert features is not None
        return GroundedAbstraction(features, problem)
    if condition == "largo_fixed":
        assert features is not None
        return feature_abstraction(problem, features)
    if condition == "largo":
        assert kept is not None
        nodes = build_node_sets(problem.domain, problem.planner.operator_specs)
        return NodeAbstraction(kept, nodes, other_names="erased")
    if condition == "reprel_dfoci":
        return make_abstraction(
            "dfoci", signature=problem.domain.predicates, spec=dfoci_spec or problem.name
        )
    return make_abstraction("none")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", default="taxi")
    parser.add_argument("--passengers", type=int, default=3)
    parser.add_argument("--kept", required=True, help="kept.json written by largo_run")
    parser.add_argument("--features", default="", help="JSON operator -> column names")
    parser.add_argument("--pick", default="majority")
    parser.add_argument(
        "--use", default="kept", choices=("kept", "final"),
        help="kept: model-irrelevant set (main result); final: after the a*-drop",
    )
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--eval-passengers", default="")
    parser.add_argument("--boxes", type=int, default=2, help="Box World boxes to train on")
    parser.add_argument("--blocks", type=int, default=4, help="Blocksworld blocks to train on")
    parser.add_argument("--floors", type=int, default=4, help="Miconic floors")
    parser.add_argument(
        "--dfoci-spec", default="", help="D-FOCI YAML for reprel_dfoci (default: the domain's)"
    )
    parser.add_argument(
        "--max-steps", type=int, default=0, help="Miconic episode limit (0: the default)"
    )
    parser.add_argument("--target", type=int, default=0,
                        help="after training, keep training on this many passengers/boxes")
    parser.add_argument("--target-steps", type=int, default=0)
    parser.add_argument("--variant", default="", help="train in this variant (make_problem)")
    parser.add_argument("--learner", default="tabular", choices=("tabular", "dqn"))
    parser.add_argument("--dqn-hidden", type=int, default=64)
    parser.add_argument("--dqn-lr", type=float, default=5e-4)
    parser.add_argument("--dqn-dim", type=int, default=512, help="hashed input width")
    parser.add_argument("--dqn-coords", action="store_true",
                        help="also feed each location as continuous row/column values")
    parser.add_argument("--dqn-vocab", action="store_true",
                        help="one input per token (no hash collisions until --dqn-dim tokens)")
    parser.add_argument("--dqn-relative", action="store_true",
                        help="agent cell absolute; other located atoms as fixed dictionary "
                        "slots with continuous offsets from the agent")
    parser.add_argument("--dqn-columns", action="store_true",
                        help="with --dqn-relative and --conditions largo_fixed: tuple keys "
                        "use their column names, so located columns are encoded relative "
                        "to at(agent,Location) (dqn.encode_columns)")
    parser.add_argument("--dqn-drop-static", action="store_true",
                        help="drop atoms of static predicates (walls) from the input")
    parser.add_argument("--out", default="results/archive/largo/learn")
    args = parser.parse_args(argv)
    kept = pick_kept(args.kept, args.pick, args.use)
    features = json.loads(Path(args.features).read_text()) if args.features else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    curves: list[dict] = []
    evals = [n for n in args.eval_passengers.split(",") if n]
    lines = [
        f"# Learning on {args.domain}"
        + (f", {args.passengers} passengers" if args.domain == "taxi" else "")
        + (
            f", {args.floors} floors, {args.passengers} passengers"
            if args.domain == "miconic"
            else ""
        )
        + (f", variant {args.variant}" if args.variant else "")
        + f", {args.steps} steps\n",
        "LARGO final vectors: "
        + "; ".join(f"{op}: {', '.join(sorted(v))}" for op, v in kept.items())
        + "\n",
        "| condition | seed | final success | final return | steps to 0.9 success |"
        + "".join(
            f" success, {n} {UNITS.get(args.domain, 'passengers')} |"
            for n in evals
        ),
        "|---|---|---|---|---|" + "---|" * len(evals),
    ]
    for condition in args.conditions.split(","):
        for seed in map(int, args.seeds.split(",")):
            problem = make_instance(
                args.domain, size_arg(args), args.variant, args.floors, args.max_steps
            )
            abstraction = abstraction_for(
                condition, problem, kept, features, args.dfoci_spec
            )
            if args.learner == "dqn":
                from reprel.agents.dqn import AGENT_COLUMN, DQNAgent

                columns = None
                if args.dqn_columns:
                    assert args.dqn_relative, "--dqn-columns needs --dqn-relative"
                    columns = {op: [c.name for c in cols]
                               for op, cols in getattr(abstraction, "columns", {}).items()}
                    for op, names in columns.items():
                        if AGENT_COLUMN not in names:
                            print(f"[dqn-columns] {condition}/{op}: no {AGENT_COLUMN} "
                                  "column; its locations stay absolute", flush=True)
                pool = AgentPool(
                    lambda p=problem, s=seed, cols=columns: DQNAgent(
                        p.domain.n_actions, p.gamma, dim=args.dqn_dim,
                        hidden=args.dqn_hidden, lr=args.dqn_lr, seed=s, coords=args.dqn_coords,
                        vocab=args.dqn_vocab, relative=args.dqn_relative,
                        drop_predicates=(
                            p.domain.static_predicates if args.dqn_drop_static else frozenset()
                        ),
                        columns=cols,
                    )
                )
            else:
                pool = AgentPool(
                    lambda p=problem: QLearningAgent(p.domain.n_actions, p.alpha, p.gamma)
                )
            runner = RePReLExecutor(
                problem.domain,
                problem.planner,
                abstraction,
                pool,
                problem.executor,
            )
            rng = np.random.default_rng(seed)
            history = train(
                runner,
                rng,
                total_steps=args.steps,
                eval_every=problem.eval_every,
                eval_episodes=problem.eval_episodes,
                eval_epsilon=problem.eval_epsilon,
                schedule=problem.schedule,
                initial_eval=True,
            )
            points = [
                {"step": p.env_steps, "success": p.eval.success_rate, "return": p.eval.return_mean}
                for p in history
            ]
            reach = next((p["step"] for p in points if p["success"] >= 0.9), None)
            target_points = []
            if args.target and args.target_steps:
                # Transfer with training: the same learners continue on the bigger instance.
                tp = make_instance(
                    args.domain, args.target, args.variant, args.floors, args.max_steps
                )
                trunner = RePReLExecutor(
                    tp.domain, tp.planner,
                    abstraction_for(condition, tp, kept, features, args.dfoci_spec), pool,
                    tp.executor,
                )
                th = train(
                    trunner, np.random.default_rng(10_000 + seed), total_steps=args.target_steps,
                    eval_every=tp.eval_every, eval_episodes=tp.eval_episodes,
                    eval_epsilon=tp.eval_epsilon, schedule=tp.schedule, initial_eval=True,
                )
                target_points = [
                    {"step": q.env_steps, "success": q.eval.success_rate,
                     "return": q.eval.return_mean}
                    for q in th
                ]
            extra = []
            unseen: list[float] = []
            for n in evals:
                if args.domain == "boxworld":
                    from reprel.problems import GridSetup, boxworld_problem

                    big = boxworld_problem(GridSetup(box_goal_length=int(n)))
                    base_reset = big.domain.reset

                    def reset(rng, base_reset=base_reset):  # noqa: ANN001, ANN202
                        # More boxes on the same grid: redraw a layout that does not fit.
                        for _ in range(100):
                            try:
                                return base_reset(rng)
                            except RuntimeError:
                                continue
                        raise RuntimeError("no layout fits")

                    big.domain.reset = reset  # type: ignore[method-assign]
                elif args.domain in ("blocksworld", "miconic"):
                    big = make_instance(
                        args.domain, int(n), args.variant, args.floors, args.max_steps
                    )
                else:
                    big = make_problem(args.domain, passengers=int(n))
                ev = RePReLExecutor(
                    big.domain, big.planner,
                    abstraction_for(condition, big, kept, features, args.dfoci_spec), pool,
                    big.executor,
                )
                counts = {"steps": 0, "unseen": 0}
                originals = {}
                for name in pool.names:
                    ag = pool.get(name)
                    originals[name] = ag.act

                    def act(key, rng, eps, ag=ag, orig=ag.act, counts=counts):  # noqa: ANN001, ANN202
                        counts["steps"] += 1
                        counts["unseen"] += key not in getattr(ag, "q", {key: None})
                        return orig(key, rng, eps)

                    ag.act = act  # type: ignore[method-assign]
                res = evaluate(ev, np.random.default_rng(1000 + seed), 50, big.eval_epsilon)
                for name, orig in originals.items():
                    pool.get(name).act = orig  # type: ignore[method-assign]
                extra.append(res.success_rate)
                unseen.append(counts["unseen"] / max(counts["steps"], 1))
            curves.append(
                {"condition": condition, "seed": seed, "points": points, "transfer": extra,
                 "unseen_keys": unseen, "target_points": target_points}
            )
            last = points[-1]
            lines.append(
                f"| {condition} | {seed} | {last['success']:.2f} | {last['return']:.1f} | "
                f"{reach if reach is not None else '-'} |"
                + "".join(f" {x:.2f} |" for x in extra)
                + (f" unseen keys {', '.join(f'{u:.1%}' for u in unseen)}" if unseen else "")
                + (f" | after {args.target_steps} steps on {args.target}: "
                   f"start {target_points[0]['success']:.2f}, "
                   f"end {target_points[-1]['success']:.2f}" if target_points else "")
            )
            print(lines[-1], flush=True)
            (out / "curves.json").write_text(json.dumps(curves))
            (out / "summary.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
