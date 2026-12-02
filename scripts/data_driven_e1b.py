"""Experiment E1b, parts a to f, on the stored rows of step 0.

Domain type: deterministic (checked in step 0, ``scripts/data_driven_e1b_rows.py``). The
verdicts come from the conflict rule: a cell with two outcomes and support two is wrong; no
test decides. G and p-values are computed and written apart.

    uv run python scripts/data_driven_e1b.py --part a|b|c|d|e|f \
        [--out results/data_driven/e1b] [--e1 results/data_driven/e1] [--workers 11]

Each part writes ``<out>/part_<x>.json`` (records) and ``<out>/part_<x>.md`` (tables and one
line per prediction). Part c calls the existing exact solver, which sets state: it is an
answer key. No other part sets a state.
"""

# ruff: noqa: E501  (table rows and verdicts are kept on one line each)
from __future__ import annotations

import argparse
import ast
import json
import multiprocessing
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# The E1 script lies next to this one; running a script puts its folder on the import path.
from data_driven_e1 import KEPT, OPERATOR, P_AT, P_IN, TAXI_AT, candidates, config, lifter_for

from reprel.data_driven.coded_check import (
    View,
    _loop,
    cell_conflicts,
    check_coded,
    score_coded,
)
from reprel.data_driven.instrument import DONE, NEXT, REWARD, Candidate
from reprel.data_driven.loop import run_loop
from reprel.data_driven.rows import OTHERS_ON_CELL
from reprel.data_driven.stats import bootstrap_interval
from reprel.data_driven.stored import load_rows
from reprel.data_driven.taxi import OTHERS_IN_TAXI
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.scripts.common import build_domain, build_planner
from reprel.verification.adapter import make_adapter
from reprel.verification.counters import Counters
from reprel.verification.ground import OPTIMALITY_TOLERANCE, solve_subtask

DEST = "dest(P,Location)"
PREFIXES = (1_000, 3_000, 10_000, 30_000, 100_000)
PARTS = ("whole", "third 1", "third 2", "third 3")
STEPS_B = 1_000_000
SEEDS = range(10)
PASSENGERS = (2, 3)
ANSWER_ON = (TAXI_AT, P_AT, P_IN, OTHERS_ON_CELL)
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------- shared helpers
def all_candidates() -> dict[str, Candidate]:
    """The E1 candidates and N2: N with the taxi's cell as a parent of ``next:at(P,Location)``."""
    found = dict(candidates())
    parents = dict(found["N"].parents)
    parents[NEXT + P_AT] = frozenset({P_AT, TAXI_AT})
    found["N2"] = Candidate(parents)
    return found


def lifted(table: Any) -> list[str]:
    """The eight lifted variables (the control variable ``others:in_taxi`` left out)."""
    return [c for c in table.columns if c != OTHERS_IN_TAXI]


def free_of(table: Any) -> frozenset[str]:
    """Variables about the operator's own argument P (they cost nothing in the score)."""
    return frozenset(c for c in table.own_columns if c != TAXI_AT)


def spread(values: list[float], digits: int = 2) -> str:
    """Mean [bootstrap 95% interval] (min-max) over the seeds."""
    if not values:
        return "n/a"
    low, high = bootstrap_interval(values, RNG)
    return f"{statistics.mean(values):.{digits}f} [{low:.{digits}f}, {high:.{digits}f}] ({min(values):.{digits}f}-{max(values):.{digits}f})"


def table_md(header: list[str], rows: list[list[str]]) -> list[str]:
    """A markdown table."""
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(r) + " |" for r in rows),
        "",
    ]


def vstar(
    e1: Path, name: str, passengers: int, failure: bool, everything: bool = False
) -> list[str]:
    """True violating cells of a kept set, from E1's answer key."""
    truth = json.loads((e1 / "truth" / "truth.json").read_text())
    for r in truth["exact"]:
        if (r["passengers"], r["reward"], r["failure"], r["on_cell"]) == (
            passengers,
            "intrinsic",
            failure,
            "required",
        ):
            return sorted(
                r["sets"][name][
                    "violating_cells_all_reachable" if everything else "violating_cells"
                ]
            )
    raise KeyError((name, passengers, failure))


def short(cell: str) -> str:
    """A cell name as "taxi on <cell>, P at <cell>"."""
    key, action = ast.literal_eval(cell)
    where = [k[0][0] if k else "-" for k in key[:2]]
    return f"taxi {where[0]}, P {where[1]}, {action}"


def b_logs() -> list[tuple[int, bool, int]]:
    """(passengers, failure, seed) of every training run."""
    return [(n, failing, seed) for n in PASSENGERS for failing in (True, False) for seed in SEEDS]


def separate_tests(view: View, candidate: Candidate, seed: list[int]) -> list[dict[str, Any]]:
    """G and p-values of every variable outside the parents, per own target (no verdict)."""
    found = []
    for position, target in enumerate(candidate.targets()):
        if not (target in (REWARD, DONE) or target[len(NEXT) :] in view.own):
            continue
        outcome, _ = view.outcome(target)
        parents = candidate.parents.get(target, frozenset())
        for test in _loop(view, target, parents, outcome, [*seed, position, 99], 1000, 5, 0)[0][
            "tests"
        ]:
            found.append(
                {
                    "target": target,
                    "variable": test["column"],
                    "p_values": test["plain"],
                    "strength": test["strength"],
                    "result": test["result"],
                }
            )
    return found


# ---------------------------------------------------------------------- part a
def part_a_task(task: tuple[str, str, int, Any, int]) -> dict[str, Any]:
    """N2 on one log: the checks of N in E1, the score of four candidates, the tests apart."""
    out, source, passengers, third, seed = task
    cands = all_candidates()
    record: dict[str, Any] = {
        "source": source,
        "passengers": passengers,
        "seed": seed,
        "checks": [],
        "score": {},
    }
    settings: list[tuple[str, Path]]
    if source == "a":
        record["cap"] = third
        settings = [
            (label, Path(out) / "raw" / f"a_{passengers}_{third}_{seed}_{label}")
            for label in ("off", "on")
        ]
    else:
        record["failure"] = third
        settings = [
            (
                "on" if third else "off",
                Path(out) / "raw" / f"b_{passengers}_{str(third).lower()}_{seed}",
            )
        ]
    for label, path in settings:
        table, arrays, _ = load_rows(path)
        scope = arrays["scope"]
        if source == "a":
            selections = [(f"n {n:,}", scope & (arrays["step"] < n)) for n in PREFIXES]
        else:
            cut = STEPS_B // 3
            selections = [
                ("whole", scope), ("third 1", scope & (arrays["step"] < cut)),
                ("third 2", scope & (arrays["step"] >= cut) & (arrays["step"] < 2 * cut)),
                ("third 3", scope & (arrays["step"] >= 2 * cut)),
            ]  # fmt: skip
        base = [2, int(source == "b"), passengers, int(third), seed, int(label == "on")]
        for position, (name, rows) in enumerate(selections):
            view = View(table, arrays, rows, lifted(table))
            cells = cell_conflicts(view, ANSWER_ON, OPERATOR)
            check = check_coded(view, cands["N2"], OPERATOR, [*base, position])
            own = [b for b in check["blames"] if check["targets"][b["target"]]["own"]]
            record["checks"].append(
                {
                    "failure": label, "selection": name, "rows": len(view),
                    "cells_with_two_outcomes": len(cells["conflicts"]),
                    "blames_own": [[b["target"], b["rule"], b["kind"], b["columns"], b["support"]] for b in own],
                    "dest_in_blame": sum(DEST in b["columns"] for b in check["blames"]),
                    "unexplained_own": sum(v["unexplained_profiles"] for v in check["targets"].values() if v.get("own") and v.get("groups")),
                    "rules": {t: v.get("rule") for t, v in check["targets"].items()},
                    "status": check["status"],
                    "coverage_reward": {k.split("|")[0]: v for k, v in check["coverage"].items() if k.endswith("|reward")},
                }
            )  # fmt: skip
        # The largest selection: score of the four candidates, and the tests of N2 apart.
        largest = View(table, arrays, scope, lifted(table))
        record["score"][label] = {
            name: score_coded(largest, cands[name], free_of(table))
            for name in ("H", "N", "N2", "positive")
        }
        record.setdefault("separate", {})[label] = separate_tests(largest, cands["N2"], base)
    return record


def part_a(out: Path, e1: Path, workers: int) -> tuple[list[dict[str, Any]], list[str]]:
    """N2, the corrected negative control."""
    tasks = [
        (str(out), "a", n, cap, seed) for n in PASSENGERS for cap in (50, 1000) for seed in SEEDS
    ]
    tasks += [(str(out), "b", n, failing, seed) for n, failing, seed in b_logs()]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        records = pool.map(part_a_task, tasks, chunksize=1)
    lines = [
        "## Part a. N2, the corrected negative control",
        "",
        "Rule that produced the verdicts: the conflict rule (deterministic domain). The next value of a kept summary variable is not certified.",
        "",
    ]
    rows, verdicts = [], []
    failed = 0
    for source in ("a", "b"):
        checks = [c for r in records if r["source"] == source for c in r["checks"]]
        cells = sum(c["cells_with_two_outcomes"] for c in checks)
        blames = Counter(
            f"`{b[0]}`: {b[2]} `{' & '.join(b[3])}` ({b[1]})"
            for c in checks
            for b in c["blames_own"]
        )
        supports = [b[4] for c in checks for b in c["blames_own"]]
        dest = sum(c["dest_in_blame"] for c in checks)
        unexplained = sum(c["unexplained_own"] for c in checks)
        rules = Counter(
            rule for c in checks for t, rule in c["rules"].items() if rule and "summary" not in rule
        )
        failed += cells + len(supports) + dest
        rows.append([source, str(len(checks)), str(cells), str(len(supports)), "; ".join(f"{k}: {v}" for k, v in sorted(blames.items())) or "none",
                     f"{min(supports)}-{max(supports)}" if supports else "n/a", str(dest), str(unexplained), "; ".join(f"{k}: {v}" for k, v in sorted(rules.items()))])  # fmt: skip
    lines += table_md(
        [
            "source",
            "checks",
            "cells with two outcomes",
            "blames on own targets",
            "the blames, per target (rule)",
            "support, min-max",
            "blames with `dest(P,Location)`",
            "unexplained profiles on own targets",
            "rule used per own target (target checks)",
        ],
        rows,
    )
    verdicts.append(
        f"Prediction a {'HELD' if failed == 0 else 'FAILED'}: N2 has {sum(int(r[2]) for r in rows)} cells with two outcomes, {sum(int(r[3]) for r in rows)} blames on own targets and {sum(int(r[6]) for r in rows)} blames with dest(P,Location), in {sum(int(r[1]) for r in rows)} checks."
    )
    # Score.
    rows = []
    ok_all = True
    for n_pass in PASSENGERS:
        settings: list[tuple[str, list[dict[str, Any]]]] = [
            (
                f"a, {n_pass} passengers, cap {cap}, n = 100,000",
                [
                    r["score"]["on"]
                    for r in records
                    if r["source"] == "a" and (r["passengers"], r["cap"]) == (n_pass, cap)
                ],
            )
            for cap in (50, 1000)
        ]
        settings.append(
            (
                f"b, {n_pass} passengers, whole run",
                [
                    r["score"]["on"]
                    for r in records
                    if r["source"] == "b" and (r["passengers"], r["failure"]) == (n_pass, True)
                ],
            )
        )
        for label, scores in settings:
            mean = {}
            for name in ("H", "N", "N2", "positive"):
                full = [float(s[name]["score"]) for s in scores]
                main = [
                    float(
                        s[name]["errors_per_target"].get("reward", 0)
                        + s[name]["errors_per_target"].get("done", 0)
                    )
                    for s in scores
                ]
                mean[name] = statistics.mean(full)
                rows.append([label, name, spread([float(s[name]["errors"]) for s in scores], 1), str(scores[0][name]["size"]), spread(full, 1), spread(main, 1),
                             spread([m + scores[0][name]["size"] for m in main], 1), spread([float(s[name]["errors_on_summary_targets"]) for s in scores], 1)])  # fmt: skip
            n2_main = sum(
                s["N2"]["errors_per_target"].get("reward", 0)
                + s["N2"]["errors_per_target"].get("done", 0)
                for s in scores
            )
            best = mean["N2"] < min(mean["H"], mean["N"], mean["positive"])
            seeds = sum(
                s["N2"]["score"] < min(s["H"]["score"], s["N"]["score"], s["positive"]["score"])
                for s in scores
            )
            ok_all &= best and n2_main == 0
            verdicts.append(
                f"Prediction a-score ({label}) {'HELD' if best and n2_main == 0 else 'FAILED'}: full score N2 {mean['N2']:.1f}, H {mean['H']:.1f}, N {mean['N']:.1f}, positive control {mean['positive']:.1f}; N2 lowest in {seeds}/{len(scores)} seeds; N2 errors on reward and done, all seeds: {n2_main}."
            )
    lines += [
        "### Score, failure on, in-scope rows (lower is better)",
        "",
        "Errors on own targets of held-out trajectories (20%); size = kept variables not about P.",
        "",
    ]
    lines += table_md(
        [
            "source and setting",
            "candidate",
            "errors, all own targets",
            "size",
            "full score",
            "errors on reward and done",
            "score on reward and done only",
            "errors on summary targets (not in the score)",
        ],
        rows,
    )
    # Tests, apart.
    results = Counter(
        (t["target"], t["variable"], t["result"])
        for r in records
        for tests in r["separate"].values()
        for t in tests
    )
    lines += [
        "### G and p-values of N2 at the largest n (reported apart; they change no verdict)",
        "",
        "For every own target and every variable outside its parents: the result of five draws of the independence test on all rows. `n/a` = no group in which both the variable and the outcome take two values.",
        "",
    ]
    lines += table_md(
        ["target", "variable", "result of the five p-values", "logs and settings"],
        [[f"`{t}`", f"`{v}`", res, str(count)] for (t, v, res), count in sorted(results.items())],
    )
    return records, [*lines, *(f"- {v}" for v in verdicts), ""]


# ---------------------------------------------------------------------- part b
def part_b(out: Path, e1: Path, workers: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Which V* cells the learner's data misses, from E1's stored records."""
    lines = [
        "## Part b. Which V* cells the learner misses (source (b), failure on; from E1's records)",
        "",
        "Support = independent pairs of trajectories behind two outcomes of the cell (0 when only one outcome was seen).",
        "",
    ]
    records, verdicts = [], []
    for n_pass in PASSENGERS:
        wanted = vstar(e1, KEPT["H"][0], n_pass, True)
        runs = [
            json.loads((e1 / "raw" / f"b_{n_pass}_true_{seed}.json").read_text()) for seed in SEEDS
        ]
        rows = []
        missed_everywhere = []
        for cell in wanted:
            entry: dict[str, Any] = {"passengers": n_pass, "cell": cell, "seeds": []}
            for run in runs:
                whole = run["in_scope"]["whole"]["H"]["cells"]
                counts = whole["rows_per_cell"].get(cell, [])
                conflict = whole["conflicts"].get(cell)
                entry["seeds"].append(
                    {
                        "rows": sum(counts), "rarer": sum(counts[1:]), "outcomes": len(counts),
                        "support": conflict["support"] if conflict else 0,
                        "thirds": [sum(run["in_scope"][part]["H"]["cells"]["rows_per_cell"].get(cell, [])) for part in PARTS[1:]],
                    }
                )  # fmt: skip
            records.append(entry)
            seeds = entry["seeds"]
            with_two = sum(s["support"] >= 2 for s in seeds)
            if with_two == 0:
                missed_everywhere.append(cell)
            rows.append([
                str(n_pass), short(cell), spread([float(s["rows"]) for s in seeds], 1), spread([float(s["rarer"]) for s in seeds], 1),
                f"{sum(s['outcomes'] >= 2 for s in seeds)}/10", spread([float(s["support"]) for s in seeds], 1), f"{with_two}/10",
                " / ".join(f"{statistics.mean(s['thirds'][i] for s in seeds):.1f}" for i in range(3)),
                "".join("x" if s["support"] >= 2 else "." for s in seeds),
            ])  # fmt: skip
        lines += table_md(["passengers", "cell", "rows seen", "rows of the rarer outcome", "seeds with two outcomes", "support", "seeds with support two",
                           "rows in third 1 / 2 / 3 (mean)", "support two by seed 0-9 (x = yes)"], rows)  # fmt: skip
        per_seed = [
            sum(e["seeds"][seed]["support"] >= 2 for e in records if e["passengers"] == n_pass)
            for seed in SEEDS
        ]
        lines += [
            f"{n_pass} passengers: cells with support two per seed (seeds 0 to 9): {per_seed}.",
            "",
        ]
        if n_pass == 2:
            verdicts.append(
                f"Prediction b {'HELD' if not missed_everywhere else 'FAILED'}: with 2 passengers {len(missed_everywhere)} of 12 cells are without support two in all 10 seeds"
                + (
                    f" ({'; '.join(short(c) for c in missed_everywhere)})"
                    if missed_everywhere
                    else ""
                )
                + "."
            )
    return records, [*lines, *(f"- {v}" for v in verdicts), ""]


# ---------------------------------------------------------------------- part c
def part_c_task(task: tuple[int, bool, tuple[str, ...], list[str], list[str]]) -> dict[str, Any]:
    """Exact values of one instance; best actions of the states the wanted cells merge."""
    passengers, failing, args, wanted, wanted_all = task
    started = time.monotonic()
    cfg = config(passengers, failing, 1)
    domain, planner = build_domain(cfg), build_planner(cfg)
    lifter = lifter_for(cfg, domain, planner)
    op = lifter.spec.instantiate(args)
    starts = [
        s
        for s in make_adapter(domain).enumerate_states()  # type: ignore[attr-defined]
        if op.precondition_holds(s, signature=domain.predicates)
    ]
    solution = solve_subtask(domain, op, starts, lifter.semantics, cfg.agent.gamma, Counters())
    positions = [lifter.columns.index(c) for c in KEPT["H"][1]]
    pickup = solution.actions.index("pickup")
    v = solution.v()
    found: dict[str, list[list[Any]]] = {}
    for i, state in enumerate(solution.states):
        key = repr((tuple(lifter.values(state, op)[p] for p in positions), "pickup"))
        scope = bool(solution.in_scope[i])
        if not ((scope and key in wanted) or key in wanted_all):
            continue
        q = solution.q[i]
        best = [
            a
            for a, value in zip(solution.actions, q, strict=True)
            if value >= v[i] - OPTIMALITY_TOLERANCE
        ]
        others = sorted(float(v[i] - value) for value in q if value < v[i] - OPTIMALITY_TOLERANCE)
        rider = any(a.args[0] not in args for a in state.atoms_with("in"))
        found.setdefault(key, []).append(
            [
                best,
                float(v[i]),
                float(v[i] - q[pickup]),
                others[0] if others else None,
                scope,
                rider,
                [float(x) for x in q],
            ]
        )
    return {
        "passengers": passengers, "failure": failing, "instance": f"pickup({','.join(args)})",
        "states_solved": len(solution.states), "states_in_scope": int(solution.in_scope.sum()),
        "seconds": round(time.monotonic() - started, 1), "cells": found, "actions": list(solution.actions),
        "gamma": cfg.agent.gamma, "step_cost": lifter.semantics.step_cost, "terminal_reward": 11.0,
    }  # fmt: skip


def part_c(
    out: Path, e1: Path, workers: int, passengers: tuple[int, ...] = PASSENGERS
) -> tuple[list[dict[str, Any]], list[str]]:
    """Does the best action change inside a V* cell?"""
    tasks = []
    for n_pass in passengers:
        for failing in (True, False):
            wanted = vstar(e1, KEPT["H"][0], n_pass, True)
            wanted_all = (
                vstar(e1, KEPT["H"][0], n_pass, False, everything=True) if not failing else []
            )
            tasks += [
                (n_pass, failing, (f"p{i}",), wanted, wanted_all) for i in range(1, n_pass + 1)
            ]
    with multiprocessing.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
        records = pool.map(part_c_task, tasks, chunksize=1)
    lines = [
        "## Part c. Does the best action change inside a cell? (exact solver; an answer key, it sets state)",
        "",
        f"Value iteration of `reprel.verification.ground.solve_subtask`, discount {records[0]['gamma']}, intrinsic reward {records[0]['step_cost']} per step, terminal reward 11. A best action is within {OPTIMALITY_TOLERANCE} of the best value. `pickup` is the conflicting action of every cell.",
        "",
    ]
    lines += table_md(["passengers", "failure", "instance", "states solved", "of them in scope", "seconds"],
                      [[str(r["passengers"]), "on" if r["failure"] else "off", r["instance"], f"{r['states_solved']:,}", f"{r['states_in_scope']:,}", str(r["seconds"])] for r in records])  # fmt: skip
    verdicts = []
    for title, scope_only, failures in (("The 12 V* cells: in-scope ground states merged by the cell, over the instances", True, (True, False)),
                                         ("The 4 cells of V*-all, failure off: every reachable ground state merged by the cell", False, (False,))):  # fmt: skip
        lines += [f"### {title}", ""]
        rows = []
        same_everywhere, pickup_best_anywhere, differ_all, as_predicted = True, False, True, True
        for n_pass in passengers:
            for failing in failures:
                wanted = (
                    vstar(e1, KEPT["H"][0], n_pass, True)
                    if scope_only
                    else vstar(e1, KEPT["H"][0], n_pass, False, everything=True)
                )
                for cell in wanted:
                    states = [
                        s
                        for r in records
                        if (r["passengers"], r["failure"]) == (n_pass, failing)
                        for s in r["cells"].get(cell, [])
                        if s[4] or not scope_only
                    ]
                    sets = Counter(tuple(s[0]) for s in states)
                    same = len(sets) == 1
                    pickup_best = sum("pickup" in s[0] for s in states)
                    loss = [s[2] for s in states]
                    margin = [s[3] for s in states if s[3] is not None]
                    # The smallest loss of one action played in every merged state.
                    actions = next(r["actions"] for r in records)
                    regret = min(
                        (max(s[1] - s[6][a] for s in states), actions[a])
                        for a in range(len(actions))
                    )
                    rows.append([str(n_pass), "on" if failing else "off", short(cell), str(len(states)), "yes" if same else "no",
                                 "; ".join(f"{{{', '.join(k)}}}: {v}" for k, v in sorted(sets.items())), f"{pickup_best}/{len(states)}",
                                 f"{min(loss):.4f} to {max(loss):.4f}", f"{min(margin):.4f}" if margin else "n/a", f"{regret[1]}: {regret[0]:.4f}"])  # fmt: skip
                    same_everywhere &= same
                    pickup_best_anywhere |= pickup_best > 0
                    differ_all &= not same
                    if not scope_only:
                        as_predicted &= all(("pickup" in s[0]) == (not s[5]) for s in states)
        lines += table_md(["passengers", "failure", "cell", "merged states", "same set of best actions", "sets of best actions (states)", "states where `pickup` is a best action",
                           "loss of `pickup` against the best action", "smallest gap, best to next-best action", "one action for the whole cell: its largest loss"], rows)  # fmt: skip
        if scope_only:
            verdicts.append(
                f"Prediction c1 {'HELD' if same_everywhere and not pickup_best_anywhere else 'FAILED'}: same set of best actions in every cell: {'yes' if same_everywhere else 'no'}; `pickup` a best action in some merged state: {'yes' if pickup_best_anywhere else 'no'} (passengers {list(passengers)})."
            )
        else:
            verdicts.append(
                f"Prediction c2 {'HELD' if differ_all and as_predicted else 'FAILED'}: the set of best actions differs in every cell of V*-all: {'yes' if differ_all else 'no'}; `pickup` is a best action exactly where nobody rides: {'yes' if as_predicted else 'no'}."
            )
    for r in records:
        r["cells"] = {k: [s[:6] for s in v] for k, v in r["cells"].items()}
    return records, [*lines, *(f"- {v}" for v in verdicts), ""]


# ---------------------------------------------------------------------- part d and f
def calls_of(
    out: Path, passengers: int, failing: bool, seed: int
) -> tuple[Any, dict[str, np.ndarray], list[list[Any]]]:
    """Table, arrays and calls of one training run."""
    table, arrays, extra = load_rows(out / "raw" / f"b_{passengers}_{str(failing).lower()}_{seed}")
    return table, arrays, extra["calls"]


def part_d(out: Path, e1: Path, workers: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Calls of ``pickup(P)`` that start with P already delivered."""
    records = []
    for n_pass, failing, seed in b_logs():
        _, _, calls = calls_of(out, n_pass, failing, seed)
        delivered = [c for c in calls if c[4]]
        outside = [c for c in calls if not c[3]]
        records.append(
            {
                "passengers": n_pass, "failure": failing, "seed": seed, "calls": len(calls),
                "rows": sum(c[5] for c in calls), "delivered_calls": len(delivered),
                "delivered_rows": sum(c[5] for c in delivered), "outside_calls": len(outside),
                "outside_rows": sum(c[5] for c in outside),
                "outside_not_delivered": sum(not c[4] for c in outside),
                "delivered_in_scope": sum(c[3] for c in delivered),
                "longest_delivered_call": max((c[5] for c in delivered), default=0),
                "first_delivered_step": min((c[2] for c in delivered), default=None),
                "last_delivered_step": max((c[2] for c in delivered), default=None),
                "delivered_by_third": [sum(1 for c in delivered if lo <= c[2] < hi) for lo, hi in ((0, STEPS_B // 3), (STEPS_B // 3, 2 * (STEPS_B // 3)), (2 * (STEPS_B // 3), 10**9))],
            }
        )  # fmt: skip
    lines = [
        "## Part d. `pickup(P)` called for a passenger that is already delivered (source (b))",
        "",
        "A call = consecutive steps of one operator instance inside one episode. Source (a): 0 by construction (a row exists only where the precondition holds).",
        "",
    ]
    rows = []
    ok = True
    for n_pass in PASSENGERS:
        for failing in (True, False):
            recs = [r for r in records if (r["passengers"], r["failure"]) == (n_pass, failing)]
            with_one = sum(r["delivered_calls"] > 0 for r in recs)
            expected = (with_one == len(recs)) if (not failing and n_pass == 3) else with_one == 0
            ok &= expected
            rows.append([str(n_pass), "on" if failing else "off", spread([float(r["calls"]) for r in recs], 0), spread([float(r["delivered_calls"]) for r in recs], 1),
                         f"{with_one}/{len(recs)}", spread([float(r["delivered_rows"]) for r in recs], 0), spread([100 * r["delivered_rows"] / r["rows"] for r in recs], 2),
                         str(max(r["longest_delivered_call"] for r in recs)), " / ".join(f"{statistics.mean(r['delivered_by_third'][i] for r in recs):.1f}" for i in range(3)),
                         str(sum(r["outside_not_delivered"] for r in recs)), str(sum(r["delivered_in_scope"] for r in recs))])  # fmt: skip
    lines += table_md(["passengers", "failure", "calls of `pickup`", "calls with P delivered at the start", "runs with such a call", "rows of those calls", "share of all `pickup` rows (%)",
                       "longest such call (rows)", "such calls in third 1 / 2 / 3 (mean)", "calls starting outside the scope with P not delivered (all seeds)", "calls with P delivered that start in scope (all seeds)"], rows)  # fmt: skip
    verdict = (
        f"Prediction d {'HELD' if ok else 'FAILED'}: runs with a call of pickup(P) for a delivered P: "
        + "; ".join(f"{r[0]} passengers, failure {r[1]}: {r[4]}" for r in rows)
        + "."
    )
    return records, [*lines, f"- {verdict}", ""]


def part_f(out: Path, e1: Path, workers: int) -> tuple[list[dict[str, Any]], list[str]]:
    """The failure-off table of all rows, without the calls that started outside the scope."""
    records = []
    for n_pass in PASSENGERS:
        wanted = set(vstar(e1, KEPT["H"][0], n_pass, False, everything=True))
        for seed in SEEDS:
            table, arrays, calls = calls_of(out, n_pass, False, seed)
            outside = np.array([not c[3] for c in calls], dtype=bool)
            delivered = np.array([bool(c[4]) for c in calls], dtype=bool)
            removed = outside[arrays["call"]]
            record: dict[str, Any] = {
                "passengers": n_pass, "seed": seed, "rows": len(removed), "rows_removed": int(removed.sum()),
                "calls": len(calls), "calls_removed": int(outside.sum()),
                "removed_not_in_part_d": int((outside & ~delivered).sum()), "part_d_not_removed": int((delivered & ~outside).sum()),
            }  # fmt: skip
            for label, rows in (("before", np.ones(len(removed), dtype=bool)), ("after", ~removed)):
                hand = cell_conflicts(
                    View(table, arrays, rows, lifted(table)), KEPT["H"][1], OPERATOR
                )["conflicts"]
                control = cell_conflicts(
                    View(table, arrays, rows, list(table.columns)), KEPT["N-out"][1], OPERATOR
                )["conflicts"]
                record[label] = {
                    "H_in": sum(k in wanted for k in hand), "H_in_two": sum(k in wanted and v["support"] >= 2 for k, v in hand.items()),
                    "H_outside": sum(k not in wanted for k in hand), "N_out": len(control), "N_out_two": sum(v["support"] >= 2 for v in control.values()),
                }  # fmt: skip
            records.append(record)
    lines = [
        "## Part f. Table of all rows, failure off, POST HOC (source (b))",
        "",
        '**Post hoc: the rule "drop the rows of calls that started with the precondition false" was decided after seeing E1\'s data.** Both tables are kept. V*-all = 4 cells.',
        "",
    ]
    rows = []
    ok = True
    for n_pass in PASSENGERS:
        recs = [r for r in records if r["passengers"] == n_pass]
        for label in ("before", "after"):
            rows.append([str(n_pass), label + (" (post hoc)" if label == "after" else " (as in E1)"),
                         spread([float(r["rows"] - (r["rows_removed"] if label == "after" else 0)) for r in recs], 0),
                         spread([float(r[label]["H_in"]) for r in recs]), spread([float(r[label]["H_in_two"]) for r in recs]),
                         str(sum(r[label]["H_outside"] for r in recs)), str(sum(r[label]["N_out"] for r in recs)), f"{sum(r[label]['N_out'] > 0 for r in recs)}/{len(recs)}"])  # fmt: skip
        ok &= all(
            r["after"]["N_out"] == 0
            and r["after"]["H_outside"] == 0
            and r["removed_not_in_part_d"] == 0
            and r["part_d_not_removed"] == 0
            for r in recs
        )
    lines += table_md(["passengers", "table", "rows", "cells of V*-all with two outcomes under H", "of them with support two", "cells with two outcomes outside V*-all under H (all seeds)",
                       "cells with two outcomes under the control N-out (all seeds)", "runs with one under N-out"], rows)  # fmt: skip
    rows = [[str(n), spread([float(r["rows_removed"]) for r in records if r["passengers"] == n], 0), spread([float(r["calls_removed"]) for r in records if r["passengers"] == n], 1),
             str(sum(r["removed_not_in_part_d"] for r in records if r["passengers"] == n)), str(sum(r["part_d_not_removed"] for r in records if r["passengers"] == n))] for n in PASSENGERS]  # fmt: skip
    lines += table_md(
        [
            "passengers",
            "rows removed per run",
            "calls removed per run",
            "removed calls that are not part-d calls (all seeds)",
            "part-d calls not removed (all seeds)",
        ],
        rows,
    )
    verdict = f"Prediction f {'HELD' if ok else 'FAILED'}: after the removal, cells with two outcomes under N-out: {sum(r['after']['N_out'] for r in records)}; under H outside V*-all: {sum(r['after']['H_outside'] for r in records)}; removed calls not in part d: {sum(r['removed_not_in_part_d'] for r in records)}; part-d calls not removed: {sum(r['part_d_not_removed'] for r in records)}."
    return records, [*lines, f"- {verdict}", ""]


# ---------------------------------------------------------------------- part e
STARTS = {"H": (TAXI_AT, P_AT, P_IN), "N2": ANSWER_ON, "positive": (TAXI_AT, P_IN)}


def part_e_task(task: tuple[str, str, int, bool, int]) -> dict[str, Any]:
    """The loop from three starts on the in-scope rows of one log; per-target blames of H."""
    out, source, passengers, failing, seed = task
    label = "on" if failing else "off"
    name = (
        f"a_{passengers}_50_{seed}_{label}"
        if source == "a"
        else f"b_{passengers}_{str(failing).lower()}_{seed}"
    )
    table, arrays, _ = load_rows(Path(out) / "raw" / name)
    record: dict[str, Any] = {
        "source": source,
        "passengers": passengers,
        "failure": failing,
        "seed": seed,
        "loops": {},
    }
    base = [3, int(source == "b"), passengers, int(failing), seed]
    for position, (start, kept) in enumerate(STARTS.items()):
        started = time.monotonic()
        record["loops"][start] = run_loop(
            table, arrays, arrays["scope"], kept, lifted(table), OPERATOR, [*base, position]
        )
        record["loops"][start]["seconds"] = round(time.monotonic() - started, 1)
    # Per-target blames of H over the whole log: reported, not acted on.
    view = View(table, arrays, arrays["scope"], lifted(table))
    hand = all_candidates()["H"]
    check = check_coded(view, hand, OPERATOR, [*base, 9])
    record["per_target"] = [
        [b["target"], b["rule"], b["kind"], b["columns"], b["support"], b["treated"]]
        for b in check["blames"]
    ]
    record["per_target_tests"] = separate_tests(view, hand, [*base, 9])
    return record


def part_e(out: Path, e1: Path, workers: int) -> tuple[list[dict[str, Any]], list[str]]:
    """The loop on the learner's log (Claim A), with controls and the random logs."""
    tasks = [(str(out), "b", n, failing, seed) for n, failing, seed in b_logs()]
    tasks += [
        (str(out), "a", n, failing, seed)
        for n in PASSENGERS
        for failing in (True, False)
        for seed in SEEDS
    ]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        records = pool.map(part_e_task, tasks, chunksize=1)
    lines = [
        "## Part e. The loop on the log, fed in order (in-scope rows; cell-based; checked every 1,000 steps)",
        "",
        "Rule that produced the verdicts: the conflict rule. A cell with two outcomes and support two is wrong; a blame is direct when the conflicting rows differ in exactly one variable outside K.",
        "",
    ]
    rows, verdicts = [], []
    held: dict[str, bool] = {"e1": True, "e2": True, "e3": True, "e4": True, "e5": True}
    for source in ("b", "a"):
        for n_pass in PASSENGERS:
            for failing in (True, False):
                recs = sorted(
                    (
                        r
                        for r in records
                        if (r["source"], r["passengers"], r["failure"]) == (source, n_pass, failing)
                    ),
                    key=lambda r: r["seed"],
                )
                for start in STARTS:
                    loops = [r["loops"][start] for r in recs]
                    added = Counter(
                        " then ".join(f"{a['variable']} ({a['how']})" for a in loop["additions"])
                        or "nothing"
                        for loop in loops
                    )
                    answer = (
                        list(ANSWER_ON)
                        if failing
                        else ([TAXI_AT, P_AT, P_IN] if start != "N2" else list(ANSWER_ON))
                    )
                    final_ok = [sorted(loop["final"]) == sorted(answer) for loop in loops]
                    left = sum(loop["conflicts_left"] for loop in loops)
                    firsts = [loop["first_conflict_support_two"] for loop in loops]
                    steps = [a["step"] for loop in loops for a in loop["additions"][:1]]
                    supports = [
                        a["support"]
                        for loop in loops
                        for a in loop["additions"]
                        if a["support"] is not None
                    ]
                    unexplained = sum(len(loop["unexplained"]) for loop in loops)
                    rows.append([f"({source})", str(n_pass), "on" if failing else "off", start, "; ".join(f"{k}: {v}" for k, v in sorted(added.items())),
                                 spread([float(f) for f in firsts if f is not None], 0) + f"; in {sum(f is not None for f in firsts)}/{len(loops)}" if any(f is not None for f in firsts) else "none",
                                 spread([float(s) for s in steps], 0) if steps else "n/a", f"{min(supports)}-{max(supports)}" if supports else "n/a",
                                 f"{sum(loop['conflicts_left'] > 0 for loop in loops)}/{len(loops)} ({left} cells)", str(unexplained), f"{sum(final_ok)}/{len(loops)}"])  # fmt: skip
                    names = [[a["variable"] for a in loop["additions"]] for loop in loops]
                    hows = [[a["how"] for a in loop["additions"]] for loop in loops]
                    if start == "H" and failing:
                        good = (
                            all(
                                n == [OTHERS_ON_CELL] and h == ["direct"]
                                for n, h in zip(names, hows, strict=True)
                            )
                            and left == 0
                            and all(final_ok)
                        )
                    elif start == "H":
                        good = all(not n for n in names)
                    elif start == "N2":
                        good = all(not n for n in names)
                    else:
                        good = all(P_AT in n for n in names) and all(final_ok)
                    key = (
                        "e5"
                        if source == "a"
                        else {"H": "e1" if failing else "e2", "N2": "e3", "positive": "e4"}[start]
                    )
                    held[key] &= good
        lines += table_md(["source", "passengers", "failure", "start", "what the loop added, in order (seeds)", "step of the first conflict with support two", "step of the first addition",
                           "support of the blames acted on, min-max", "seeds with a conflict left at the end", "checks without an addition (not explained)", "final set equals the known answer"], rows)  # fmt: skip
        rows = []
    texts = {"e1": "source (b), failure on, start H: others:on_agent_cell added by a direct blame, nothing else, no conflict left, final set = known answer, in every seed",
             "e2": "source (b), failure off, start H: nothing added", "e3": "source (b), start N2: nothing added", "e4": "source (b), start positive control: at(P,Location) added, final set = known answer",
             "e5": "source (a), cap 50: the same four statements"}  # fmt: skip
    verdicts += [
        f"Prediction {k} {'HELD' if ok else 'FAILED'}: {texts[k]}." for k, ok in held.items()
    ]
    # Per seed, the Claim A table.
    lines += ["### Per seed: source (b), failure on, start H (Claim A)", ""]
    rows = []
    for r in sorted(
        (r for r in records if r["source"] == "b" and r["failure"]),
        key=lambda r: (r["passengers"], r["seed"]),
    ):
        loop = r["loops"]["H"]
        first = loop["additions"][0] if loop["additions"] else None
        rows.append([str(r["passengers"]), str(r["seed"]), str(loop["first_conflict_support_two"]), str(first["step"]) if first else "none",
                     f"{first['variable']} ({first['how']}, support {first['support']})" if first else "none", str(first["cells_with_support_two"]) if first else "0",
                     "; ".join(", ".join(a["kept_after"]) for a in loop["additions"]) or "unchanged", f"{loop['conflicts_left']} / {loop['conflicts_left_support_two']}",
                     "yes" if sorted(loop["final"]) == sorted(ANSWER_ON) else "no"])  # fmt: skip
    lines += table_md(["passengers", "seed", "step of the first conflict with support two", "step of the check that acted", "blamed (how, support)", "cells with support two at that check",
                       "set after each addition", "cells with two outcomes left, any / support two", "final set = known answer"], rows)  # fmt: skip
    # Per-target blames of H, not acted on; and the tests apart.
    lines += ["### Per-target blames of H over the whole log (reported, not acted on)", ""]
    blames: dict[tuple[str, ...], list[int]] = {}
    for r in records:
        for target, rule, kind, cols, support, _ in r["per_target"]:
            blames.setdefault(
                (
                    f"({r['source']})",
                    str(r["passengers"]),
                    "on" if r["failure"] else "off",
                    f"`{target}`",
                    rule,
                    kind,
                    f"`{' & '.join(cols)}`",
                ),
                [],
            ).append(support)
    lines += table_md(["source", "passengers", "failure", "target", "rule", "kind", "variables", "seeds", "support, min-median-max"],
                      [[*k, f"{len(v)}/10", f"{min(v)}-{statistics.median(v):.0f}-{max(v)}"] for k, v in sorted(blames.items())])  # fmt: skip
    tests = Counter(
        (
            f"({r['source']})",
            "on" if r["failure"] else "off",
            t["target"],
            t["variable"],
            t["result"],
        )
        for r in records
        for t in r["per_target_tests"]
    )
    lines += [
        "### G and p-values for H over the whole log (reported apart; they change no verdict)",
        "",
        "Result of five draws of the independence test on all rows, per own target and variable outside its parents; summed over passenger counts and seeds.",
        "",
    ]
    lines += table_md(
        ["source", "failure", "target", "variable", "result of the five p-values", "logs"],
        [[s, f, f"`{t}`", f"`{v}`", res, str(c)] for (s, f, t, v, res), c in sorted(tests.items())],
    )
    return records, [*lines, *(f"- {v}" for v in verdicts), ""]


# ---------------------------------------------------------------------- main
RUNNERS = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "f": part_f}


@traced
def run(out: Path, e1: Path, part: str, workers: int) -> int:
    """Run one part and write its records and tables."""
    started = time.monotonic()
    records, lines = RUNNERS[part](out, e1, workers)
    seconds = round(time.monotonic() - started, 1)
    head = [
        f"Git hash `{_git_hash()}`; `uv run python scripts/data_driven_e1b.py {' '.join(sys.argv[1:])}`; wall time {seconds} s. Domain type: deterministic.",
        "",
    ]
    (out / f"part_{part}.md").write_text("\n".join([lines[0], "", *head, *lines[1:]]) + "\n")
    (out / f"part_{part}.json").write_text(
        json.dumps({"git_hash": _git_hash(), "seconds": seconds, "records": records})
    )
    for line in lines:
        if line.startswith("- Prediction"):
            note(line[2:])
            print(line[2:])
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--out", default="results/data_driven/e1b")
    parser.add_argument("--e1", default="results/data_driven/e1")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--passengers", type=int, nargs="*", default=[2, 3])
    args = parser.parse_args(argv)
    # The defaults are E1's; other values are for trying the script on a small sample.
    global SEEDS, PASSENGERS  # noqa: PLW0603
    SEEDS, PASSENGERS = range(args.seeds), tuple(args.passengers)
    with run_log(f"data_driven_e1b_part_{args.part}", args.out, argv):
        return run(Path(args.out), Path(args.e1), args.part, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
