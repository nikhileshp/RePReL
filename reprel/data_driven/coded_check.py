"""The check on coded rows: cells with two outcomes, the per-target check and the score.

Three things are computed from a selection of rows of a :class:`~.coded.CodedRows` table.

``cell_conflicts``: the exact check's way. A cell is (values of the kept columns, action);
the outcome of a row is its reward, its ending and the next value of the kept own columns.
For every cell with two outcomes: the step at which the second outcome appeared and the step
at which two outcomes were backed by two independent pairs of trajectories.

``check_coded``: the instrument under the E0b rule with the decisions taken after E0b. For an
own target without mixed profiles the exact conflict rule (the code of ``mixed._exact``, so
blames and support are found exactly as in E0b); with mixed profiles the independence test
on all rows and the blame loop. For the next value of a kept summary column only whether it
is a function of its parents and the share of groups with mixed outcomes. Every test has its
own random generator, and a column whose p-values fall on both sides of the level is
"borderline" and is not added by the loop.

``score_coded``: held-out prediction errors on own targets plus the size of the kept set.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .citest import g_statistic, permutation_test
from .coded import Code, CodedRows, Example
from .instrument import BLAMED, DONE, MIN_ROWS, NEXT, REWARD, Candidate
from .mixed import EXACT, LEVEL, TEST, _exact, support

# How a blame is treated (E0b decision 5).
ACTED, SEEN_ONCE, NO_SUPPORT = "acted on", "seen once", "no independent pair"
# Result of the five draws of one test.
REJECTS, BORDERLINE, ACCEPTS, NOT_APPLICABLE = "rejects", "borderline", "does not reject", "n/a"
CONSTANT = "untested (constant in scope)"
Arrays = Mapping[str, np.ndarray]


@dataclass(frozen=True)
class _Row:
    """Stands in for a lifted row inside ``mixed._exact``: a trajectory and an example."""

    trajectory_id: int
    code: Code


class View:
    """A selection of rows of a coded table, seen through a list of columns."""

    def __init__(
        self, table: CodedRows, arrays: Arrays, rows: np.ndarray, columns: Sequence[str]
    ) -> None:
        """``rows`` is a boolean array over the table's rows."""
        self.table = table
        self.columns = tuple(columns)
        self.own = tuple(c for c in columns if c in table.own_columns)
        index = np.flatnonzero(rows)
        self.now, self.next = arrays["now"][index], arrays["next"][index]
        self.action, self.reward, self.done = (
            arrays["action"][index], arrays["reward"][index], arrays["done"][index]
        )  # fmt: skip
        self.trajectory, self.step = arrays["trajectory"][index], arrays["step"][index]
        self._values = list(table.values)
        self._rewards, self._endings = list(table.rewards), list(table.endings)

    def __len__(self) -> int:
        """Number of selected rows."""
        return len(self.now)

    def project(self, columns: Sequence[str]) -> tuple[np.ndarray, list[tuple[Hashable, ...]]]:
        """Code of every distinct column tuple on ``columns``, and the projected tuples."""
        positions = [self.table.columns.index(c) for c in columns]
        seen: dict[tuple[Hashable, ...], int] = {}
        codes = np.array(
            [seen.setdefault(tuple(v[i] for i in positions), len(seen)) for v in self._values],
            dtype=np.int64,
        ).reshape(len(self._values))
        return codes, list(seen)

    def outcome(self, target: str) -> tuple[np.ndarray, list[Hashable]]:
        """Code of the target's outcome per row, and the outcome values."""
        if target == REWARD:
            return self.reward, list(self._rewards)
        if target == DONE:
            return self.done, list(self._endings)
        codes, values = self.project([target[len(NEXT) :]])
        return codes[self.next], [v[0] for v in values]

    def example(self, row: int) -> Example:
        """The stored ground step of the coded row at position ``row`` of the view."""
        return self.table.examples[self.code(row)]

    def reward_of(self, row: int) -> float:
        """Reward of the row at position ``row`` of the view."""
        return float(self._rewards[int(self.reward[row])])

    def done_of(self, row: int) -> str:
        """Ending of the row at position ``row`` of the view."""
        return str(self._endings[int(self.done[row])])

    def code(self, row: int) -> Code:
        """The code of the row at position ``row`` of the view."""
        return (
            int(self.now[row]), int(self.action[row]), int(self.reward[row]),
            int(self.done[row]), int(self.next[row]),
        )  # fmt: skip


def describe(example: Example, operator: str) -> dict[str, Any]:
    """A stored ground step as plain data (walls left out)."""
    return {
        "instance": f"{operator}({','.join(example.args)})",
        "trajectory": example.trajectory,
        "step": example.step,
        "state": sorted(str(a) for a in example.state.atoms if a.pred != "wall"),
        "action": example.action,
        "next_state": sorted(str(a) for a in example.next_state.atoms if a.pred != "wall"),
    }


def _pair_support(sides: Sequence[set[int]]) -> int:
    """Largest support over the pairs of outcomes of one cell (greedy, as ``support``)."""
    best = 0
    for i, first in enumerate(sides):
        for second in sides[i + 1 :]:
            # With one trajectory on a side there is at most one independent pair.
            if min(len(first), len(second)) < 2 and best >= 1:
                continue
            best = max(best, support([(first, second)]))
    return best


def cell_conflicts(view: View, kept: Sequence[str], operator: str) -> dict[str, Any]:
    """Cells of ``kept`` with two outcomes among the rows of ``view`` (see the module text).

    Returns the number of cells seen, the rows per cell and outcome, and per conflicting
    cell: its name, the rows per outcome, the step of the first conflict, the step at
    which support reached two (or ``None``), the final support and two ground rows.
    """
    key_codes, keys = view.project(list(kept))
    next_codes, nexts = view.project([c for c in kept if c in view.own])
    n_actions = len(view.table.actions)
    cell = key_codes[view.now] * n_actions + view.action
    out = (view.reward * len(view.table.endings) + view.done) * max(len(nexts), 1) + next_codes[
        view.next
    ]
    if len(cell) == 0:
        return {"cells": 0, "rows": 0, "conflicts": {}, "rows_per_cell": {}}
    pairs = np.unique(np.stack([cell, out]), axis=1)
    cells, counts = np.unique(pairs[0], return_counts=True)
    conflicting = set(cells[counts > 1].tolist())
    conflicts: dict[str, Any] = {}
    state: dict[int, dict[int, set[int]]] = {}
    info: dict[int, dict[str, Any]] = {}
    for row in np.flatnonzero(np.isin(cell, list(conflicting))):
        c, o, t = int(cell[row]), int(out[row]), int(view.trajectory[row])
        sides = state.setdefault(c, {})
        entry = info.setdefault(
            c, {"rows": {}, "first": None, "first_support_two": None, "examples": {}}
        )
        entry["rows"][o] = entry["rows"].get(o, 0) + 1
        new_outcome = o not in sides
        new_trajectory = new_outcome or t not in sides[o]
        sides.setdefault(o, set()).add(t)
        if new_outcome:
            entry["examples"][o] = int(row)
            if len(sides) == 2:
                entry["first"] = int(view.step[row])
        if new_trajectory and len(sides) > 1 and entry["first_support_two"] is None:
            if _pair_support(list(sides.values())) >= 2:
                entry["first_support_two"] = int(view.step[row])
    for c, entry in info.items():
        name = repr((keys[c // n_actions], view.table.actions[c % n_actions]))
        shown = list(entry["examples"].items())[:2]
        conflicts[name] = {
            "rows_per_outcome": sorted(entry["rows"].values(), reverse=True),
            "first": entry["first"],
            "first_support_two": entry["first_support_two"],
            "support": _pair_support(list(state[c].values())),
            "trajectories_per_outcome": sorted((len(s) for s in state[c].values()), reverse=True),
            "examples": [
                {
                    **describe(view.example(r), operator),
                    "reward": view.reward_of(r),
                    "done": view.done_of(r),
                }
                for _, r in shown
            ],
        }
    # Rows per cell and outcome (the stored counts): cell -> rows of each outcome, largest
    # first.
    both, rows_per = np.unique(np.stack([cell, out]), axis=1, return_counts=True)
    per_cell: dict[str, list[int]] = {}
    for c, n in zip(both[0].tolist(), rows_per.tolist(), strict=True):
        name = repr((keys[c // n_actions], view.table.actions[c % n_actions]))
        per_cell.setdefault(name, []).append(n)
    for counts_of_cell in per_cell.values():
        counts_of_cell.sort(reverse=True)
    return {
        "cells": len(cells), "rows": len(cell), "conflicts": conflicts, "rows_per_cell": per_cell
    }  # fmt: skip


def _label(p_values: Sequence[float | None]) -> str:
    """What five draws of a test say (change 10 of E1: both sides of the level = borderline)."""
    if all(p is None for p in p_values):
        return NOT_APPLICABLE
    below = [p is not None and p < LEVEL for p in p_values]
    if all(below):
        return REJECTS
    return BORDERLINE if any(below) else ACCEPTS


def _loop(
    view: View,
    target: str,
    parents: frozenset[str],
    outcome: np.ndarray,
    seed: Sequence[int],
    permutations: int,
    draws: int,
    max_added: int,
) -> list[dict[str, Any]]:
    """The blame loop of one target under the test rule, on all rows.

    Only groups in which the outcome takes two values can change a statistic, so the tests
    are made on the rows of those groups. Strength is G / (2 x all rows of the view).
    """
    rng = np.random.default_rng([abs(int(s)) for s in seed])
    added: list[str] = []
    rounds: list[dict[str, Any]] = []
    while True:
        group_codes, _ = view.project(sorted(parents | set(added)))
        group = group_codes[view.now] * len(view.table.actions) + view.action
        pairs = np.unique(np.stack([group, outcome]), axis=1)
        groups, counts = np.unique(pairs[0], return_counts=True)
        rows = np.isin(group, groups[counts > 1])
        g, y = group[rows].tolist(), outcome[rows].tolist()
        t = view.trajectory[rows].tolist()
        tests: list[dict[str, Any]] = []
        for column in view.columns:
            if column in parents or column in added:
                continue
            codes, _ = view.project([column])
            m = codes[view.now][rows].tolist()
            plain = [
                permutation_test(g, t, m, y, rng, permutations=permutations, thin=False)
                for _ in range(draws)
            ]
            thin: list[float | None] = []
            if not added:
                # The thinned test is the reported secondary, made in the first round only.
                thin = [
                    permutation_test(g, t, m, y, rng, permutations=permutations)
                    for _ in range(draws)
                ]
            strength = 0.0
            if any(p is not None for p in plain):
                _, gc = np.unique(g, return_inverse=True)
                _, mc = np.unique(m, return_inverse=True)
                _, yc = np.unique(y, return_inverse=True)
                strength = g_statistic(gc, mc, yc) / (2 * len(view))
            tests.append(
                {
                    "column": column, "plain": plain, "thin": thin, "strength": strength,
                    "result": _label(plain), "result_thin": _label(thin) if thin else None,
                }
            )  # fmt: skip
        rounds.append({"added": list(added), "tests": tests, "rows_tested": int(rows.sum())})
        rejecting = [t for t in tests if t["result"] == REJECTS]
        if not rejecting or len(added) >= max_added:
            return rounds
        added.append(max(rejecting, key=lambda t: (t["strength"], t["column"]))["column"])


def check_coded(
    view: View,
    candidate: Candidate,
    operator: str,
    seed: Sequence[int],
    *,
    permutations: int = 1000,
    draws: int = 5,
    max_added: int = 3,
    max_examples: int = 2,
) -> dict[str, Any]:
    """The per-target check of ``candidate`` on the rows of ``view`` (see the module text).

    ``seed`` identifies the log and the candidate; the position of the target is appended,
    so every (log, candidate, target) has its own generator.
    """
    kept = candidate.kept()
    masked = [c for c in view.columns if c not in kept]
    n_actions = len(view.table.actions)
    report: dict[str, Any] = {
        "rows": len(view), "kept": sorted(kept), "masked": masked, "targets": {},
        "coverage": {}, "blames": [],
    }  # fmt: skip
    blamed_alone: set[str] = set()
    seen_once: set[str] = set()
    for position, target in enumerate(candidate.targets()):
        parents = candidate.parents.get(target, frozenset())
        own = target in (REWARD, DONE) or target[len(NEXT) :] in view.own
        free = [c for c in view.columns if c not in parents]
        group_codes, _ = view.project(sorted(parents))
        profile_codes, profiles = view.project(free)
        outcome, outcome_values = view.outcome(target)
        group = group_codes[view.now] * n_actions + view.action
        profile = profile_codes[view.now]
        if len(group) == 0:
            report["targets"][target] = {"own": own, "groups": 0}
            continue
        # Coverage of every masked column: groups with two values of 5 or more rows each.
        for column in masked:
            codes, _ = view.project([column])
            pairs, counts = np.unique(
                np.stack([group, codes[view.now]]), axis=1, return_counts=True
            )
            enough = pairs[0][counts >= MIN_ROWS]
            _, values = np.unique(enough, return_counts=True)
            report["coverage"][f"{column}|{target}"] = int((values >= 2).sum())
        # Distinct (group, profile, outcome) with a first row; then outcomes per group/profile.
        triples = np.unique(np.stack([group, profile, outcome]), axis=1)
        n_groups = len(np.unique(triples[0]))
        by_group = np.unique(triples[[0, 2]], axis=1)
        mixed_groups = np.unique(by_group[0], return_counts=True)
        mixed_group_ids = set(mixed_groups[0][mixed_groups[1] > 1].tolist())
        by_profile = np.unique(triples[:2], axis=1, return_counts=True)
        unexplained = int((by_profile[1] > 1).sum())
        entry: dict[str, Any] = {
            "own": own, "groups": n_groups, "groups_with_mixed_outcomes": len(mixed_group_ids),
            "function_of_parents": not mixed_group_ids, "unexplained_profiles": unexplained,
        }  # fmt: skip
        report["targets"][target] = entry
        if not own:
            # A summary target: reported, not blamed and not certified (E0b decision 4).
            entry["rule"] = "none (summary target, not certified)"
            continue
        if unexplained:
            entry["rule"] = TEST
            entry["rounds"] = _loop(
                view, target, parents, outcome, [*seed, position], permutations, draws, max_added
            )
            entry["added_by_loop"] = entry["rounds"][-1]["added"]
            blamed_alone |= set(entry["added_by_loop"])
            continue
        entry["rule"] = EXACT
        if not mixed_group_ids:
            continue
        # The exact rule on the groups with two outcomes, by the code of E0b.
        keep = np.isin(group, list(mixed_group_ids))
        quads, quad_first = np.unique(
            np.stack([group[keep], profile[keep], outcome[keep], view.trajectory[keep]]),
            axis=1,
            return_index=True,
        )
        kept_rows = np.flatnonzero(keep)
        profiled: dict[int, dict[tuple[Hashable, ...], dict[Hashable, list[_Row]]]] = {}
        # In the order of the rows, so that groups, profiles and outcomes are met in the order
        # the E0b check meets them (the greedy support depends on it).
        in_order = np.argsort(quad_first, kind="stable")
        for (g, p, o, t), at in zip(
            quads.T[in_order].tolist(), quad_first[in_order].tolist(), strict=True
        ):
            rows = profiled.setdefault(g, {}).setdefault(profiles[p], {})
            rows.setdefault(outcome_values[o], []).append(_Row(t, view.code(int(kept_rows[at]))))
        for blame in _exact(target, free, list(profiled.values())):  # type: ignore[arg-type]
            treated = (
                ACTED if blame.support >= 2 else SEEN_ONCE if blame.support == 1 else NO_SUPPORT
            )
            if blame.kind == BLAMED and blame.support >= 2:
                blamed_alone.add(blame.columns[0])
            elif blame.kind == BLAMED and blame.support == 1:
                seen_once.add(blame.columns[0])
            record: dict[str, Any] = {
                "target": target, "rule": EXACT, "kind": blame.kind,
                "columns": list(blame.columns), "support": blame.support,
                "groups": blame.conflicts, "treated": treated,
                "masked": [c not in kept for c in blame.columns],
            }  # fmt: skip
            if sum(b["target"] == target for b in report["blames"]) < max_examples:
                record["examples"] = [
                    describe(view.table.examples[row.code], operator)  # type: ignore[attr-defined]
                    for row in (blame.row_a, blame.row_b)
                ]
            report["blames"].append(record)
    # Status per column. A kept column with one value in the table cannot be tested either.
    status: dict[str, str] = {}
    for column in view.columns:
        codes, _ = view.project([column])
        constant = len(np.unique(codes[view.now])) < 2
        if column in kept:
            status[column] = CONSTANT if constant else "kept"
        elif column in blamed_alone:
            status[column] = "blamed"
        elif column in seen_once:
            status[column] = "blamed, seen once"
        elif all(v == 0 for k, v in report["coverage"].items() if k.split("|")[0] == column):
            status[column] = "untested"
        else:
            status[column] = "no conflict found"
    report["status"] = status
    return report


def score_coded(
    view: View,
    candidate: Candidate,
    free_columns: frozenset[str],
    *,
    held_out: float = 0.2,
    seed: int = 0,
) -> dict[str, Any]:
    """Held-out errors on own targets plus size (E1, P8). The split is by trajectory.

    A target is predicted by the most frequent outcome of its group in the training part
    (ties: the outcome with the lowest code). Held-out rows of a group that the training part
    does not have are counted as unseen. Errors on summary targets are returned apart.
    """
    trajectories = np.unique(view.trajectory)
    order = np.random.default_rng(seed).permutation(len(trajectories))
    test_ids = trajectories[order[: int(round(len(trajectories) * held_out))]]
    test = np.isin(view.trajectory, test_ids)
    n_actions = len(view.table.actions)
    errors = unseen = summary_errors = 0
    per_target: dict[str, int] = {}
    for target in candidate.targets():
        own = target in (REWARD, DONE) or target[len(NEXT) :] in view.own
        group_codes, _ = view.project(sorted(candidate.parents.get(target, frozenset())))
        group = group_codes[view.now] * n_actions + view.action
        outcome, _ = view.outcome(target)
        pairs, counts = np.unique(
            np.stack([group[~test], outcome[~test]]), axis=1, return_counts=True
        )
        # Most frequent outcome per group: sort by count, the last entry of a group wins;
        # ties go to the lowest outcome code.
        prediction: dict[int, int] = {}
        for i in np.lexsort((-pairs[1], counts)):
            prediction[int(pairs[0][i])] = int(pairs[1][i])
        predicted = np.array([prediction.get(int(g), -1) for g in group[test]], dtype=np.int64)
        missing = predicted < 0
        wrong = int(((predicted != outcome[test]) & ~missing).sum())
        per_target[target] = wrong
        if own:
            errors += wrong
            unseen += int(missing.sum())
        else:
            summary_errors += wrong
    size = len(candidate.kept() - free_columns)
    return {
        "errors": errors, "size": size, "score": errors + size, "unseen": unseen,
        "held_out_rows": int(test.sum()), "held_out_trajectories": len(test_ids),
        "errors_on_summary_targets": summary_errors, "errors_per_target": per_target,
    }  # fmt: skip
