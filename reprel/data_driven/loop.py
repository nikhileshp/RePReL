"""The add-and-retest loop on a log fed in order, for a deterministic domain (E1b).

Cell-based: a cell is (values of the kept variables K, action) and the outcome of a row is
its reward, its ending and the next value of the kept own variables. A cell is *wrong* when
it has two outcomes with support two; no test decides that. The blame is

- *direct* when two rows of one cell with different outcomes differ in exactly one variable
  outside K (found by the code of ``mixed._exact``, with its support);
- *tested* when no direct blame has support two: the independence test picks the variable
  with the strongest dependence among those whose p-values are all below the level;
- absent when rows agree in every lifted variable and differ in outcome ("not explained by
  any listed variable"), or when the test picks nothing ("not explained").

The log is checked at every ``every`` environment steps on all rows seen so far. After an
addition the same step is checked again. G and p-values are returned with every blame and
change no verdict.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from math import ceil
from typing import Any

import numpy as np

from .citest import g_statistic, permutation_test
from .coded import CodedRows
from .coded_check import REJECTS, View, _label, _Row, cell_conflicts, describe
from .instrument import BLAMED
from .mixed import _exact

DIRECT, TESTED = "direct", "tested"
NOT_EXPLAINED = "not explained"
NOT_LISTED = "wrong, not explained by any listed variable"


def cell_codes(view: View, kept: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per row: the code of its cell and the code of its outcome (see the module text)."""
    key_codes, _ = view.project(list(kept))
    next_codes, nexts = view.project([c for c in kept if c in view.own])
    cell = key_codes[view.now] * len(view.table.actions) + view.action
    out = (view.reward * len(view.table.endings) + view.done) * max(len(nexts), 1) + next_codes[
        view.next
    ]
    return cell, out


def cell_blames(
    view: View,
    kept: Sequence[str],
    operator: str,
    seed: Sequence[int],
    *,
    permutations: int = 1000,
    draws: int = 5,
) -> dict[str, Any]:
    """Blames for the cells of ``kept`` with two outcomes among the rows of ``view``.

    Returns the direct and joint blames with their support, the number of profiles that
    agree in every lifted variable and differ in outcome, the tests of every variable outside
    ``kept`` (G, strength and p-values, on the rows of the conflicting cells) and the
    variable the test would pick.
    """
    free = [c for c in view.columns if c not in kept]
    cell, out = cell_codes(view, kept)
    profile_codes, profiles = view.project(free)
    profile = profile_codes[view.now]
    result: dict[str, Any] = {
        "direct": [], "joint": [], "mixed_profiles": 0, "tests": [], "picked": None,
        "conflicting_cells": 0,
    }  # fmt: skip
    if len(cell) == 0:
        return result
    pairs = np.unique(np.stack([cell, out]), axis=1)
    cells, counts = np.unique(pairs[0], return_counts=True)
    conflicting = cells[counts > 1]
    result["conflicting_cells"] = len(conflicting)
    if len(conflicting) == 0:
        return result
    keep = np.isin(cell, conflicting)
    kept_rows = np.flatnonzero(keep)
    triples = np.unique(np.stack([cell[keep], profile[keep], out[keep]]), axis=1)
    _, per_profile = np.unique(triples[:2], axis=1, return_counts=True)
    result["mixed_profiles"] = int((per_profile > 1).sum())
    quads, first = np.unique(
        np.stack([cell[keep], profile[keep], out[keep], view.trajectory[keep]]),
        axis=1,
        return_index=True,
    )
    order = np.argsort(first, kind="stable")
    profiled: dict[int, dict[tuple[Hashable, ...], dict[Hashable, list[_Row]]]] = {}
    for (c, p, o, t), at in zip(quads.T[order].tolist(), first[order].tolist(), strict=True):
        rows = profiled.setdefault(c, {}).setdefault(profiles[p], {})
        rows.setdefault(o, []).append(_Row(t, view.code(int(kept_rows[at]))))
    for blame in _exact("cell", free, list(profiled.values())):  # type: ignore[arg-type]
        record = {
            "variables": list(blame.columns), "support": blame.support, "cells": blame.conflicts,
            "examples": [
                describe(view.table.examples[row.code], operator)  # type: ignore[attr-defined]
                for row in (blame.row_a, blame.row_b)
            ],
        }  # fmt: skip
        result["direct" if blame.kind == BLAMED else "joint"].append(record)
    # The tests: reported with every blame; they pick a variable only when no direct blame
    # has support two.
    rng = np.random.default_rng([abs(int(s)) for s in seed])
    g, y = cell[keep].tolist(), out[keep].tolist()
    t = view.trajectory[keep].tolist()
    for variable in free:
        codes, _ = view.project([variable])
        m = codes[view.now][keep].tolist()
        p_values = [
            permutation_test(g, t, m, y, rng, permutations=permutations, thin=False)
            for _ in range(draws)
        ]
        statistic = 0.0
        if any(p is not None for p in p_values):
            _, gc = np.unique(g, return_inverse=True)
            _, mc = np.unique(m, return_inverse=True)
            _, yc = np.unique(y, return_inverse=True)
            statistic = g_statistic(gc, mc, yc)
        result["tests"].append(
            {
                "variable": variable, "p_values": p_values, "G": statistic,
                "strength": statistic / (2 * len(view)), "result": _label(p_values),
                "rows_tested": int(keep.sum()),
            }
        )  # fmt: skip
    rejecting = [x for x in result["tests"] if x["result"] == REJECTS]
    if rejecting:
        result["picked"] = max(rejecting, key=lambda x: (x["strength"], x["variable"]))["variable"]
    return result


def run_loop(
    table: CodedRows,
    arrays: dict[str, np.ndarray],
    rows: np.ndarray,
    start: Sequence[str],
    addable: Sequence[str],
    operator: str,
    seed: Sequence[int],
    *,
    every: int = 1000,
    permutations: int = 1000,
    draws: int = 5,
) -> dict[str, Any]:
    """Run the loop on the selected rows of a log (see the module text).

    ``addable`` are the variables the loop works with: the cells are compared on them and
    only they can be added. Returns the additions in order, what was left unexplained, and
    the conflicts under the final set over the whole log.
    """
    kept = list(start)
    columns = [c for c in table.columns if c in addable]
    whole = View(table, arrays, rows, columns)
    last = int(arrays["step"].max()) + 1 if len(arrays["step"]) else 0
    end = ceil(last / every) * every
    n = every
    additions: list[dict[str, Any]] = []
    unexplained: list[dict[str, Any]] = []
    first_conflict: int | None = None
    while True:
        conflicts = cell_conflicts(whole, kept, operator)["conflicts"]
        supported = sorted(
            c["first_support_two"] for c in conflicts.values() if c["first_support_two"] is not None
        )
        if not additions and not unexplained and supported:
            first_conflict = supported[0]
        if not supported:
            break
        # The first check, not before the current one, at which a supported conflict is seen.
        n = max(n, ceil((supported[0] + 1) / every) * every)
        if n > end:
            break
        prefix = View(table, arrays, rows & (arrays["step"] < n), columns)
        blames = cell_blames(
            prefix, kept, operator, [*seed, len(additions), n],
            permutations=permutations, draws=draws,
        )  # fmt: skip
        direct = [b for b in blames["direct"] if b["support"] >= 2]
        tests = [
            {k: x[k] for k in ("variable", "p_values", "G", "result", "rows_tested")}
            for x in blames["tests"]
        ]
        if direct:
            chosen = max(
                direct, key=lambda b: (b["support"], [-ord(ch) for ch in b["variables"][0]])
            )
            how, variable, backing = DIRECT, chosen["variables"][0], chosen["support"]
        elif blames["picked"] is not None and (blames["direct"] or blames["joint"]):
            how, variable, backing = TESTED, blames["picked"], None
        else:
            # Nothing to add at this check: say why, and go on feeding.
            only_mixed = not blames["direct"] and not blames["joint"]
            unexplained.append(
                {
                    "step": n, "verdict": NOT_LISTED if only_mixed else NOT_EXPLAINED,
                    "mixed_profiles": blames["mixed_profiles"],
                    "joint": [b["variables"] for b in blames["joint"]],
                    "seen_once": [b["variables"] for b in blames["direct"]], "tests": tests,
                }
            )  # fmt: skip
            if only_mixed and blames["mixed_profiles"]:
                break
            n += every
            continue
        kept.append(variable)
        additions.append(
            {
                "step": n, "variable": variable, "how": how, "support": backing,
                "cells_with_support_two": sum(s < n for s in supported),
                "direct_blames": [(b["variables"][0], b["support"]) for b in blames["direct"]],
                "joint_blames": [(b["variables"], b["support"]) for b in blames["joint"]],
                "mixed_profiles": blames["mixed_profiles"], "kept_after": list(kept),
                "tests": tests,
                "examples": next(
                    (b["examples"] for b in blames["direct"] if b["variables"] == [variable]), []
                ),
            }
        )  # fmt: skip
    final = cell_conflicts(whole, kept, operator)["conflicts"]
    return {
        "start": list(start), "final": list(kept), "first_conflict_support_two": first_conflict,
        "additions": additions, "unexplained": unexplained,
        "conflicts_left": len(final),
        "conflicts_left_support_two": sum(c["support"] >= 2 for c in final.values()),
        "rows": len(whole),
    }  # fmt: skip
