"""Evaluate a DBN against logged rows of a deterministic domain. No statistical test.

Three things are computed from a :class:`~reprel.legacy.data_driven.coded_check.View` of coded
rows, all returned as typed records:

``model_test``: the *abstract state* of a row is the values of the variables the DBN keeps
after unrolling. A *conflict* is an (abstract state, action) whose rows disagree on one
target: the reward, the ending, or the next value of one kept variable.

``edge_check``: the same comparison per target with the target's own DBN parents in place
of the whole abstract state. It finds a missing edge that the abstract state hides, a kept
variable without parents, and an edge the log gives no reason for.

``rank``: the earlier ranking of candidate DBNs, by what the model test found (kept for
runs with ``scoring="groups"``; the ranking now used is in :mod:`reprel.legacy.dynabs.score`).

How a conflict is explained (valid only when the domain is deterministic). Two rules exist;
both are described at :class:`Conflict`. The pair-level rule (``full_state``) looks at every
pair of rows of a group with different outcomes and compares the two over the full ground
state: a pair that differs in exactly one variable, which is in scope, proves that variable
is needed. The earlier rule compares rows over the variables in scope only; it is kept so
that the frozen loop of the earlier experiments can be reproduced.

*Support* is the number of independent pairs of trajectories behind a piece of evidence:
each pair takes one trajectory from each side, the two differ, and no trajectory is used
twice.

The single-difference search and the support count are the code of the earlier
experiments (``mixed._exact`` and ``mixed.support``), reached through the public functions
of this module. ``label`` gives the same access to the label of repeated test draws; it is
here for reports and is used in no decision.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence

import numpy as np

from reprel.abstraction.dbn import DBN
from reprel.abstraction.nodes import REWARD, TERMINATED
from reprel.legacy.data_driven.coded_check import View

from .compare import (
    _compare,
    _groups,
    _row_target,
    _two_outcomes,
    group_pairs,
    label,
    outcome_support,
    pair_support,
    single_difference,
)
from .ledger import (
    ANY_TARGET,
    EXPLAINED,
    GROUP_STATUSES,
    HIDDEN,
    JOINT,
    JOINT_SEARCH,
    MISSING,
    NO_PARENTS,
    OPEN_HIDDEN,
    OPEN_TIE,
    PAIR_KINDS,
    PROVEN,
    RESOLVED,
    SINGLE,
    STATUSES,
    TIE,
    UNEXPLAINED,
    UNFIXABLE,
    UNSUPPORTED,
    Conflict,
    EdgeEntry,
    EdgeReport,
    Evidence,
    Ledger,
    PairCounts,
    Ranked,
    RowRef,
    Sides,
)
from .model import edge_count, state_parents
from .unroll import unroll

# Everything public of the three modules is reached through this one.
__all__ = [
    "Conflict",
    "EXPLAINED",
    "EdgeEntry",
    "EdgeReport",
    "Evidence",
    "GROUP_STATUSES",
    "HIDDEN",
    "JOINT",
    "JOINT_SEARCH",
    "Ledger",
    "MISSING",
    "NO_PARENTS",
    "ANY_TARGET",
    "OPEN_HIDDEN",
    "OPEN_TIE",
    "group_pairs",
    "PAIR_KINDS",
    "PROVEN",
    "PairCounts",
    "RESOLVED",
    "Ranked",
    "RowRef",
    "SINGLE",
    "STATUSES",
    "Sides",
    "TIE",
    "UNEXPLAINED",
    "UNFIXABLE",
    "UNSUPPORTED",
    "edge_check",
    "first_supported_step",
    "label",
    "model_test",
    "outcome_support",
    "pair_support",
    "rank",
    "single_difference",
]


# ------------------------------------------------------------------ model test
def _kept(view: View, dbn: DBN) -> tuple[list[str], list[str], list[str]]:
    """(kept variables of the rows, those whose next value is compared, those not compared)."""
    unrolled = unroll(dbn)
    kept = [c for c in view.columns if c in unrolled]
    compared = [c for c in kept if c in view.own]
    missing = sorted(unrolled - set(view.columns))
    return kept, compared, [*(c for c in kept if c not in compared), *missing]


def model_test(
    view: View, dbn: DBN, operator: str = "", full_state: bool = False, limit: int = JOINT_SEARCH
) -> Ledger:
    """The model test of ``dbn`` on the rows of ``view`` (see the module text).

    Every kept variable's next value is compared; a kept variable that cannot be compared
    is listed in ``not_compared``. ``full_state`` selects the pair-level rule, which
    compares rows over the full ground state (see ``Conflict``); ``limit`` is the number of
    rows per outcome it searches for tie sets.
    """
    operator = operator or dbn.nodes.operator
    kept, compared, not_compared = _kept(view, dbn)
    targets = (REWARD, TERMINATED, *compared)
    began = time.perf_counter()
    conflicts: list[Conflict] = []
    evidence: list[Evidence] = []
    cells = 0
    for target in targets:
        found = _compare(view, operator, kept, target, full_state, limit)
        cells = found.groups
        conflicts += found.conflicts
        evidence += found.evidence
    joint = group_pairs(view, operator, kept, targets, limit) if full_state else ()
    compared_pairs = sum(
        sum(dataclasses.astuple(c.pair_counts)) for c in conflicts if c.pair_counts
    )
    return Ledger(
        operator, tuple(kept), targets, len(view), cells, tuple(conflicts), tuple(evidence),
        tuple(not_compared), full_state, joint, compared_pairs,
        round(time.perf_counter() - began, 3),
    )  # fmt: skip


def first_supported_step(view: View, dbn: DBN, min_support: int) -> tuple[int | None, np.ndarray]:
    """When the model test of ``dbn`` first has a conflict with ``min_support``.

    Returns the step of the row at which some (abstract state, action, target) first had
    two outcomes with that support (``None`` if never), and a boolean array over the rows
    of the view: the row lies in an (abstract state, action) with two outcomes of some
    target. Only those rows can change what the model test finds.
    """
    kept, compared, _ = _kept(view, dbn)
    inside = np.zeros(len(view), dtype=bool)
    best: int | None = None
    if len(view) == 0:
        return best, inside
    group, _ = _groups(view, kept)
    for target in (REWARD, TERMINATED, *compared):
        out, _ = view.outcome(_row_target(target))
        conflicting, _ = _two_outcomes(group, out)
        if len(conflicting) == 0:
            continue
        here = np.isin(group, conflicting)
        inside |= here
        # Trajectories per outcome of every conflicting group, filled in the order of the
        # rows; a group is done once it reached the support.
        sides: dict[int, dict[int, set[int]]] = {}
        done: set[int] = set()
        rows = np.flatnonzero(here)
        for row, g, o, t in zip(
            rows.tolist(), group[rows].tolist(), out[rows].tolist(),
            view.trajectory[rows].tolist(), strict=True,
        ):  # fmt: skip
            if g in done:
                continue
            of_group = sides.setdefault(g, {})
            new = o not in of_group or t not in of_group[o]
            of_group.setdefault(o, set()).add(t)
            if new and len(of_group) > 1:
                if outcome_support(list(of_group.values())) >= min_support:
                    done.add(g)
                    step = int(view.step[row])
                    best = step if best is None else min(best, step)
    return best, inside


# ------------------------------------------------------------------ edge check
def _is_function(view: View, group_vars: Sequence[str], target: str) -> bool:
    """True when no group of (``group_vars``, action) has two values of ``target``."""
    group, _ = _groups(view, group_vars)
    out, _ = view.outcome(_row_target(target))
    return len(_two_outcomes(group, out)[0]) == 0


def _varied(view: View, group_vars: Sequence[str], variable: str) -> int:
    """Groups of (``group_vars``, action) in which ``variable`` takes two or more values."""
    group, _ = _groups(view, group_vars)
    codes, _ = view.project([variable])
    return len(_two_outcomes(group, codes[view.now])[0])


def edge_check(
    view: View, dbn: DBN, operator: str = "", full_state: bool = False, limit: int = JOINT_SEARCH
) -> EdgeReport:
    """The edge check of ``dbn`` on the rows of ``view`` (see the module text).

    One comparison per target: the reward, the ending and every kept variable that can be
    compared, each grouped by its own variable parents and the action. The action is part
    of every group; edges from the action are not checked.
    """
    operator = operator or dbn.nodes.operator
    _, compared, _ = _kept(view, dbn)
    entries: list[EdgeEntry] = []
    conflicts: list[Conflict] = []
    # What a missing edge named by one variable is called under each rule.
    proven = PROVEN if full_state else EXPLAINED
    if len(view) == 0:
        return EdgeReport(operator, (), ())
    for target in (REWARD, TERMINATED, *compared):
        wanted = state_parents(dbn, target)
        parents = tuple(c for c in view.columns if c in wanted)
        found = _compare(view, operator, parents, target, full_state, limit)
        conflicts += found.conflicts
        if not parents and target not in (REWARD, TERMINATED):
            # A kept variable nothing points at: it is a target all the same, so that the
            # closure stays complete. Its missing parents are found just below.
            entries.append(EdgeEntry(target, (), NO_PARENTS, target, (), None, 0, found.groups))
        for item in found.evidence:
            single = item.kind == SINGLE
            entries.append(
                EdgeEntry(
                    target, parents, MISSING, item.variables[0] if single else None,
                    item.variables, proven if single else TIE, item.support, found.groups,
                )
            )  # fmt: skip
        unexplained = [c for c in found.conflicts if c.status in (UNEXPLAINED, UNFIXABLE)]
        if unexplained:
            entries.append(
                EdgeEntry(
                    target, parents, MISSING, None, (),
                    UNFIXABLE if full_state else UNEXPLAINED,
                    max(c.support for c in unexplained), found.groups,
                )
            )  # fmt: skip
        for parent in parents:
            rest = [p for p in parents if p != parent]
            if _is_function(view, rest, target):
                entries.append(
                    EdgeEntry(
                        target, parents, UNSUPPORTED, parent, (), None, 0, found.groups,
                        _varied(view, rest, parent),
                    )
                )  # fmt: skip
    return EdgeReport(operator, tuple(entries), tuple(conflicts))


# ------------------------------------------------------------------ rank
def rank(
    candidates: Sequence[DBN], ledgers: Sequence[Ledger], min_support: int = 1
) -> list[Ranked]:
    """Order candidate DBNs, best first. No weights.

    Order: fewest groups with ``min_support`` that are open or unfixable in scope,
    then fewest kept variables after unrolling, then fewest edges; a remaining tie keeps
    the order the candidates came in.
    """
    placed = [
        Ranked(i, ledger.open(min_support), len(unroll(dbn)), edge_count(dbn))
        for i, (dbn, ledger) in enumerate(zip(candidates, ledgers, strict=True))
    ]
    return sorted(placed, key=lambda r: (r.unresolved, r.kept, r.edges, r.index))
