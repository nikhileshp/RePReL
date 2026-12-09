"""ε-refinement: the update's add and remove rules stated with one information quantity.

The quantity is the conditional mutual information between a variable X and a target's
outcome T', estimated by plug-in from the counts of one log (natural log, nats):

- **add** X -> T (X not yet a parent of T) when
  ``CMI(X ; T' | every other variable, the out-of-scope part, action) > epsilon``;
- **remove** X -> T when ``CMI(X ; T' | the other parents of T, action) <= epsilon`` and
  ``H(T' | the parents of T, action) <= epsilon``.

At ``epsilon = 0`` on a log in which one full state and action give one outcome (the loop
decides only on such logs) these are the rules of exact refinement: a positive CMI given
everything else is a pair of rows that differ in X alone and in outcome (a proven pair),
and the two removal conditions together say that the other parents determine T, since
``H(T' | Pa \\ X, a) = H(T' | Pa, a) + CMI(X ; T' | Pa \\ X, a)``.

Ties (variables that only change together) are not decided here: no single variable of a
tie has a positive CMI given the others, and the update keeps treating them as before.
Confidence bounds and stochastic logs are not handled here (stage 2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from reprel.abstraction.dbn import DBN
from reprel.abstraction.nodes import REWARD, TERMINATED
from reprel.data_driven.coded_check import View

from .compare import _row_target
from .model import state_parents
from .rows import GroundView
from .unroll import unroll

# Two plug-in values closer than this are equal (cells without a proven pair give exact
# zeros; this only absorbs rounding in cells with several outcomes).
ROUNDING = 1e-12


@dataclass(frozen=True)
class Influence:
    """One (variable, target) pair and the information quantity behind a decision."""

    variable: str
    target: str
    cmi: float


def _joint(*codes: np.ndarray) -> np.ndarray:
    """One code per distinct tuple of the given per-row codes."""
    if not codes:
        raise ValueError("at least one code array is needed")
    stacked = np.stack([np.asarray(c, dtype=np.int64) for c in codes])
    _, inverse = np.unique(stacked, axis=1, return_inverse=True)
    return np.asarray(inverse, dtype=np.int64).ravel()


def _cells(*codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per cell of the joint codes: its count, and the index of its first row."""
    cell = _joint(*codes)
    _, first, counts = np.unique(cell, return_index=True, return_counts=True)
    return counts.astype(float), first


def _entropy_given(target: np.ndarray, given: np.ndarray) -> float:
    """Plug-in H(target | given) in nats: sum over cells of n_gt / N * log(n_g / n_gt)."""
    n = len(target)
    if n == 0:
        return 0.0
    n_gt, rows = _cells(given, target)
    n_g = np.bincount(_joint(given)).astype(float)[_joint(given)[rows]]
    return float((n_gt / n * np.log(n_g / n_gt)).sum())


def cmi(x: np.ndarray, target: np.ndarray, given: np.ndarray) -> float:
    """Plug-in CMI(x ; target | given) in nats, from per-row codes.

    A sum over cells of ``n_zxt / N * log(n_zxt n_z / (n_zx n_zt))``: a cell in which every
    value of x has the same single outcome gives log 1, exactly zero.
    """
    n = len(target)
    if n == 0:
        return 0.0
    n_zxt, rows = _cells(given, x, target)
    z, zx, zt = _joint(given), _joint(given, x), _joint(given, target)
    n_z = np.bincount(z).astype(float)[z[rows]]
    n_zx = np.bincount(zx).astype(float)[zx[rows]]
    n_zt = np.bincount(zt).astype(float)[zt[rows]]
    value = float((n_zxt / n * np.log(n_zxt * n_z / (n_zx * n_zt))).sum())
    return value if value > ROUNDING else 0.0


def _column(view: View, variable: str) -> np.ndarray:
    """Per-row code of one variable's current value."""
    codes, _ = view.project([variable])
    return codes[view.now]


def _outcome(view: View, target: str) -> np.ndarray:
    """Per-row code of a target's outcome."""
    codes, _ = view.outcome(_row_target(target))
    return np.asarray(codes)


def _everything_but(view: View, variable: str) -> np.ndarray:
    """Per-row code of every other variable, the out-of-scope part and the action."""
    others = [c for c in view.columns if c != variable]
    parts = [view.action]
    if others:
        codes, _ = view.project(others)
        parts.append(codes[view.now])
    if isinstance(view, GroundView):
        parts.append(view.hidden)
    return _joint(*parts)


def _given_parents(view: View, parents: Sequence[str]) -> np.ndarray:
    """Per-row code of the given parents and the action."""
    if not parents:
        return np.asarray(view.action, dtype=np.int64)
    codes, _ = view.project(list(parents))
    return _joint(codes[view.now], view.action)


def targets_of(view: View, dbn: DBN) -> tuple[str, ...]:
    """The compared targets: reward, ending and the kept variables whose next value is in
    the rows (as the model test and the edge check have them)."""
    unrolled = unroll(dbn)
    kept = [c for c in view.columns if c in unrolled]
    return (REWARD, TERMINATED, *(c for c in kept if c in view.own))


def single_cmi(view: View, variable: str, target: str) -> float:
    """CMI(X ; T' | every other variable, the out-of-scope part, action)."""
    return cmi(_column(view, variable), _outcome(view, target), _everything_but(view, variable))


def additions(view: View, dbn: DBN, epsilon: float, outside_kept_only: bool) -> list[Influence]:
    """Every (X, T) with X not a parent of T and a single CMI above ``epsilon``.

    With ``outside_kept_only`` (the edge check off) X ranges over the variables outside the
    kept set only, as the model test alone would see them.
    """
    if len(view) == 0:
        return []
    unrolled = unroll(dbn)
    found: list[Influence] = []
    for target in targets_of(view, dbn):
        parents = state_parents(dbn, target)
        for x in view.columns:
            if x in parents or (outside_kept_only and x in unrolled):
                continue
            value = single_cmi(view, x, target)
            if value > epsilon:
                found.append(Influence(x, target, value))
    return found


@dataclass(frozen=True)
class RemovalTest:
    """The two quantities of the removal rule for one edge."""

    variable: str
    target: str
    cmi: float
    residual: float

    def passes(self, epsilon: float) -> bool:
        """Removal is allowed: X adds at most epsilon, and the parents explain T."""
        return self.cmi <= epsilon and self.residual <= epsilon


def removal_tests(view: View, dbn: DBN) -> list[RemovalTest]:
    """The removal quantities of every state parent of every compared target, in the order
    of the targets and then of the view's columns."""
    found: list[RemovalTest] = []
    if len(view) == 0:
        return found
    for target in targets_of(view, dbn):
        wanted = state_parents(dbn, target)
        parents = [c for c in view.columns if c in wanted]
        if not parents:
            continue
        out = _outcome(view, target)
        residual = _entropy_given(out, _given_parents(view, parents))
        residual = residual if residual > ROUNDING else 0.0
        for x in parents:
            rest = [p for p in parents if p != x]
            value = cmi(_column(view, x), out, _given_parents(view, rest))
            found.append(RemovalTest(x, target, value, residual))
    return found
