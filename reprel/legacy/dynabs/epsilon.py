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

**Stochastic logs (stage 2, ``refinement="stochastic"``).** With ``corrected=True`` every
quantity is Miller-Madow bias-corrected. The plug-in CMI of a variable that carries no
information is positive on a finite log whose outcomes are random, roughly
``(|X| - 1)(|T'| - 1) / 2N`` per conditioning cell; the correction subtracts that estimate:

- ``H(T' | G)`` gains ``(m_TG - m_G) / 2N``,
- ``CMI(X ; T' | Z)`` gains ``(m_XZ + m_TZ - m_Z - m_XTZ) / 2N``,

where ``m_.`` is the number of distinct observed cells of those codes. A corrected value
can be slightly negative. When T' is a function of Z in the log the CMI correction is exactly
zero, and when T' is a function of (X, Z) it is not negative, so at ``epsilon = 0`` on a
log with one outcome per (state, action) a corrected CMI is positive exactly when the plug-in
one is: the additions are those of the epsilon rules.

The removal residual changes too: ``H(T' | Pa, a) <= epsilon`` never holds where the outcome
is random, so the stochastic residual is ``H(T' | Pa, a) - H(T' | every variable, the
out-of-scope part, a)``, both corrected: what the other variables would add about T'
beyond the parents (the corrected CMI of all of them given Pa). Randomness that no variable
explains no longer blocks a removal.

No confidence bound or test is made: the bias correction and ``epsilon`` take that place.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from reprel.abstraction.dbn import DBN
from reprel.abstraction.nodes import REWARD, TERMINATED
from reprel.legacy.data_driven.coded_check import View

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


def _distinct(*codes: np.ndarray) -> int:
    """Number of distinct observed tuples of the given per-row codes (cells of a table)."""
    return int(_joint(*codes).max()) + 1


def _entropy_given(target: np.ndarray, given: np.ndarray, *, corrected: bool = False) -> float:
    """H(target | given) in nats: sum over cells of n_gt / N * log(n_g / n_gt).

    With ``corrected`` the Miller-Madow correction ``(m_tg - m_g) / 2N`` is added.
    """
    n = len(target)
    if n == 0:
        return 0.0
    n_gt, rows = _cells(given, target)
    n_g = np.bincount(_joint(given)).astype(float)[_joint(given)[rows]]
    value = float((n_gt / n * np.log(n_g / n_gt)).sum())
    if corrected:
        value += (len(n_gt) - _distinct(given)) / (2 * n)
    return value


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


def cmi_corrected(x: np.ndarray, target: np.ndarray, given: np.ndarray) -> float:
    """Miller-Madow corrected CMI(x ; target | given) in nats (see the module description).

    The plug-in value plus ``(m_xz + m_tz - m_z - m_xtz) / 2N``. May be slightly negative;
    values within rounding of zero are returned as exactly zero.
    """
    n = len(target)
    if n == 0:
        return 0.0
    m_xz, m_tz = _distinct(given, x), _distinct(given, target)
    bias = m_xz + m_tz - _distinct(given) - _distinct(given, x, target)
    value = cmi(x, target, given) + bias / (2 * n)
    return value if abs(value) > ROUNDING else 0.0


def _cmi(x: np.ndarray, target: np.ndarray, given: np.ndarray, corrected: bool) -> float:
    """The plug-in or the corrected CMI."""
    return cmi_corrected(x, target, given) if corrected else cmi(x, target, given)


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


def single_cmi(view: View, variable: str, target: str, *, corrected: bool = False) -> float:
    """CMI(X ; T' | every other variable, the out-of-scope part, action)."""
    return _cmi(
        _column(view, variable), _outcome(view, target), _everything_but(view, variable), corrected
    )


def additions(
    view: View, dbn: DBN, epsilon: float, outside_kept_only: bool, *, corrected: bool = False
) -> list[Influence]:
    """Every (X, T) with X not a parent of T and a single CMI above ``epsilon``.

    With ``outside_kept_only`` (the edge check off) X ranges over the variables outside the
    kept set only, as the model test alone would see them. ``corrected``: see the module
    description.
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
            value = single_cmi(view, x, target, corrected=corrected)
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


def _everything(view: View) -> np.ndarray:
    """Per-row code of every variable, the out-of-scope part and the action."""
    parts = [view.action]
    if view.columns:
        codes, _ = view.project(list(view.columns))
        parts.append(codes[view.now])
    if isinstance(view, GroundView):
        parts.append(view.hidden)
    return _joint(*parts)


def removal_tests(view: View, dbn: DBN, *, corrected: bool = False) -> list[RemovalTest]:
    """The removal quantities of every state parent of every compared target, in the order
    of the targets and then of the view's columns.

    With ``corrected`` the quantities are Miller-Madow corrected and the residual is what
    every variable would add beyond the parents (see the module description).
    """
    found: list[RemovalTest] = []
    if len(view) == 0:
        return found
    for target in targets_of(view, dbn):
        wanted = state_parents(dbn, target)
        parents = [c for c in view.columns if c in wanted]
        if not parents:
            continue
        out = _outcome(view, target)
        residual = _entropy_given(out, _given_parents(view, parents), corrected=corrected)
        if corrected:
            residual -= _entropy_given(out, _everything(view), corrected=True)
        residual = residual if abs(residual) > ROUNDING else 0.0
        for x in parents:
            rest = [p for p in parents if p != x]
            value = _cmi(_column(view, x), out, _given_parents(view, rest), corrected)
            found.append(RemovalTest(x, target, value, residual))
    return found
