"""The score of a candidate DBN on the shared log of a round, and the order it gives.

Per operator, G is the set of distinct (ground state, action) of the shared log: the values
of every variable in scope, the out-of-scope part and the action. The same G is the
denominator for every candidate. Candidates are compared in this order; each criterion only
breaks ties of the one before. No weights.

1. **Abstraction share** (lower is better). G is grouped by (the candidate's abstract state,
   action). A group is *unresolved* if it holds a pair with different outcomes of the
   several-suspects kind (``tie``), the mixed kind (``hidden``) or the other-object kind
   (``unexplained``); see :class:`~reprel.legacy.dynabs.ledger.Conflict`. Two rows in one group
   agree on every kept variable, so the kept variables do not separate such a pair. The
   share is the pairs of G in unresolved groups over |G|.
2. **DBN share** (lower is better). The same per kept target (the reward, the ending, each
   compared kept variable's next value), with G grouped by (the target's parents in the
   candidate, action): a group is *open* if it holds a pair of those kinds on the target.
   The share is the union over targets of the pairs of G in open groups, over |G|.
3. Fewest kept variables after unrolling.
4. Fewest unsupported edges (entries ``unsupported`` of the edge check: the target stays a
   function of the other parents without the edge), then fewest edges.

A remaining tie keeps the order the candidates came in.

A pair of the single-suspect kind (``proven``) does not make a group unresolved: the update
adds its edge. The kind of a pair depends on the two ground states only, not on the
grouping, so a group split by one more variable or parent holds a subset of the pairs it
held: neither share can rise when a variable or a parent is added.

For comparison only, a score also has both shares counted over raw rows instead of distinct
pairs, and the number of unresolved groups under the earlier criterion
(``Ledger.open``).

Known limit: a mixed pair differs in a variable in scope and outside the scope. Keeping
that variable puts the two rows in different groups, also when the variable is not
needed and the other object is the cause. ``mixed_only`` counts, per kept variable v, the
groups of (the other kept variables, action) whose pairs with different outcomes are all
mixed (no single-suspect, several-suspects or other-object pair), and that keeping v leaves
with no unresolved group: groups that look resolved only this way.

Under the earlier rule (``full_state`` off) no pair has a kind; a group counts when its
conflict is ``tie`` or ``unexplained``, and ``mixed_only`` is 0.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from reprel.abstraction.dbn import DBN
from reprel.legacy.data_driven.coded_check import View

from .compare import _groups, group_pairs
from .ledger import (
    TIE,
    UNEXPLAINED,
    UNSUPPORTED,
    Conflict,
    EdgeReport,
    Ledger,
    Ranked,
)
from .model import edge_count, state_parents
from .rows import GroundView
from .unroll import unroll

# Groups named by (values of the grouping variables, action).
GroupKeys = set[tuple[tuple[Hashable, ...], str]]


@dataclass(frozen=True)
class Score:
    """The numbers one candidate is ranked by, and those kept for comparison.

    ``pairs`` is |G| and ``rows`` the logged rows; the ``*_pairs`` numbers count pairs of G
    and the ``*_rows`` numbers count rows. The shares are those counts over |G| (over the
    rows for the ``*_rows_share``); 0 when the log is empty.
    """

    pairs: int
    rows: int
    abstraction_pairs: int
    dbn_pairs: int
    abstraction_rows: int
    dbn_rows: int
    kept: int
    unsupported: int
    edges: int
    unresolved_groups: int
    mixed_only: int
    abstraction_share: float = 0.0
    dbn_share: float = 0.0
    abstraction_rows_share: float = 0.0
    dbn_rows_share: float = 0.0

    def key(self) -> tuple[Fraction, Fraction, int, int, int]:
        """The ranking key: exact shares, then kept variables, unsupported edges, edges."""
        g = self.pairs or 1
        return (
            Fraction(self.abstraction_pairs, g), Fraction(self.dbn_pairs, g),
            self.kept, self.unsupported, self.edges,
        )  # fmt: skip


def _bad(conflict: Conflict, pair_level: bool) -> bool:
    """True when the group holds a pair its grouping cannot separate (see the module)."""
    if not pair_level:
        return conflict.status in (TIE, UNEXPLAINED)
    counts = conflict.pair_counts
    return counts is not None and counts.tie + counts.hidden + counts.unexplained > 0


def _ground(view: View) -> np.ndarray:
    """Per row the index of its (ground state, action) among the distinct ones."""
    if len(view) == 0:
        return np.zeros(0, dtype=np.int64)
    codes, _ = view.project(list(view.columns))
    hidden = view.hidden if isinstance(view, GroundView) else np.zeros(len(view), np.int64)
    _, inverse = np.unique(
        np.stack([codes[view.now], hidden, view.action]), axis=1, return_inverse=True
    )
    return np.asarray(inverse).ravel()


def _rows_in(view: View, group_vars: Sequence[str], keys: GroupKeys) -> np.ndarray:
    """Boolean per row: its (values of ``group_vars``, action) is one of ``keys``."""
    if not keys:
        return np.zeros(len(view), dtype=bool)
    group, values = _groups(view, group_vars)
    actions = view.table.actions
    n = len(actions)
    wanted = [g for g in np.unique(group).tolist() if (values[g // n], actions[g % n]) in keys]
    return np.isin(group, wanted)


def _mixed_only(view: View, ledger: Ledger, min_support: int, limit: int) -> int:
    """Groups that look resolved only through a mixed pair (see the module text)."""
    if not ledger.pair_level or not isinstance(view, GroundView) or len(view) == 0:
        return 0
    kept = list(ledger.kept)
    bad_fine = {
        (c.abstract_key, c.action) for c in ledger.joint_supported(min_support) if _bad(c, True)
    }
    found = 0
    for at, variable in enumerate(kept):
        rest = kept[:at] + kept[at + 1 :]
        # The fine groups that are still unresolved, seen as groups without ``variable``.
        still = {(key[:at] + key[at + 1 :], action) for key, action in bad_fine}
        for c in group_pairs(view, ledger.operator, rest, ledger.targets, limit):
            counts = c.pair_counts
            if c.support < min_support or counts is None:
                continue
            only_mixed = counts.hidden > 0 and counts.tie + counts.unexplained + counts.proven == 0
            if only_mixed and variable not in c.proven and (c.abstract_key, c.action) not in still:
                found += 1
    return found


def score(
    view: View,
    dbn: DBN,
    ledger: Ledger,
    report: EdgeReport,
    min_support: int = 1,
    limit: int = 300,
) -> Score:
    """The score of ``dbn`` on the rows of ``view``.

    ``ledger`` and ``report`` are the model test and the edge check of ``dbn`` on the same
    rows; only groups with at least ``min_support`` count. ``limit`` is the tie-set search
    of the pair-level rule (used for ``mixed_only``).
    """
    pair_level = ledger.pair_level
    ground = _ground(view)
    n_pairs = int(ground.max()) + 1 if len(ground) else 0
    unresolved = {
        (c.abstract_key, c.action)
        for c in (ledger.joint_supported if pair_level else ledger.supported)(min_support)
        if _bad(c, pair_level)
    }
    abstraction = _rows_in(view, ledger.kept, unresolved)
    opened = np.zeros(len(view), dtype=bool)
    per_target: dict[str, GroupKeys] = {}
    for c in report.conflicts:
        if c.support >= min_support and _bad(c, pair_level):
            per_target.setdefault(c.target, set()).add((c.abstract_key, c.action))
    for target, keys in per_target.items():
        wanted = state_parents(dbn, target)
        parents = [c for c in view.columns if c in wanted]
        opened |= _rows_in(view, parents, keys)

    def distinct(mask: np.ndarray) -> int:
        return len(np.unique(ground[mask]))

    a_pairs, d_pairs = distinct(abstraction), distinct(opened)
    a_rows, d_rows = int(abstraction.sum()), int(opened.sum())
    n_rows = len(view)
    return Score(
        n_pairs, n_rows, a_pairs, d_pairs, a_rows, d_rows,
        len(unroll(dbn)), len(report.of_kind(UNSUPPORTED)), edge_count(dbn),
        ledger.open(min_support), _mixed_only(view, ledger, min_support, limit),
        a_pairs / n_pairs if n_pairs else 0.0, d_pairs / n_pairs if n_pairs else 0.0,
        a_rows / n_rows if n_rows else 0.0, d_rows / n_rows if n_rows else 0.0,
    )  # fmt: skip


def order(scores: Sequence[Score]) -> list[Ranked]:
    """Candidates best first, by :meth:`Score.key`; ties keep the order given."""
    placed = [Ranked(i, s.unresolved_groups, s.kept, s.edges, s) for i, s in enumerate(scores)]
    return sorted(placed, key=lambda r: (*r.score.key(), r.index))
