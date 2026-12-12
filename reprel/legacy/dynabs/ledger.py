"""Records of the evaluation: conflicts, ledgers, edge reports and their constants.

See :mod:`reprel.legacy.dynabs.evaluate` for what they mean and how they are computed.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

from reprel.legacy.data_driven.coded import Code

# Status of a conflict.
EXPLAINED, TIE, UNEXPLAINED = "explained", "tie", "unexplained"
# The pair-level rule (``full_state``). Kinds of a pair of rows with different outcomes,
# compared over the full ground state:
PROVEN, HIDDEN = "proven", "hidden"
PAIR_KINDS = (PROVEN, TIE, HIDDEN, UNEXPLAINED)
# Status of a group under the pair-level rule (for reports only).
UNFIXABLE, RESOLVED = "unfixable in scope", "resolved"
OPEN_TIE, OPEN_HIDDEN = "open (tie)", "open (hidden)"
GROUP_STATUSES = (UNFIXABLE, OPEN_TIE, OPEN_HIDDEN, RESOLVED)
# Stands for the target of a group-level record: a pair counts when any target differs.
ANY_TARGET = "any target"
# Status of a group under the earlier rule, which compares rows in scope only.
STATUSES = (EXPLAINED, TIE, UNEXPLAINED)
# Kind of evidence: one variable alone separates two outcomes, or only several together.
SINGLE, JOINT = "single", "joint"
# Rows per outcome searched for tie sets when nothing else is said (the settings' default).
JOINT_SEARCH = 300
# Kind of an entry of the edge report.
MISSING, NO_PARENTS, UNSUPPORTED = "missing", "no_parents", "unsupported"
# Two sets of trajectories: the rows on the two sides of one piece of evidence.
Sides = tuple[set[int], set[int]]


# ------------------------------------------------------------------ records
@dataclass(frozen=True)
class RowRef:
    """A logged row inside the single-difference search: its trajectory and its code."""

    trajectory_id: int
    code: Code
    hidden: int = -1


@dataclass(frozen=True)
class PairCounts:
    """Pairs of one group and target, per kind (see :class:`Conflict`)."""

    proven: int = 0
    tie: int = 0
    hidden: int = 0
    unexplained: int = 0


@dataclass(frozen=True)
class Conflict:
    """One group of rows that disagree on one target.

    Attributes:
        operator: The lifted operator.
        abstract_key: Values of the grouping variables, in the order of the owner's list
            (``Ledger.kept`` for the model test, the entry's parents for the edge check).
        action: The action of the group.
        target: ``reward``, ``terminated`` or the variable whose next value differs.
        ground_ids: (trajectory, step) of two logged rows with different outcomes.
        outcomes: The different values of the target seen in the group.
        support: Independent pairs of trajectories with different outcomes in the group.
        status: See below.
        candidates: Variables in scope the group names (see below).
        proven: Variables shown to be needed by one pair of rows of this group.
        pair_counts: Pair-level rule only: the pairs of the group per kind.
        constraints: Pair-level rule only: the tie constraints of the group. Each is a
            set of variables of which at least one is needed. Only the smallest sets are
            kept, and none that contains a proven variable (that one meets it).
        hidden: Pair-level rule only: the out-of-scope atoms in which the two rows of
            ``ground_ids`` differ, those of the first row and those of the second.

    **Pair-level rule** (``full_state``). A pair is two different (values in scope,
    out-of-scope part) of the group that were seen with different outcomes of the target;
    pairs with the same outcome are not evidence and are not counted. Each pair is compared
    over the full ground state:

    - ``proven``: exactly one variable differs, and it is in scope. It is needed, whatever
      the other pairs say;
    - ``tie``: two or more variables in scope differ and nothing outside the scope. At
      least one of them is needed;
    - ``hidden``: a variable in scope differs and so does the out-of-scope part. No
      conclusion;
    - ``unexplained``: nothing in scope differs. No variable in scope can repair the group.

    The status of the group, for reports only: ``unfixable in scope`` if it has an
    unexplained pair; otherwise ``resolved`` if its proven variables separate every pair
    (keeping them meets every tie constraint and ends the conflict); otherwise
    ``open (tie)`` if a tie pair is left that the proven variables do not separate, else
    ``open (hidden)`` (only hidden pairs are left). ``candidates`` equals ``proven``.

    Rows with the same full ground state and action are the same evidence under
    determinism, so they are compared once: ``distinct`` is the number of distinct
    (values in scope, out-of-scope part) of the group and ``rows`` the number of logged
    rows they stand for.

    **Earlier rule** (rows compared in scope only): ``explained`` when one variable alone
    separates two rows (``candidates`` lists every such variable), else ``tie`` with the
    variables of the closest pair, else ``unexplained``.
    """

    operator: str
    abstract_key: tuple[Hashable, ...]
    action: str
    target: str
    ground_ids: tuple[tuple[int, int], ...]
    outcomes: tuple[Hashable, ...]
    support: int
    status: str
    candidates: tuple[str, ...]
    proven: tuple[str, ...] = ()
    pair_counts: PairCounts | None = None
    constraints: tuple[tuple[str, ...], ...] = ()
    hidden: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    distinct: int = 0
    rows: int = 0

    @property
    def hidden_pairs(self) -> int:
        """Pairs of the hidden kind (0 under the earlier rule)."""
        return self.pair_counts.hidden if self.pair_counts else 0


@dataclass(frozen=True)
class Evidence:
    """Evidence for a missing edge into ``target``, pooled over all groups.

    ``kind`` is ``single`` (``variables`` has one name: that variable alone separates two
    outcomes) or ``joint`` (the variables only differ together). ``cells`` is the number of
    groups the evidence was seen in.
    """

    target: str
    variables: tuple[str, ...]
    kind: str
    support: int
    cells: int


@dataclass(frozen=True)
class Ledger:
    """Result of the model test of one DBN on one selection of rows.

    Attributes:
        kept: The variables of the abstract state, in the order of the rows' variables.
        targets: The targets that were compared.
        rows: Rows looked at.
        cells: Distinct (abstract state, action) among them.
        conflicts: One record per (abstract state, action, target) with two outcomes.
        evidence: Missing-edge evidence per target, pooled over the abstract states.
        not_compared: Kept variables whose next value was not compared (not a variable of
            the rows, or one the rows mark as not about the operator's own objects).
    """

    operator: str
    kept: tuple[str, ...]
    targets: tuple[str, ...]
    rows: int
    cells: int
    conflicts: tuple[Conflict, ...]
    evidence: tuple[Evidence, ...]
    not_compared: tuple[str, ...]
    pair_level: bool = False
    # Pair-level rule: one record per (abstract state, action) with two joint outcomes,
    # its target being ``any target``. A pair of rows is counted here once, however many
    # targets it differs in.
    joint: tuple[Conflict, ...] = ()
    # Pairs with different outcomes that were classified, summed over the targets.
    pairs_compared: int = 0
    # Time the model test took (not part of equality).
    seconds: float = field(default=0.0, compare=False)

    def supported(self, min_support: int) -> tuple[Conflict, ...]:
        """The conflicts with at least ``min_support``."""
        return tuple(c for c in self.conflicts if c.support >= min_support)

    def status_counts(self, min_support: int) -> dict[str, int]:
        """Conflicts with at least ``min_support`` per status (every status is listed)."""
        found = self.supported(min_support)
        names = GROUP_STATUSES if self.pair_level else STATUSES
        return {status: sum(c.status == status for c in found) for status in names}

    def pair_counts(self, min_support: int, per_target: bool = False) -> dict[str, int]:
        """Pairs of rows per kind over the groups with ``min_support`` (pair-level rule).

        Each pair of rows is counted once. With ``per_target`` a pair is counted once for
        every target it differs in.
        """
        source = self.supported(min_support) if per_target else self.joint_supported(min_support)
        found = [c.pair_counts for c in source if c.pair_counts]
        return {kind: sum(getattr(counts, kind) for counts in found) for kind in PAIR_KINDS}

    def joint_supported(self, min_support: int) -> tuple[Conflict, ...]:
        """The group-level records with at least ``min_support``."""
        return tuple(c for c in self.joint if c.support >= min_support)

    def group_counts(self, min_support: int) -> dict[str, int]:
        """Groups with ``min_support`` per status (pair-level rule; every status listed)."""
        found = self.joint_supported(min_support)
        return {status: sum(c.status == status for c in found) for status in GROUP_STATUSES}

    def groups(self, min_support: int, statuses: Sequence[str]) -> set[tuple[Any, str]]:
        """The (abstract state, action) groups with these statuses.

        Pair-level rule: the status of the group. Earlier rule: of any of its conflicts.
        """
        source = self.joint_supported if self.pair_level else self.supported
        return {(c.abstract_key, c.action) for c in source(min_support) if c.status in statuses}

    def open(self, min_support: int) -> int:
        """Groups that are not dealt with: open or unfixable in scope.

        Under the earlier rule: groups with a conflict that is not ``explained``.
        """
        waiting = (OPEN_TIE, OPEN_HIDDEN, UNFIXABLE) if self.pair_level else (TIE, UNEXPLAINED)
        return len(self.groups(min_support, waiting))

    def unresolved(self, min_support: int) -> int:
        """Number of conflicts with at least ``min_support``."""
        return len(self.supported(min_support))

    def with_status(self, status: str, min_support: int) -> tuple[Conflict, ...]:
        """The supported conflicts of one status."""
        return tuple(c for c in self.supported(min_support) if c.status == status)


@dataclass(frozen=True)
class EdgeEntry:
    """One finding of the edge check about one target and its parent set.

    Attributes:
        target: The target.
        parents: The target's variable parents in the DBN.
        kind: ``missing`` (rows agree on the parents and differ in the target),
            ``no_parents`` (a kept variable without a variable parent) or ``unsupported``
            (the target stays a function of the other parents when ``variable`` is dropped).
        variable: The variable of a missing edge found alone, or the parent of an
            unsupported edge, or the kept variable without parents.
        candidates: For ``missing``: the variables that could be the missing edge.
        status: For ``missing``: ``proven`` (``explained`` under the earlier rule), ``tie``,
            or ``unfixable in scope`` (``unexplained`` under the earlier rule).
        support: For ``missing``: independent pairs of trajectories behind it.
        coverage: Distinct (values of the parents, action) the rows cover.
        varied: For ``unsupported``: groups of (the other parents, action) in which the
            parent takes two or more values. With 0 the rows never compared two values of
            the parent, so they say nothing about the edge either way.
    """

    target: str
    parents: tuple[str, ...]
    kind: str
    variable: str | None
    candidates: tuple[str, ...]
    status: str | None
    support: int
    coverage: int
    varied: int = 0


@dataclass(frozen=True)
class EdgeReport:
    """Result of the edge check: its entries and the conflicts behind the missing ones."""

    operator: str
    entries: tuple[EdgeEntry, ...]
    conflicts: tuple[Conflict, ...]

    def of_kind(self, kind: str) -> tuple[EdgeEntry, ...]:
        """The entries of one kind."""
        return tuple(e for e in self.entries if e.kind == kind)


@dataclass(frozen=True)
class Ranked:
    """Place of one candidate.

    ``unresolved``, ``kept`` and ``edges`` are the three numbers of the earlier ranking
    (groups open or unfixable, kept variables, edges). ``score`` is set when the candidates
    were ordered by :func:`reprel.legacy.dynabs.score.order`; it is ``None`` under the earlier
    ranking.
    """

    index: int
    unresolved: int
    kept: int
    edges: int
    score: Any = None
