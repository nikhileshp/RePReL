"""Ranking of candidate DBNs by a penalised likelihood: the ranking of stochastic logs.

Conflicts, which the other rankings count, are everywhere in a log whose (state, action)
have several outcomes, so ``scoring="likelihood"`` scores a candidate as a model of the log
instead. Every candidate is scored on the same targets: the reward, the ending and the next
value of every own variable of the rows, each given the candidate's state parents of that
target and the action. A target's maximum-likelihood conditional table gives the
log-likelihood ``-N * H(T' | Pa, a)`` (plug-in, natural log); the penalty is BIC's,
``k / 2 * ln N`` with ``k = (observed (Pa, a) cells) * (distinct outcomes of T' - 1)``. The
score is the sum over targets of log-likelihood minus penalty: a parent that does not
improve the fit by more than its extra cells cost lowers it.

Candidates are ordered by score (higher first), then fewest kept variables after
unrolling, then fewest edges; a remaining tie keeps the order the candidates came in.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import log

from reprel.abstraction.dbn import DBN
from reprel.abstraction.nodes import REWARD, TERMINATED
from reprel.legacy.data_driven.coded_check import View

from .epsilon import _distinct, _entropy_given, _given_parents, _outcome
from .ledger import Ranked
from .model import edge_count, state_parents
from .unroll import unroll


@dataclass(frozen=True)
class TargetFit:
    """One target's part of the score."""

    target: str
    log_likelihood: float
    parameters: int

    def penalised(self, rows: int) -> float:
        """Log-likelihood minus the BIC penalty."""
        return self.log_likelihood - self.parameters / 2 * log(rows) if rows else 0.0


@dataclass(frozen=True)
class LikelihoodScore:
    """The penalised likelihood of one candidate on one log, and its parts."""

    rows: int
    fits: tuple[TargetFit, ...]
    kept: int
    edges: int

    @property
    def total(self) -> float:
        """Sum over targets of log-likelihood minus penalty (higher is better)."""
        return sum(f.penalised(self.rows) for f in self.fits)

    def key(self) -> tuple[float, int, int]:
        """The ranking key (lower first): minus the score, kept variables, edges."""
        return (-self.total, self.kept, self.edges)


def scored_targets(view: View) -> tuple[str, ...]:
    """The targets every candidate is scored on: reward, ending, own next values."""
    return (REWARD, TERMINATED, *view.own)


def likelihood_score(view: View, dbn: DBN) -> LikelihoodScore:
    """The penalised likelihood of ``dbn`` on the rows of ``view``."""
    n = len(view)
    fits: list[TargetFit] = []
    for target in scored_targets(view) if n else ():
        wanted = state_parents(dbn, target)
        given = _given_parents(view, [c for c in view.columns if c in wanted])
        out = _outcome(view, target)
        log_likelihood = -n * _entropy_given(out, given)
        parameters = _distinct(given) * (_distinct(out) - 1)
        fits.append(TargetFit(target, log_likelihood, parameters))
    return LikelihoodScore(n, tuple(fits), len(unroll(dbn)), edge_count(dbn))


def order_by_likelihood(scores: Sequence[LikelihoodScore]) -> list[Ranked]:
    """Candidates best first, by :meth:`LikelihoodScore.key`; ties keep the order given."""
    placed = [Ranked(i, 0, s.kept, s.edges, s) for i, s in enumerate(scores)]
    return sorted(placed, key=lambda r: (*r.score.key(), r.index))
