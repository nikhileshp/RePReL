"""From a model-irrelevant graph to a fixed-size state: when may a kept column be dropped.

The test (Li, Walsh and Littman 2006 hierarchy, model ⊂ Q* ⊂ a*): on the kept columns the
operator's data define a deterministic abstract model, so value iteration gives Q* on the
visited abstract states. Dropping a column merges the states that differ only in it; the
drop is a*-irrelevant when every merged group has a common optimal action, i.e. the
reduced state still picks an optimal action everywhere.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from reprel.abstraction.nodes import ACTION, REWARD, TERMINATED

from .table import CONTINUES, PooledTable


@dataclass
class AbstractModel:
    """Deterministic abstract model of one operator on the kept columns."""

    kept: list[str]
    states: np.ndarray  # row -> abstract state id (kept values now)
    step: dict[tuple[int, int], tuple[float, bool, int]]  # (s, a) -> (r, done, s')
    conflicts: int  # (s, a) pairs seen with more than one outcome
    key: dict[int, tuple[int, ...]]  # abstract state id -> kept codes


def abstract_model(table: PooledTable, kept: Sequence[str]) -> AbstractModel:
    """The (s, a) -> (r, done, s') table of the kept columns (first outcome wins)."""
    kept = sorted(kept)
    now = np.stack([table.now(k) for k in kept], axis=1)
    nxt = np.stack([table.target(k) for k in kept], axis=1)
    ids: dict[tuple[int, ...], int] = {}
    s = np.array([ids.setdefault(tuple(r), len(ids)) for r in now.tolist()])
    s2 = np.array([ids.setdefault(tuple(r), len(ids)) for r in nxt.tolist()])
    rewards = table._coders[REWARD].values()
    outcomes = table._coders[TERMINATED].values()
    r = [float(rewards[c]) for c in table.target(REWARD)]
    done = [outcomes[c] != CONTINUES for c in table.target(TERMINATED)]
    a = table.now(ACTION)
    step: dict[tuple[int, int], tuple[float, bool, int]] = {}
    seen: dict[tuple[int, int], set] = defaultdict(set)
    for i in range(len(s)):
        out = (r[i], done[i], int(s2[i]))
        seen[(int(s[i]), int(a[i]))].add(out)
        step.setdefault((int(s[i]), int(a[i])), out)
    conflicts = sum(1 for v in seen.values() if len(v) > 1)
    return AbstractModel(kept, s, step, conflicts, {v: k for k, v in ids.items()})


def q_star(model: AbstractModel, gamma: float, iters: int = 2000) -> dict[int, dict[int, float]]:
    """Value iteration over visited (s, a); unvisited successors count as value 0."""
    q: dict[int, dict[int, float]] = defaultdict(dict)
    for (s, a) in model.step:
        q[s][a] = 0.0
    for _ in range(iters):
        delta = 0.0
        for (s, a), (r, done, s2) in model.step.items():
            v2 = 0.0 if done or not q.get(s2) else max(q[s2].values())
            new = r + gamma * v2
            delta = max(delta, abs(new - q[s][a]))
            q[s][a] = new
        if delta < 1e-9:
            break
    return q


@dataclass
class DropReport:
    """Whether dropping columns keeps an optimal action in every merged group."""

    dropped: list[str]
    groups: int = 0
    merged: int = 0  # groups holding more than one abstract state
    disagree: int = 0  # merged groups with no common optimal action
    untestable: int = 0  # merged groups whose states share fewer than two tried actions
    examples: list[dict] = field(default_factory=list)

    max_untestable: float = 0.05

    @property
    def a_star_irrelevant(self) -> bool:
        """No group disagrees, and the data could compare almost every merged group (at
        most ``max_untestable`` of them untestable: no evidence is not evidence of
        irrelevance, so a drop the data cannot check is refused)."""
        return self.disagree == 0 and self.untestable <= self.max_untestable * self.merged


def drop_test(
    table: PooledTable,
    kept: Sequence[str],
    drop: Sequence[str],
    gamma: float,
    *,
    tol: float = 1e-6,
    examples: int = 3,
) -> DropReport:
    """Q* on ``kept``; group states by ``kept`` minus ``drop``; check a common optimal action.

    Only actions tried in every state of a group are compared (the data decide nothing
    about the rest).
    """
    model = abstract_model(table, kept)
    q = q_star(model, gamma)
    rest = [i for i, k in enumerate(model.kept) if k not in set(drop)]
    group: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for s, codes in model.key.items():
        if s in q:
            group[tuple(codes[i] for i in rest)].append(s)
    report = DropReport(list(drop), groups=len(group))
    for g, members in group.items():
        if len(members) < 2:
            continue
        report.merged += 1
        common = set.intersection(*(set(q[s]) for s in members))
        if len(common) < 2:
            report.untestable += 1
            continue
        best = [
            {a for a in common if q[s][a] >= max(q[s][b] for b in common) - tol} for s in members
        ]
        if not set.intersection(*best):
            report.disagree += 1
            if len(report.examples) < examples:
                report.examples.append(
                    {
                        "state": dict(zip([model.kept[i] for i in rest], g, strict=True)),
                        "best_actions": [sorted(b) for b in best],
                        "q": [{a: round(q[s][a], 3) for a in sorted(common)} for s in members],
                    }
                )
    return report


def greedy_drop(
    table: PooledTable, kept: Sequence[str], gamma: float, *, tol: float = 1e-6
) -> tuple[list[str], list[DropReport]]:
    """Drop kept columns one at a time while the drop stays a*-irrelevant.

    Q* is computed once, on the model-irrelevant ``kept`` (the exact model); each candidate
    is tested together with everything already dropped. Columns with more values are tried
    first (the set columns of other objects, whose size grows with the number of objects).
    """
    dropped: list[str] = []
    reports: list[DropReport] = []
    order = sorted(kept, key=lambda k: (-len(table.values(k)), k))
    for col in order:
        if len(dropped) == len(kept) - 1:
            break
        r = drop_test(table, kept, [*dropped, col], gamma, tol=tol)
        reports.append(r)
        if r.a_star_irrelevant:
            dropped.append(col)
    return [k for k in kept if k not in dropped], reports
