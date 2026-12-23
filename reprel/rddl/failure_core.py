"""Why strict zero-shot start states fail, shared by Taxi and Box World (no training).

A policy without tied moves is deterministic, so every start state has one path. A failing path
is one of
  unseen              reaches an abstract state unseen in training; every move before was optimal
  wrong_then_unseen   the same, after at least one suboptimal move in seen abstract states
  wrong               never reaches an unseen abstract state: suboptimal moves in seen abstract
                      states make it loop (or leave the operator's states)
Each wrong move (abstract state x, test state s) is then one of
  merged    no abstract action is optimal both in every training member of x and in s: phi gives
            s the same value as training states that need another move
  choice    such an action exists, the table picked another one that was equally good in training
  unsafe    x has no action that is optimal in all its training members (already unsafe there)
and has a ground difference from the training members of x (``Domain.difference``).
Counterfactuals: ``if_unseen_fixed`` = success when unseen states act optimally,
``if_wrong_fixed`` = success when each suboptimal move in a seen state is replaced by an optimal
one and unseen states fail.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable

TOL = 1e-6


@dataclass
class Side:
    """One state set: abstract state, per abstract action (next, terminal, ok, loss), view."""

    x: dict[Any, tuple]
    acts: dict[Any, dict[tuple, tuple]]
    view: Callable[[Any], dict]

    def optimal(self, s: Any) -> set:
        return {b for b, m in self.acts[s].items() if m[3] <= TOL}


@dataclass
class Domain:
    parts: Callable[[tuple], dict[str, Any]]  # abstract state -> named groups of its values
    difference: Callable[[dict, list[dict]], str]  # test view, training member views
    distance: Callable[[dict, dict], float]  # how alike two views are, for the example pairs
    render: Callable[[dict], str]
    max_steps: int


def _changed(p: dict, q: dict) -> tuple:
    return tuple(k for k in {**p, **q} if p.get(k) != q.get(k))


def _walk(s: Any, step: Callable[[Any], tuple | None], n: int) -> tuple[str, list]:
    path = []
    for _ in range(n):
        m = step(s)
        path.append(s)
        if m is None:
            return "unseen", path
        if m[1]:
            return ("success" if m[2] else "broken"), path
        if m[0] in path:
            return "loop", path[path.index(m[0]):]
        s = m[0]
    return "limit", path


def best_available(q: dict) -> Callable[[Side, Any], tuple | None]:
    """The policy rule of the tables: the abstract action with the highest mean training Q*
    among those that exist in s; a pair never seen in training is skipped."""
    def policy(side: Side, s: Any) -> tuple | None:
        seen = [b for b in sorted(side.acts[s]) if (side.x[s], b) in q]
        return max(seen, key=lambda b: q[(side.x[s], b)], default=None)
    return policy


def analyse(train: Side, test: Side, policy: Callable[[Side, Any], tuple | None], dom: Domain,
            examples: int = 3) -> dict:
    members: dict[tuple, list] = defaultdict(list)
    for s, x in train.x.items():
        members[x].append(s)
    good = {x: set.intersection(*(train.optimal(s) for s in ss)) for x, ss in members.items()}

    def step(s: Any) -> tuple | None:
        return test.acts[s].get(policy(test, s))

    def best(s: Any) -> tuple:
        return min(test.acts[s].values(), key=lambda m: m[3])

    def loss(s: Any) -> float:
        return step(s)[3]

    def repaired(s: Any) -> tuple | None:
        m = step(s)
        return best(s) if m and m[3] > TOL else m

    kinds, unseen_at, wrong_at = Counter(), Counter(), Counter()
    fixed_unseen = fixed_wrong = 0
    for s in test.x:
        end, path = _walk(s, step, dom.max_steps)
        fixed_unseen += _walk(s, lambda t: step(t) or best(t), dom.max_steps)[0] == "success"
        fixed_wrong += _walk(s, repaired, dom.max_steps)[0] == "success"
        if end == "success":
            kinds["success"] += 1
            continue
        if end == "unseen":
            bad = [t for t in path[:-1] if loss(t) > TOL]
            kinds["wrong_then_unseen" if bad else "unseen"] += 1
            unseen_at[path[-1]] += 1
        else:
            bad = [t for t in path if loss(t) > TOL]
            if not bad:
                raise ValueError(f"{s}: fails ({end}) without a suboptimal move")
            kinds["wrong"] += 1
        if bad:
            wrong_at[bad[0]] += 1

    n = len(test.x)
    seen_parts = defaultdict(set)
    for x in members:
        for k, v in dom.parts(x).items():
            seen_parts[k].add(v)
    novelty, near = Counter(), Counter()
    for s, c in unseen_at.items():
        p = dom.parts(test.x[s])
        new = [k for k, v in p.items() if v not in seen_parts[k]]
        novelty["new value: " + ", ".join(new) if new else "new combination of seen values"] += c
        diffs = [_changed(p, dom.parts(x)) for x in members]
        near[", ".join(min(diffs, key=len))] += c

    causes, ground = Counter(), Counter()
    detail = []
    for s, c in wrong_at.most_common():
        x = test.x[s]
        cause = ("unsafe" if not good[x] else "choice" if good[x] & test.optimal(s) else "merged")
        diff = dom.difference(test.view(s), [train.view(t) for t in members[x]])
        causes[cause] += c
        ground[f"{cause}: {diff}"] += c
        if cause == "merged" and len(detail) < examples and all(d["x"] != str(x) for d in detail):
            t = min(members[x], key=lambda t: dom.distance(test.view(s), train.view(t)))
            detail.append({"x": str(x), "parts": {k: str(v) for k, v in dom.parts(x).items()},
                           "failing_starts": c, "training_members": len(members[x]),
                           "chosen": str(policy(test, s)), "optimal_in_test": sorted(map(str, test.optimal(s))),
                           "difference": diff, "test_state": str(s), "training_state": str(t),
                           "test_map": dom.render(test.view(s)),
                           "training_map": dom.render(train.view(t))})
    return {"states": n, "success": kinds["success"] / n,
            "failures": {k: kinds[k] / n for k in ("unseen", "wrong_then_unseen", "wrong")},
            "if_unseen_fixed": fixed_unseen / n, "if_wrong_fixed": fixed_wrong / n,
            "unseen_states": len({test.x[s] for s in unseen_at}),
            "unseen_novelty": {k: c / n for k, c in novelty.most_common()},
            "unseen_differs_from_nearest_training_in": {k: c / n for k, c in near.most_common()},
            "wrong_cause": {k: c / n for k, c in causes.most_common()},
            "wrong_ground_difference": {k: c / n for k, c in ground.most_common()},
            "examples": detail}


def markdown(title: str, res: dict, notes: list[str]) -> str:
    """res: {op: {test set: {method: analyse() result}}}"""
    out = [f"# {title}", "", *notes, "",
           "| op | test set | method | success | unseen, moves optimal before | wrong move, then "
           "unseen | wrong moves only | success if unseen fixed | success if wrong moves fixed |",
           "|---|---|---|---|---|---|---|---|---|"]
    for op, sets in res.items():
        for s, ms in sets.items():
            for m, r in ms.items():
                f = r["failures"]
                out.append(f"| {op} | {s} | {m} | {r['success']:.3f} | {f['unseen']:.3f} | "
                           f"{f['wrong_then_unseen']:.3f} | {f['wrong']:.3f} | "
                           f"{r['if_unseen_fixed']:.3f} | {r['if_wrong_fixed']:.3f} |")
    for op, sets in res.items():
        for s, ms in sets.items():
            for m, r in ms.items():
                if r["success"] == 1:
                    continue
                out += ["", f"## {op}, {s}, {m}", ""]
                for k in ("unseen_novelty", "unseen_differs_from_nearest_training_in", "wrong_cause",
                          "wrong_ground_difference"):
                    if r[k]:
                        out.append(f"- {k.replace('_', ' ')}: "
                                   + "; ".join(f"{a} {v:.3f}" for a, v in r[k].items()))
                for e in r["examples"]:
                    out += ["", f"Merged states, {e['failing_starts']} failing starts. Same abstract "
                            f"state {e['parts']}; the table moves {e['chosen']}, the test state "
                            f"needs {' or '.join(e['optimal_in_test'])}. Difference: "
                            f"{e['difference']}.", "", "```", "test:", e["test_map"], "",
                            "training:", e["training_map"], "```"]
    return "\n".join(out) + "\n"
