"""The best whole-task success a fixed policy can have with an abstraction, next to the learned one.

    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_ceiling <test set> <method> ...

A policy ranks the abstract actions of every abstract state and takes the first available one.
MaxSAT finds the ranking that solves the most starts (exact). ``unsafe_states`` does this for one
operator; here a start counts when every operator of its plan reaches its goal. The learned
policies are those of ``taxi_overall`` (50,000 steps, five seeds). Prints one JSON line per method.
"""

from __future__ import annotations

import functools
import json
import sys
from collections import Counter, defaultdict
from itertools import permutations
from statistics import mean

from pysat.examples.rc2 import RC2Stratified
from pysat.formula import WCNF

from . import taxi_cells as tc
from . import taxi_overall as to

DONE, FAIL = -1, -2  # the operator reached its goal, or ended without it


class Legs:
    """The operators as one deterministic graph. States that behave the same under every policy
    are merged. T[c]: operator, abstract state, and (abstract action, next class) pairs."""

    def __init__(self, run: to.Run, model) -> None:  # noqa: ANN001
        self.run = run
        self.delivered = [{a.args[0] for a in s.atoms_with("delivered")} for s in model.states]
        env = run.env
        step = {i: tuple((b, self.after(i, g[0][0])) for b, g in acts)
                for i, (_op, _x, acts) in env.items()}
        cls: dict = {i: env[i][:2] for i in env}
        n = 0
        while True:
            ids: dict = {}
            cls = {i: ids.setdefault(
                (cls[i], tuple((b, cls.get(j, j)) for b, j in step[i])), len(ids)) for i in env}
            if len(ids) == n:
                break
            n = len(ids)
        self.T = {c: (*env[i][:2], tuple((b, cls.get(j, j)) for b, j in step[i]))
                  for i, c in cls.items()}
        self.step, self.ends = step, {}
        self.plans = []  # per start, the class in which each operator begins
        for i in run.starts:
            plan = []
            while i not in run.goal:
                plan.append(cls[i])
                i = self.end(i)
            self.plans.append(tuple(plan))

    def after(self, i: int, j: int) -> int:
        op, p = self.run.key[i][:-1].split("(")
        if j in self.run.goal:
            return DONE
        if self.run.key[j] == self.run.key[i]:
            return j
        reached = self.run.key[j] == f"drop({p})" if op == "pickup" else p in self.delivered[j]
        return DONE if reached else FAIL

    def end(self, i: int) -> int:
        """The state in which the operator begun in ``i`` reaches its goal, whatever the way."""
        seen, todo = {i}, [i]
        while todo:
            k = todo.pop()
            if k in self.ends:
                return self.ends.setdefault(i, self.ends[k])
            for (_b, g), (_b2, j) in zip(self.run.env[k][2], self.step[k], strict=True):
                if j == DONE:
                    return self.ends.setdefault(i, g[0][0])
                if j >= 0 and j not in seen:
                    seen.add(j)
                    todo.append(j)
        raise ValueError(f"the operator cannot end from state {i}")

    def ceiling(self, longest: int) -> float:
        """``longest``: the most steps an operator needs without a loop, the cells of the map."""
        f, ids, ranked = WCNF(), {}, defaultdict(set)

        def var(*k) -> int:  # noqa: ANN002
            return ids.setdefault(k, len(ids) + 1)

        for op, x, acts in self.T.values():
            ranked[op, x] |= {b for b, _j in acts}
        for x, bs in ranked.items():
            for b, c in permutations(bs, 2):
                f.append([-var("over", x, b, c), -var("over", x, c, b)])
            for b, c, d in permutations(bs, 3):
                f.append([-var("over", x, b, c), -var("over", x, c, d), var("over", x, b, d)])
        for on, x in {(frozenset(b for b, _j in acts), (op, x)) for op, x, acts in self.T.values()}:
            f.append([var("do", x, on, b) for b in on])
            for b, c in permutations(on, 2):
                f.append([-var("do", x, on, b), var("over", x, b, c)])
        for c, (op, x, acts) in self.T.items():
            on = frozenset(b for b, _j in acts)
            for t in range(1, longest + 1):  # win(c, t): the goal is reached within t steps
                for b, j in acts:
                    if j != DONE:
                        ok = [var("win", j, t - 1)] if j >= 0 and t > 1 else []
                        f.append([-var("win", c, t), -var("do", (op, x), on, b), *ok])
        for plan, weight in Counter(frozenset(p) for p in self.plans).items():
            for c in plan:
                f.append([-var("solved", plan), var("win", c, longest)])
            f.append([var("solved", plan)], weight=weight)
        with RC2Stratified(f) as solver:
            solver.compute()
            return 1 - solver.cost / len(self.plans)

    def learned(self, seed: int) -> dict[str, float]:
        """Success of the policy after 50,000 steps, on the task and per operator of the plans."""
        Q: dict = {}
        curve = to.fewshot(self.run, seed, Q)
        ok = {}
        for c in self.T:
            k, seen = c, set()
            while k >= 0 and k not in seen:
                seen.add(k)
                op, x, acts = self.T[k]
                k = to.best(Q[op], self.run.q0[op], x, acts)[1]
            ok[c] = k == DONE
        out = {"task": mean(all(ok[c] for c in p) for p in self.plans)}
        if abs(out["task"] - curve[-1]) > 1e-9:
            raise ValueError("differs from taxi_overall")
        return out | {op: mean(ok[c] for p in self.plans for c in p if self.T[c][0] == op)
                      for op in ("pickup", "drop")}


def main(argv: list[str]) -> int:
    s, methods = argv[0], argv[1:]
    tc.tp.load_rows = functools.cache(tc.tp.load_rows)
    tc.test_rows = functools.cache(tc.test_rows)
    model = tc.test_rows("task", s)[1]["model"]
    cells = len(model.states[0].objects_of_type("location"))
    for m in methods:
        legs = Legs(to.Run(("pickup", "drop"), m, s, model), model)
        got = [legs.learned(seed) for seed in to.SEEDS]
        print(json.dumps({"set": s, "method": m, "best_possible": round(legs.ceiling(cells + 1), 4),
                          **{k: round(mean(g[k] for g in got), 4) for k in got[0]}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
