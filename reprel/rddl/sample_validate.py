"""Sample efficiency: pick the LLM's candidate of every operator by acting on the validation maps,
without the exact solver and with every step counted (results/studies/sample_efficiency/PLAN.md).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
    python -m reprel.rddl.sample_validate DOMAIN BUDGET RUN [plain]

An episode is the whole task from a reset, because a later operator can only start where the earlier
ones end. The operators take turns. The operator whose turn it is acts with its least tried
candidate, the others with their best one so far. A trial of a candidate is one execution of its
operator: it counts as done if the operator ends successfully within the domain's step limit. The
steps used are a tenth of the budget. Only safe candidates take part if the operator has any.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from . import grid_domains as gd
from . import grid_run as gr
from . import grid_task as gt
from . import prompt_larger as pl
from . import same_prompt as sp
from . import same_validate as sv
from . import sample_efficiency as se
from . import sample_llm as sl

MAPS = {"goldminer": "6x6 few", "craftworld": "8x8", "minigrid": "10x10 few"}


def rule(h: dict) -> tuple:
    """The rule so far, from the training data alone."""
    return pl.RULES[""]({**h["result"], "growth": {"new": h["result"].get("new", 0)}})


def pool(out: Path, name: str, op: str, run: int) -> list[dict]:
    """The candidates that may be picked, best first by the rule so far."""
    hs = working(sp.scored(out, name, op, sl.VERSION, run))
    if not hs:
        raise ValueError(f"{name} {op} run {run}: no finished run with a working candidate")
    return hs


def working(hist: list[dict]) -> list[dict]:
    hs = [h for h in hist if "error" not in h["result"]]
    return sorted([h for h in hs if h["result"]["unsafe"] == 0] or hs, key=rule)


class Tried:
    """One candidate: its zero-shot policy and the results of its trials."""

    def __init__(self, v: gr.Values) -> None:
        self.table, self.trials, self.done, self.steps = gt.Table(v, "zero"), 0, 0, 0
        self.how = {"unseen": 0, "failed": 0, "loop": 0, "limit": 0}

    def order(self) -> tuple:
        """Smaller is better: the share of trials done, then the steps of those."""
        return ((-self.done / self.trials, self.steps / self.done if self.done else 0)
                if self.trials else (0, 0))


def act(task: gt.Task, node: gt.Node, c: Tried, left: int, limit: int, rng: random.Random
        ) -> tuple[gt.Node | str, int, str]:
    """One execution of an operator: (the next node, its steps, how it ended). It stops early in a
    loop: a state comes back and the policy had no choice in between."""
    op, m = node
    env, path = task.envs[op], set()
    for n in range(min(left, limit)):
        rows = c.table.best(env, m)
        if not rows:
            return gt.FAILED, n, "unseen"
        if m in path:
            return gt.FAILED, n, "loop"
        path = path | {m} if len(rows) == 1 else set()
        j, node = task.step(node, rng.choice(rows))
        if j == gd.SUCCESS:
            return node, n + 1, "done"
        if j == gd.FAILURE:
            return node, n + 1, "failed"
        m = j
    return gt.FAILED, min(left, limit), "limit" if left >= limit else "budget"


def validate(task: gt.Task, cands: dict[str, list[Tried]], steps: int, seed: int) -> int:
    """Fills ``cands`` (best first by the rule so far); the steps used."""
    rng, used, turn = random.Random(seed), 0, 0
    limit, idle = next(iter(task.envs.values())).dom.max_steps, 0
    while used < steps and idle < 1000:  # idle: every candidate stops at once, without a step
        k = rng.randrange(len(task.layouts))
        node, focus, before = task.enter(k, rng.choice(task.layouts[k])), task.ops[
            turn % len(task.ops)], used
        turn += 1
        while node not in (gt.DONE, gt.FAILED) and used < steps:
            cs = cands[node[0]]
            c = min(cs, key=(lambda c: c.trials) if node[0] == focus else Tried.order)
            node, n, how = act(task, node, c, steps - used, limit, rng)
            used += n
            if how == "budget":  # cut off by the end of the budget, so not a trial
                break
            c.trials += 1
            if how == "done":
                c.done, c.steps = c.done + 1, c.steps + n
            else:
                c.how[how] += 1
        idle = idle + 1 if used == before else 0
    return used


def main(name: str, budget: int, run: int, plain: bool = False) -> dict:
    out = sl.out_dir(budget, plain)
    sl.use(budget, run, plain)
    hist = {op: pool(out, name, op, run) for op in gt.OPS[name]}
    return pick(name, budget, run, hist, out)


def pick(name: str, budget: int, run: int, hist: dict[str, list[dict]], out: Path) -> dict:
    """``hist``: the pool of every operator. The training data are those of ``same_prompt``."""
    task = gt.Task(name, MAPS[name])
    cands = {op: [Tried(gr.Values(sp.train_of(name, op), sp.gp.candidate_code(h["cand"])))
                  for h in hs] for op, hs in hist.items()}
    steps = budget - round(se.TRAIN_SHARE * budget)
    used = validate(task, cands, steps, se.seed_of(budget, run))
    res: dict = {"domain": name, "budget": budget, "run": run, "steps": used, "operators": {}}
    for op, hs in hist.items():
        # sorted is stable: the rule so far decides between equal candidates; an untried one is last
        order = sorted(range(len(hs)), key=lambda i: (not cands[op][i].trials,  # noqa: B023
                                                      cands[op][i].order()))  # noqa: B023
        res["operators"][op] = {
            "picked": sv.cid(hs[order[0]]), "rule_so_far": sv.cid(hs[0]),
            "safe": hs[0]["result"]["unsafe"] == 0,
            "candidates": {sv.cid(h): {
                "trials": c.trials, "done": c.done, "steps": c.steps, **c.how}
                           for h, c in zip(hs, cands[op], strict=True)}}
    f = out / "validation" / f"{name}_run{run}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    print(json.dumps(main(a[0], int(a[1]), int(a[2]), a[3:] == ["plain"]), indent=1))
