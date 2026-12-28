"""Does the LLM propose features that carry over better when the prompt says what changes on larger
maps? The proposal loop with two prompts (results/studies/larger_maps/PLAN.md).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0
    python -m reprel.rddl.prompt_larger run OUT [--runs 0-4] [--jobs 10]
    python -m reprel.rddl.prompt_larger test OUT [--jobs 10]
    python -m reprel.rddl.prompt_larger table OUT

``exact`` is the prompt used so far, which names the exact test sizes. ``larger`` says only that the
test maps are larger, lists the values that can grow with the map, asks for capped differences, and
reports for every candidate how many states of the largest training maps are in an abstract state
that never occurs on the smaller training maps. That number needs no Q-value and no map outside the
training set. The rest is ``prompt_ablation``: refined abstraction in the prompt, 3 rounds of 4
candidates, scores, counterexamples and pick.
"""

from __future__ import annotations

import argparse
import functools
import heapq
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_propose as gp
from . import grid_run as gr
from . import grid_task as gt
from . import prompt_ablation as pa
from . import prompt_ablation_test as pt
from .taxi_v1_propose import compile_fn

HOME = Path("results/studies/larger_maps")
KINDS = ("exact", "larger")
OPS = [(d, op) for d, op in pa.OPS if d in ("goldminer", "craftworld")]
FEW = .05  # the second pick rule: at most this share of new abstract states
TEST = {"goldminer": "maps larger than every training map",
        "craftworld": "boards larger than every training board, with more objects"}
FIXED = {"goldminer": 'the kinds of objects, what is held and the four values in "rock"',
         "craftworld": 'the kinds of objects, what is held, "used" and the two values in "window"'}
DIFFERENCES = "Coordinate differences are allowed, also capped ones."
CAPPED = ("Coordinate differences and distances must be capped, at a value that the training data "
          "reach.")


# ------------------------------------------------------------------ what the new prompt says
@functools.cache
def views(dom: str, op: str) -> list[tuple[dict, dict]]:
    env = pa.TRAIN[dom, op].env
    return [(gp.view(env.dom, env.members[m][1]), env.binding(m))
            for m in range(pa.TRAIN[dom, op].n)]


@functools.cache
def on_largest(dom: str, op: str) -> np.ndarray:
    """Whether each training state lies on a map of the largest size."""
    train = pa.TRAIN[dom, op]
    n = np.array([len(train.env.members[m][1].objects_of_type("location"))
                  for m in range(train.n)])
    return n == n.max()


def growth(dom: str, op: str, cand: dict) -> dict:
    """The share of the states on the largest training maps whose abstract state never occurs on
    the smaller ones, and the state features that take a new value there."""
    names = [f["name"] for f in cand.get("phi", [])]
    fs = [compile_fn(f["code"]) for f in cand.get("phi", [])]
    xs = [tuple(repr(f(s, p)) for f in fs) for s, p in views(dom, op)]
    big = on_largest(dom, op)
    small = {x for x, b in zip(xs, big, strict=True) if not b}
    large = [x for x, b in zip(xs, big, strict=True) if b]
    return {"new": sum(x not in small for x in large) / len(large),
            "new_values": [n for i, n in enumerate(names)
                           if {x[i] for x in large} - {x[i] for x in small}]}


def ranges(dom: str, op: str) -> str:
    """The values in the training data that can grow with the map."""
    axes: tuple = ([], [])
    diffs: tuple = ([], [])
    count = []
    for s, _ in views(dom, op):
        at = [o["at"] for o in s["object"].values() if o["at"] is not None]
        count.append(len(s["object"]))
        for i in (0, 1):
            axes[i].extend([s["agent"][i], *(c[i] for c in at)])
            diffs[i].extend(c[i] - s["agent"][i] for c in at)
    span = lambda v: f"{min(v)} to {max(v)}"  # noqa: E731
    more = (f"; the number of objects, {span(count)}" if min(count) < max(count) else "")
    return (f"rows {span(axes[0])} and columns {span(axes[1])}; differences between an object's "
            f"cell and the agent's cell, {span(diffs[0])} in rows and {span(diffs[1])} in "
            f"columns{more}")


def paragraph(dom: str, op: str) -> str:
    return (
        f"What changes on larger maps. In the training data: {ranges(dom, op)}. On larger maps "
        f"these values go further. These do not change: {FIXED[dom]}. The agent has learned "
        "nothing for an abstract state that never occurred in training, so it fails there. That "
        "happens when a state feature takes a new value, and also when values that each occurred "
        "in training occur together for the first time. So prefer few state features, with few "
        "values each, whose combinations already all occur on small maps.")


def swap(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"the prompt has changed: {old}")
    return text.replace(old, new)


def prompt(dom: str, op: str, run: Path, kind: str) -> str:
    text = pa.prompt(dom, op, run, "with")
    if kind == "exact":
        return text
    text = swap(text, f"Test: {gp.TEXT[dom][3]}. So", f"Test: {TEST[dom]}. So")
    text = swap(text, DIFFERENCES, CAPPED)
    lines = text.split("\n")
    at = next(i for i, x in enumerate(lines) if x.startswith("Training data:"))
    lines.insert(at + 1, paragraph(dom, op))
    for h in gp.history(run, f"{dom}_{op}"):
        if "error" in h["result"]:
            continue
        g, tag = h["result"]["growth"], f"- r{h['round']}c{h['index']}:"
        for i, x in enumerate(lines):
            if x.startswith(tag):
                why = (f"new values of {', '.join(g['new_values'])}, and new combinations"
                       if g["new_values"] else "only new combinations of values")
                lines[i] += (f"; {100 * g['new']:.1f}% of the states on the largest training maps "
                             "are in an abstract state that never occurs on the smaller training "
                             "maps" + (f" ({why})" if g["new"] >= .0005 else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------ the loop
def chain(job: tuple[str, str, str, int, Path, int]) -> str:
    """``prompt_ablation.chain`` with these prompts; ``growth`` is saved on both sides."""
    dom, op, kind, n, out, rounds = job
    run, name = out / dom / op / kind / f"run{n}", pa.tag(dom, op)
    try:
        for r in range(1, rounds + 1):
            rd = run / f"r{r}"
            if (rd / f"scores_{name}.json").exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            text = prompt(dom, op, run, kind)
            (rd / f"prompt_{name}.txt").write_text(text)
            ans = pa.ask(text, rd, name)
            (rd / f"answer_{name}.json").write_text(json.dumps(ans, indent=1))
            res = [pa.score(dom, op, c) for c in ans["candidates"]]
            for c, x in zip(ans["candidates"], res, strict=True):
                if "error" not in x:
                    x["growth"] = growth(dom, op, c)
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


# ------------------------------------------------------------------ picks
def carries(r: dict) -> tuple:
    """The second rule: candidates with at most FEW new abstract states first, then the rule of
    ``prompt_ablation``; without one, the smallest share of new abstract states."""
    if "error" in r:
        return (9,)
    return (0, *pa.least(r)) if r["growth"]["new"] <= FEW else (1, r["growth"]["new"])


RULES = {"": pa.least, "-carries": carries}


def picks(out: Path, dom: str) -> dict[str, dict[str, dict]]:
    """method (side, rule, run) -> operator -> the picked history entry, for complete runs."""
    found: dict = {}
    for kind, (rule, key), n in itertools.product(KINDS, RULES.items(), range(10)):
        hist = {op: pa.history(out, dom, op, kind, n) for d, op in OPS if d == dom}
        if all(h and max(x["round"] for x in h) == 3 for h in hist.values()):
            found[f"{kind}{rule}_{n}"] = {
                op: min(h, key=lambda x, key=key: key(x["result"])) for op, h in hist.items()}
    return found


# ------------------------------------------------------------------ unseen states on the test maps
def plan_states(env: gd.Env, m: int, cap: int = 60_000) -> tuple[list[int], object] | None:
    """The members on one fewest-step path from ``m`` and the state in which the operator ends;
    the search of ``grid_domains.shortest``."""
    i, s0 = env.members[m]
    b = env.binding(m)
    best, before, ends, tick = {s0: 0}, {}, set(), itertools.count()
    queue = [(env.dom.bound(env.op, s0, b), next(tick), 0, s0)]
    while queue and len(best) < cap:
        f, _, g, s = heapq.heappop(queue)
        if f == g and s in ends:
            end, path = s, []
            while s in before:
                s = before[s]
                path.append(env._add(i, s))  # noqa: SLF001
            return path, end
        if g > best[s]:
            continue
        for _, t in env.instances[i].sim.successors(s):
            e = env.end(i, t)
            if e == gd.SUCCESS:
                if t not in ends:
                    before[t] = s
                ends.add(t)
                heapq.heappush(queue, (g + 1, -1 - next(tick), g + 1, t))
            elif e is None and g + 1 < best.get(t, 10**9):
                best[t], before[t] = g + 1, s
                heapq.heappush(queue, (g + 1 + env.dom.bound(env.op, t, b), next(tick), g + 1, t))
    return None


def visited(dom: str, test: str) -> tuple[gt.Task, dict[str, list[int]]]:
    """The states on the plans of the test starts, every operator done in its fewest steps."""
    task, out = gt.Task(dom, test), {op: {} for op in gt.OPS[dom]}
    for k, s, _ in gt.saved_starts(dom, test):
        node = task.enter(k, s)
        while node not in (gt.DONE, gt.FAILED):
            op, m = node
            env = task.envs[op]
            found = plan_states(env, m)
            if found is None:
                break
            out[op].update(dict.fromkeys(found[0]))
            node = task.enter(task.layout[op][env.members[m][0]], found[1])
    return task, {op: list(ms) for op, ms in out.items()}


def unseen(dom: str, cands: dict) -> dict:
    """method -> operator -> test set -> share of those states whose abstract state never occurs in
    the data from which the tested Q-values come."""
    pt.forgiving()
    tests = {t: visited(dom, t) for t in gd.grid(dom).tests}
    trains: dict[str, gm.Train] = {op: gr.training(dom, op) for op in gt.OPS[dom]}
    out: dict = {}
    for m, ops in cands.items():
        for op, h in ops.items():
            code = gp.candidate_code(h["cand"])
            known = {code(trains[op].env, i)[0] for i in range(trains[op].n)}
            out.setdefault(m, {})[op] = {
                t: float(np.mean([code(task.envs[op], i)[0] not in known for i in ms[op]]))
                for t, (task, ms) in tests.items()}
    return out


# ------------------------------------------------------------------ the table
def put(per: dict, side: str, what: str, group: str, v: float) -> None:
    per.setdefault(what, {}).setdefault(group, {k: [] for k in KINDS})[side].append(float(v))


def table(out: Path) -> None:
    lines, res = [], {}
    for rule in RULES:
        per: dict = {}  # measure -> group (operator or domain) -> side -> one value per run
        for dom in dict(OPS):
            done = json.loads((out / "test" / f"{dom}.json").read_text())
            new = json.loads((out / "test" / f"unseen_{dom}.json").read_text())
            for m, ops in picks(out, dom).items():
                side = m.rpartition("_")[0]
                if side not in [k + rule for k in KINDS]:
                    continue
                side = side.removesuffix(rule) if rule else side
                add = functools.partial(put, per, side)
                for mode in ("zero", "few"):
                    add(f"{mode}-shot success", dom, np.mean(
                        [np.mean(list(t[mode].values())) for t in done[m].values()]))
                for op, h in ops.items():
                    r, o = h["result"], f"{dom}/{op}"
                    add("unseen on test maps", o, np.mean(list(new[m][op].values())))
                    add("new on largest training maps", o, r["growth"]["new"])
                    add("safe", o, r["unsafe"] == 0)
                    add("without a shared optimal action", o, r["uncovered_share"])
                    add("abstract states", o, r["abstract_states"])
        lines += [f"## Pick: {'at most 5% new abstract states first' if rule else 'as so far'}", "",
                  "| measure | group | exact sizes | larger maps | runs |", "|---|---|---|---|---|"]
        for what, groups in per.items():
            lines += [f"| {what} | {g} | {np.mean(v['exact']):.3g} | {np.mean(v['larger']):.3g} | "
                      f"{len(v['exact'])} / {len(v['larger'])} |" for g, v in groups.items()]
        diffs = {what: pa.interval([(v["larger"], v["exact"]) for v in groups.values()])
                 for what, groups in per.items()}
        lines += ["", *(f"- {what}: larger - exact = {d[0]:+.3f}, 97.5% interval [{d[1]:+.3f}, "
                        f"{d[2]:+.3f}]" for what, d in diffs.items()), ""]
        res[rule or "as so far"] = {"runs": per, "differences": diffs}
    (out / "table.json").write_text(json.dumps(res, indent=1))
    (out / "table.md").write_text("\n".join(lines))
    print(*lines, sep="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "test", "table"])
    ap.add_argument("out", type=Path, nargs="?", default=HOME / "proposals")
    ap.add_argument("--runs", default="0-4")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    out = a.out.resolve()
    if a.cmd == "table":
        table(out)
        return 0
    if a.cmd == "test":
        for dom in dict(OPS):
            cands = picks(out, dom)
            f = out / "test" / f"unseen_{dom}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(unseen(dom, cands), indent=1))
            pt.run(dom, out, a.jobs, [], {m: {op: h["cand"] for op, h in ops.items()}
                                          for m, ops in cands.items()})
        return 0
    for o in OPS:
        pa.TRAIN[o] = pa.load(*o)
        views(*o), on_largest(*o)
    print(f"loaded {len(OPS)} operators", flush=True)
    first, last = (int(x) for x in a.runs.split("-"))
    jobs = [(*o, kind, n, out, 3) for n in range(first, last + 1) for o in OPS for kind in KINDS]
    bad = 0
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for i, end in enumerate(pool.imap_unordered(chain, jobs), 1):
            bad += "FAILED" in end
            print(f"{i}/{len(jobs)} {end}", flush=True)
    print(f"ALL DONE, {bad} failed", flush=True)
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
