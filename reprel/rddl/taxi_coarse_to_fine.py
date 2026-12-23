"""Test (not the method): does refining a coarse abstraction keep its zero-shot success and reach
full success with practice? Taxi pickup, from the 21-state candidate r1c3.

Refinement asks yes/no questions "feature = value" about Ours' features (offset signs, gaps
capped at 2, the four neighbours) inside one abstract state at a time, all others unchanged.
  A       offline: every abstract state that is unsafe on the training maps is split (greedy
          decision tree on the exact optimal moves of its members) until its pieces are safe.
  A-pool  the same with the features of all 20 proposer candidates to ask about.
  B       online, from r1c3, no Q* of the test map: every CHECK steps of practice, an abstract
          state is split by the question whose two sides differ most in the mean return after a
          greedy move, if by more than TAU with at least MIN_VISITS visits on each side; the two
          pieces start from the parent's values. At most one split per state and check.
  A+B     the online splits, started from A.
  B random  control: the same trigger as B, but a random question with enough visits.
Few-shot protocol, seeds and test sets as taxi_fewshot_picks.

    uv run python -m reprel.rddl.taxi_coarse_to_fine --jobs 9
    # -> results/taxi/abstractions/coarse_to_fine/{coarse_to_fine.json,fewshot_picks.*}
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
from collections import Counter, defaultdict

import numpy as np

from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .candidate_report import unsafe_moves
from .fewshot_report import report
from .taxi_exact import GAMMA, OUT
from .taxi_fewshot_picks import SEEDS, rows_of
from .taxi_generalize import keys_of
from .taxi_zeroshot_ties import evaluate

SETS = ("walls_new_2p", "five_2p", "six_walls_2p")
CHECK, MIN_VISITS, TAU = 1_000, 20, 1.0
NAMES = ("row direction", "column direction", "row gap", "column gap", "free up", "free down",
         "free left", "free right")
RUNS: dict = {}  # (set, variant) -> (abstract states, values, questions or None, tau)
SIDES: dict = {}  # set -> (TestMDP of r1c3, features of every state)


def proposal(rnd: int, k: int) -> dict:
    f = OUT / "proposals/main" / "pickup" / f"r{rnd}" / "answer_pickup.json"
    return json.loads(f.read_text())["candidates"][k]


def ours_features(x: tuple) -> tuple:
    y = x[0]
    return (0, 0, 0, 0, None, None, None, None) if len(y) == 1 else (*y[:4], *y[4])


def flat(v) -> list:  # noqa: ANN001
    return [w for u in v for w in flat(u)] if isinstance(v, (tuple, list)) else [v]


def per_state(cand: dict, rows: list, data: dict) -> dict:
    xs, _ = keys_of(cand, rows, data["model"])
    return {(r[3], r[0]): x for r, x in zip(rows, xs)}


def pool_features(rows: list, data: dict) -> dict:
    """Every scalar inside every feature value of the 20 candidates, by position (missing: None)."""
    cols = [per_state(proposal(r, k), rows, data) for r in range(1, 6) for k in range(4)]
    parts = {s: [flat(c[s]) for c in cols] for s in cols[0]}
    return parts


def pad(parts: dict, widths: list[int]) -> dict:
    return {s: tuple(w for p, n in zip(ps, widths) for w in (p + [None] * n)[:n])
            for s, ps in parts.items()}


# ------------------------------------------------------------------ A: offline tree
def errors(members: list, optimal: dict) -> int:
    c = Counter(a for s in members for a in optimal[s])
    return len(members) - (max(c.values()) if c else 0)


def spread(members: list, optimal: dict) -> float:
    c, n = Counter(frozenset(optimal[s]) for s in members), len(members)
    return -sum(v * math.log(v / n) for v in c.values())


def grow(members: list, feats: dict, optimal: dict) -> tuple | None:
    """None = leaf; else (feature index, value, yes subtree, no subtree)."""
    if errors(members, optimal) == 0:
        return None
    best = None
    for j in range(len(feats[members[0]])):
        for v in sorted({feats[s][j] for s in members}, key=repr):
            yes = [s for s in members if feats[s][j] == v]
            if len(yes) == len(members):
                continue
            no = [s for s in members if feats[s][j] != v]
            score = (errors(yes, optimal) + errors(no, optimal),
                     round(spread(yes, optimal) + spread(no, optimal), 9))
            if best is None or score < best[0]:
                best = (score, j, v, yes, no)
    if best is None:
        return None
    _, j, v, yes, no = best
    return (j, v, grow(yes, feats, optimal), grow(no, feats, optimal))


def leaf(tree: tuple | None, z: tuple) -> tuple:
    path = []
    while tree is not None:
        j, v, yes, no = tree
        hit = z[j] == v
        path.append((j, repr(v), hit))
        tree = yes if hit else no
    return tuple(path)


def mean_values(x: dict, mdp: tf.TestMDP) -> dict:
    acc: dict = defaultdict(list)
    for s in mdp.states:
        q = mdp.qs[s[0]].q[s[1]]
        for b, ms in mdp.acts[s].items():
            acc[(x[s], b)] += [q[m[0]] for m in ms]
    return {k: sum(v) / len(v) for k, v in acc.items()}


def with_x(mdp: tf.TestMDP, x: dict) -> tf.TestMDP:
    new = object.__new__(tf.TestMDP)
    new.__dict__.update(mdp.__dict__)
    new.x = x
    return new


# ------------------------------------------------------------------ few-shot, with online splits
def practise(mdp: tf.TestMDP, init: dict, seed: int, feats: dict | None, tau: float,
             shuffle: bool = False) -> tuple:
    """taxi_fewshot.run, plus the online splits when ``feats`` is given."""
    tf.set_seed(seed)
    mdp = with_x(mdp, dict(mdp.x))
    Q, succ, sizes = dict(init), [], []
    state = {"splits": []}
    pick = random.Random(seed)  # own stream: the learner's draws stay those of taxi_fewshot
    visits: dict = defaultdict(list)  # abstract state -> [(state, return after a greedy move)]

    def steps():  # noqa: ANN202
        while True:
            s, trace = random.choice(mdp.states), []
            for _ in range(tf.MAX_STEPS):
                x = mdp.x[s]
                explore = random.random() < tf.EPSILON
                b = random.choice(sorted(mdp.acts[s])) if explore else mdp.greedy(Q, s)
                _a, s2, r, term = random.choice(mdp.acts[s][b])
                target = r
                if not term and s2 in mdp.x:
                    target += GAMMA * max(Q.get((mdp.x[s2], b2), mdp.default) for b2 in mdp.acts[s2])
                q = Q.get((x, b), mdp.default)
                Q[(x, b)] = q + tf.ALPHA * (target - q)
                trace.append((s, r, explore))
                yield
                if term or s2 not in mdp.x:
                    break
                s = s2
            if feats is not None:
                g = 0.0
                for s_, r, explore in reversed(trace):
                    g = r + GAMMA * g
                    if not explore:
                        visits[mdp.x[s_]].append((s_, g))

    def split() -> None:
        for x, seen in list(visits.items()):
            best, eligible = None, []
            for j in range(len(feats[seen[0][0]])):
                for v in sorted({feats[s][j] for s, _ in seen}, key=repr):
                    yes = [g for s, g in seen if feats[s][j] == v]
                    no = [g for s, g in seen if feats[s][j] != v]
                    if min(len(yes), len(no)) < MIN_VISITS:
                        continue
                    gap = abs(sum(yes) / len(yes) - sum(no) / len(no))
                    eligible.append((gap, j, v))
                    if gap > tau and (best is None or gap > best[0]):
                        best = (gap, j, v)
            if best is None:
                continue
            best = pick.choice(eligible) if shuffle else best
            _, j, v = best
            state["splits"].append((done, NAMES[j], repr(v), round(best[0], 2)))
            kids = {}
            for s in mdp.states:
                if mdp.x[s] == x:
                    kids[s] = (x, (j, repr(v), feats[s][j] == v))
            mdp.x.update(kids)
            for kid in set(kids.values()):
                for (y, b), q in list(Q.items()):
                    if y == x:
                        Q[(kid, b)] = q
        visits.clear()

    learner, done = steps(), 0
    for c in tf.CHECKPOINTS:
        while done < c:
            next(learner)
            done += 1
            if feats is not None and done % CHECK == 0:
                split()
        succ.append(mdp.success(Q))
        sizes.append(len(set(mdp.x.values())))
    return succ, sizes, state["splits"]


def one(job: tuple) -> tuple:
    s, name, mode, seed = job
    x, init, online, tau = RUNS[(s, name)]
    mdp, feats = SIDES[s]
    mdp = with_x(mdp, x)
    mdp.default = float(np.mean(list(init.values())))
    return job, practise(mdp, init if mode == "warm" else {}, seed,
                         feats if online else None, tau, name == "B random")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=9)
    a = ap.parse_args(argv)
    out = OUT / "abstractions/coarse_to_fine"
    out.mkdir(parents=True, exist_ok=True)
    coarse, ours = proposal(1, 3), proposal(2, 0)
    rows, data = tp.load_rows("pickup")
    train = tf.TestMDP(coarse, rows, data)
    sides = {"train": (rows, data), **{s: rows_of("pickup", s) for s in SETS}}
    x_ours = {n: per_state(ours, *t) for n, t in sides.items()}
    feats = {n: {s: ours_features(x) for s, x in xs.items()} for n, xs in x_ours.items()}
    parts = {n: pool_features(*t) for n, t in sides.items()}
    widths = [max(len(ps[c]) for p in parts.values() for ps in p.values()) for c in range(20)]
    pool = {n: pad(p, widths) for n, p in parts.items()}

    optimal: dict = {}
    for s in train.states:
        q = data["q"][s[0]].q[s[1]]
        optimal[s] = {b for b, ms in train.acts[s].items() if max(q.values()) - q[ms[0][0]] <= tf.TOL}
    members: dict = defaultdict(list)
    for s in train.states:
        members[train.x[s]].append(s)
    unsafe = [x for x, ss in members.items() if errors(ss, optimal)]
    trees = {n: {x: grow(members[x], f["train"], optimal) for x in unsafe}
             for n, f in (("A", feats), ("A-pool", pool))}
    mdps = {n: tf.TestMDP(coarse, *t) for n, t in sides.items()}

    def refined(n: str, variant: str) -> dict:
        f = feats if variant == "A" else pool
        return {s: (x, leaf(trees[variant].get(x), f[n][s])) for s, x in mdps[n].x.items()}

    abstraction = {
        "r1c3": lambda n: mdps[n].x, "A": lambda n: refined(n, "A"),
        "A-pool": lambda n: refined(n, "A-pool"), "Ours": lambda n: x_ours[n]}
    info: dict = {"unsafe_in_r1c3": [str(x) for x in unsafe], "names": NAMES, "offline": {},
                  "questions": {str(x): str(t) for x, t in trees["A"].items()}}
    label = {}
    values = {}
    for n, f in abstraction.items():
        x = f("train")
        values[n] = mean_values(x, mdps["train"])
        size, bad = len(set(x.values())), unsafe_moves(x, optimal)
        zs = {s: evaluate(with_x(mdps[s], f(s)), values[n]) for s in ("train", *SETS)}
        info["offline"][n] = {"abstract_states": size, "unsafe": bad, "strict_zero_shot": zs}
        label[n] = f"{n} ({size} states, {bad} unsafe)"
        print(label[n], {s: (round(r["success_random"], 3), round(r["coverage"], 3))
                         for s, r in zs.items()}, flush=True)

    plan = [("Ours", "Ours", False, TAU), ("r1c3", "r1c3", False, TAU), ("A", "A", False, TAU),
            ("B", "r1c3", True, TAU), ("A+B", "A", True, TAU), ("A-pool", "A-pool", False, TAU),
            ("B random", "r1c3", True, TAU),
            ("B tau 0.5", "r1c3", True, 0.5), ("B tau 2", "r1c3", True, 2.0)]
    for s in SETS:
        mdps[s].acts = {k: dict(v) for k, v in mdps[s].acts.items()}
        SIDES[s] = (mdps[s], feats[s])
        for name, base, online, tau in plan:
            RUNS[(s, name)] = (abstraction[base](s), values[base], online, tau)
    jobs = [(s, name, mode, sd) for s in SETS for name, *_ in plan
            for mode in ("warm", "cold") for sd in SEEDS]
    got = {}
    with mp.get_context("fork").Pool(a.jobs) as pool_:
        for job, r in pool_.imap_unordered(one, jobs, chunksize=1):
            got[job] = r
            print(len(got), "/", len(jobs), *job, np.round(r[0][::10], 3).tolist(), "states",
                  r[1][0], "->", r[1][-1], flush=True)
    text = {**label, "B": "B: r1c3 + online splits", "A+B": "A + online splits"}
    curves = {"pickup": {s: {text.get(n, n): {m: [got[(s, n, m, sd)][0] for sd in SEEDS]
                                              for m in ("warm", "cold")} for n, *_ in plan}
                         for s in SETS}}
    saved = json.loads((OUT / "runs/few_shot/fewshot_picks.json").read_text())["curves"]["pickup"]
    for s in SETS:
        for m, n in ((m, n) for m in ("warm", "cold") for n in ("r1c3", "Ours")):
            old = next(v for k, v in saved[s].items() if k.startswith(n))[m]
            print(n, "reproduces fewshot_picks:", s, m,
                  np.allclose(old, curves["pickup"][s][label[n]][m]), flush=True)
    info["online"] = {f"{s}|{n}|{m}|{sd}": {"states": got[(s, n, m, sd)][1],
                                            "splits": got[(s, n, m, sd)][2]}
                      for s, n, m, sd in got if "B" in n}
    (out / "coarse_to_fine.json").write_text(json.dumps(info, indent=1, default=str))
    report({"pickup": {s: dict(list(r.items())[:5]) for s, r in curves["pickup"].items()}},
           list(tf.CHECKPOINTS), out, "Taxi pickup: refining the coarse r1c3",
           "Protocol of taxi_fewshot_picks; variants in reprel/rddl/taxi_coarse_to_fine.py. 5 seeds.")
    (out / "curves_all.json").write_text(json.dumps(curves))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
