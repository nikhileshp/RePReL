"""Zero-shot and few-shot comparison on the grid domains (``grid_domains``, ``grid_methods``).

    python -m reprel.rddl.grid_run select minigrid unlock 9     # D2L at k = 9 (DLPlan, python-sat)
    python -m reprel.rddl.grid_run eval minigrid unlock [jobs]  # every tabular method
    python -m reprel.rddl.grid_run grl minigrid unlock [jobs]   # GRL (Karia & Srivastava 2022)
    python -m reprel.rddl.grid_run table

Measure: the share of start states from which the operator finishes within twice the fewest steps
(exact, ``fewest_steps``), next to the share in the fewest steps, over 200 starts drawn from every
start of the test layouts. Zero-shot, as for Taxi, Box World and the planning domains: the available
abstract action with the best mean training Q*, ties at random (5 seeds); an abstract state not seen
in training fails. Few-shot: tabular Q-learning on the test layouts for 50,000 steps (epsilon 0.1,
alpha 0.1), warm from the training values or cold (every pair at the mean training value, as are
unseen pairs when warm), 5 seeds, the greedy policy scored every 5,000 steps.

With GRID_SAMPLED=1 in the environment, the training data are the transitions and the learned Q of
``grid_sampled`` instead of every reachable state and the exact Q*. D2L's features and Haiku's
candidates stay the selected ones; everything else is computed again. Results go to
results/<domain>/runs/few_shot, and those of the exact Q* to its folder exact_q.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections.abc import Callable, Hashable
from pathlib import Path

import numpy as np

from . import d2l_ilp as ilp
from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_propose as gp
from . import planning_d2l as d2
from . import planning_grl as grl
from .paths import ABSTRACTIONS, FEW_SHOT, LEARNED_Q, PROPOSALS, RESULTS, place
from .taxi_exact import GAMMA, TERMINAL_REWARD

SAMPLED = bool(os.environ.get("GRID_SAMPLED"))
CURVES = FEW_SHOT if SAMPLED else f"{FEW_SHOT}/exact_q"
TABLE = RESULTS / "studies/grid" / ("table.md" if SAMPLED else "table_exact_q.md")
OUT_PYTHON = RESULTS / "archive/grid_python"  # the same comparison on the original environments
SEEDS = (0, 1, 2, 3, 4)
STEPS, EVERY = 50_000, 5_000
ALPHA, EPSILON = 0.1, 0.1
N_STARTS = 200
ZERO_SHOT_ONLY = ("old_", "initial", "d2l_greedy")
EXCLUDED: set[tuple[str, str, str]] = set()  # (run, operator, candidate) that break Nick's rule


def d2l_file(name: str, op: str, k: int) -> Path:
    return place(name, f"{ABSTRACTIONS}/d2l", f"{name}_{op}_k{k}.json")


def starts_file(name: str, op: str, test: str) -> Path:
    return place(name, "runs/starts", f"{name}_{op}_{test.replace(' ', '_')}.json")


def proposer_runs(name: str) -> list[Path]:
    return sorted((RESULTS / name / PROPOSALS).glob("run*"))


def training(name: str, op: str) -> gm.Train:
    if SAMPLED:
        from .grid_sampled import saved
        return saved(name, op)
    g = gd.grid(name)
    return gm.Train(gd.Env(g, op, g.instances(op, "train")))


def test_env(name: str, op: str, set_name: str) -> gd.Env:
    g = gd.grid(name)
    return gd.Env(g, op, g.instances(op, set_name))


def test_starts(env: gd.Env, path: Path) -> list[tuple[int, int]]:
    """N_STARTS start members with their fewest steps (saved); starts from which the operator cannot
    finish are left out."""
    if path.exists():
        saved = json.loads(path.read_text())
        return [(m, n) for m, n in saved["starts"]]
    order = np.random.default_rng(0).permutation(len(env.starts))
    out, dropped = [], 0
    for k in order:
        n = gd.fewest_steps(env, env.starts[k])
        if n is None:
            dropped += 1
            continue
        out.append((env.starts[k], n))
        if len(out) == N_STARTS:
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"starts": out, "left_out": dropped, "of": len(env.starts)}))
    return out


# ------------------------------------------------------------------ D2L selection
def min_cost(train: gm.Train, p: gm.Pool, cost: list[int], seconds: float, log: Callable) -> dict:
    """D2L's weighted MaxSAT, solved as the integer program used for Taxi (``d2l_ilp``). Transitions
    that no feature of the pool separates are left out. If the optimum is not proven within
    ``seconds``, the greedy cover (which separates everything too) is returned as STOPPED."""
    code, cls = d2.unique_rows(3 * p.nz[train.row_m] + p.chg)
    key = cls * len(train.actions) + train.row_name
    u, inv = np.unique(key, return_inverse=True)
    good, bad = (np.bincount(inv, weights=w) > 0 for w in (train.row_opt, ~train.row_opt))
    mixed = good & bad
    stats = {"pool": len(cost), "transition_classes": len(u), "exact": not mixed.any(),
             "share_of_rows": float(mixed[inv].mean())}
    if mixed.all():
        return {**stats, "status": "UNSAT"}
    u, good = u[~mixed], good[~mixed]
    goal = d2.unique_rows((p.dst[train.row_next == gd.SUCCESS] != 0).astype(np.int8))[0] != 0
    live = d2.unique_rows(p.nz)[0] != 0
    args = (code[u // len(train.actions)], u % len(train.actions), good, goal, live, cost)
    cover = ilp.select(*args, deadline=1.0, skip_inseparable=True, log=log, warm_seconds=seconds)
    res = ilp.select(*args, deadline=time.time() + seconds, skip_inseparable=True, log=log)
    if res["status"] != "OPTIMUM":
        res = {**res, "chosen": cover["chosen"], "cost": cover["cost"],
               "unseparated": cover["unseparated"], "lower_bound": res["cost"]}
    if res.get("goal_states_left_out") or res.get("nongoal_states_left_out"):
        stats["exact"] = False
    res.pop("left_out", None)
    return {**stats, **res}


def select(name: str, op: str, k: int, seconds: float = 600) -> None:
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True)  # noqa: E731
    train = training(name, op)
    dl = gm.DL(train)
    p = gm.pool(dl, train, k, log=log)
    cost = [f.compute_complexity() for f in p.feats]
    names = [str(f) for f in p.feats]
    res: dict = {"k": k, "train_states": train.n, "pool": len(names), "pool_names": names,
                 "all_features": d2._score(train, p, list(range(len(names))))}
    path = d2l_file(name, op, k)
    log(f"all features: {res['all_features']}")
    path.write_text(json.dumps(res, indent=1))  # the pool takes long: keep it if the search fails

    def save(key: str, cols: list[int], extra: dict) -> None:
        r = d2._score(train, p, cols)
        res[key] = {"features": [names[c] for c in cols], "complexity": [cost[c] for c in cols],
                    "uncovered": r[0], "abstract_states": r[1], "unsafe": r[2], **extra}
        log(f"{key}: {json.dumps(res[key])}")
        path.write_text(json.dumps(res, indent=1))

    sat = min_cost(train, p, cost, seconds, log)
    if "chosen" in sat:
        save("maxsat", sat.pop("chosen"), {"maxsat": sat})
    else:
        res["maxsat"] = {"maxsat": sat}
        path.write_text(json.dumps(res, indent=1))
    save("greedy", d2.greedy(train, p, max_steps=14, log=log), {})


# ------------------------------------------------------------------ scoring one abstraction
class Values:
    """Mean training Q* of every (abstract state, abstract action); the pairs of test members."""

    def __init__(self, train: gm.Train, code: gm.CodeFn) -> None:
        self.code, self.ids = code, {}
        rows = []
        for m in range(train.n):
            x, bs = code(train.env, m)
            rows += [self._id(x, b) for b in bs]
        n = np.bincount(rows)
        self.q0 = np.bincount(rows, weights=train.row_q) / n
        self.default = float(self.q0.mean())
        self.seen = len(self.ids)
        self._pairs: dict[tuple[int, int], list[int]] = {}

    def _id(self, x: Hashable, b: Hashable) -> int:
        return self.ids.setdefault((x, b), len(self.ids))

    def pairs(self, env: gd.Env, m: int) -> list[int]:
        key = (id(env), m)
        if key not in self._pairs:
            x, bs = self.code(env, m)
            self._pairs[key] = [self._id(x, b) for b in bs]
        return self._pairs[key]


def rollout(env: gd.Env, m: int, fewest: int, best: Callable[[int], list[int]],
            rng: random.Random) -> tuple[bool, bool, bool]:
    """(within twice the fewest steps, in the fewest, stopped in an unseen abstract state)."""
    for t in range(1, 2 * fewest + 1):
        rows = best(m)
        if not rows:
            return False, False, True
        m = env.rows(m)[rng.choice(rows)][1]
        if m < 0:
            return m == gd.SUCCESS, m == gd.SUCCESS and t == fewest, False
    return False, False, False


def share(env: gd.Env, starts: list[tuple[int, int]], best: Callable[[int], list[int]],
          seeds: tuple[int, ...]) -> dict[str, float]:
    out = [rollout(env, m, n, best, random.Random(1000 * s + k))
           for s in seeds for k, (m, n) in enumerate(starts)]
    return dict(zip(("twice", "optimal", "unseen"), np.round(np.mean(out, 0), 4).tolist(),
                    strict=True))


def zero_shot(v: Values, env: gd.Env, starts: list[tuple[int, int]]) -> dict[str, float]:
    memo: dict[int, list[int]] = {}

    def best(m: int) -> list[int]:
        if m not in memo:
            q = [round(v.q0[p], 9) if p < v.seen else None for p in v.pairs(env, m)]
            top = max((x for x in q if x is not None), default=None)
            memo[m] = [] if top is None else [r for r, x in enumerate(q) if x == top]
        return memo[m]

    return share(env, starts, best, SEEDS)


def curve(v: Values, env: gd.Env, starts: list[tuple[int, int]], warm: bool, seed: int
          ) -> list[float]:
    q: dict[int, float] = dict(enumerate(v.q0.tolist())) if warm else {}
    get, default = q.get, v.default
    rng = random.Random(seed)

    def best(m: int) -> list[int]:
        vals = [round(get(p, default), 9) for p in v.pairs(env, m)]
        top = max(vals, default=None)
        return [r for r, x in enumerate(vals) if x == top]

    out = [share(env, starts, best, (seed,))["twice"]]
    episodes = [m for m in env.starts if env.rows(m)]  # an agent that cannot act learns nothing
    s, left = rng.choice(episodes), env.dom.max_steps
    for step in range(1, STEPS + 1):
        ps = v.pairs(env, s)
        if rng.random() < EPSILON:
            p = rng.choice(sorted(set(ps)))
        else:
            top = max(get(k, default) for k in ps)
            p = rng.choice(sorted({k for k in ps if get(k, default) == top}))
        r = rng.choice([r for r, k in enumerate(ps) if k == p])
        j = env.outcome(env.rows(s)[r][1])
        target = env.reward(s, r) + (
            TERMINAL_REWARD if j == gd.SUCCESS else -TERMINAL_REWARD if j == gd.FAILURE else
            GAMMA * max(get(k, default) for k in v.pairs(env, j)))
        old = get(p, default)
        q[p] = old + ALPHA * (target - old)
        left -= 1
        s, left = (j, left) if j >= 0 and left else (rng.choice(episodes), env.dom.max_steps)
        if step % EVERY == 0:
            out.append(share(env, starts, best, (seed,))["twice"])
    return out


# ------------------------------------------------------------------ every method of one operator
def haiku_runs(name: str, op: str) -> dict[str, dict]:
    """The selected candidate of every finished proposer run (``grid_propose.history``). "old_*":
    the runs that saw the original environments' actions (north, forward, pickup without object);
    their features are given these names for the RDDL actions. With GRID_SAMPLED, each run's
    candidate is the one picked on the sampled data (``grid_sampled.check``, run it first); Gold
    Miner's proposer was scored on the sampled data already."""
    out = {}
    picks = {}
    if SAMPLED and name != "goldminer":
        done = json.loads(place(name, LEARNED_Q, f"check_{name}_{op}_s0.json").read_text())["runs"]
        picks = {r: v["sampled"]["candidate"] for r, v in done.items()}

    def selected(hist: list[dict], run: str) -> dict:
        if not picks:
            return hist[0]
        return next(h for h in hist if f"r{h['round']}c{h['index']}" == picks[run])
    for d in sorted((OUT_PYTHON / "haiku").glob("run*")):
        hist = [h for h in gp.history(d, f"{name}_{op}") if "error" not in h["result"]]
        if hist:
            h = selected(hist, f"old {d.name}")
            h["cand"]["actions"] = "python"
            out[f"old_{d.name.removeprefix('run')}"] = h
    for d in proposer_runs(name):
        hist = [h for h in gp.history(d, f"{name}_{op}") if "error" not in h["result"]
                and (d.name, f"{name}_{op}", f"r{h['round']}c{h['index']}") not in EXCLUDED]
        if hist:
            out[f"haiku_{d.name.removeprefix('run')}"] = selected(hist, d.name)
    return out


def methods(name: str, op: str, train: gm.Train, skip: set[str], log: Callable):  # noqa: ANN201
    """(method, description, code) of every method not in ``skip``."""
    if "none" not in skip:
        yield ("none", *gm.ground_method())
    if "expert" not in skip and (e := gm.expert_method(train)):
        yield ("expert", *e)
    if not {"initial", "refined"} <= skip:
        for n, r in gm.lifted_methods(train, log=log).items():
            yield (n, *r)
    if "rules" not in skip:
        yield ("rules", *gm.rule_method(train, log=log))
    dl = None
    for k in (5, 9):
        f = d2l_file(name, op, k)
        saved = json.loads(f.read_text()) if f.exists() else {}
        for kind in ("maxsat", "greedy"):
            if "features" not in saved.get(kind, {}) or f"d2l_{kind}_k{k}" in skip:
                continue
            dl = dl or gm.DL(train)
            feats = saved[kind]["features"]
            yield (f"d2l_{kind}_k{k}", {"phi": feats, "psi": ["name", "sign of each change"],
                                        **{x: saved[kind][x] for x in ("maxsat",)
                                           if x in saved[kind]}},
                   gm.dl_code(dl, feats))
    for n, h in haiku_runs(name, op).items():
        if n not in skip:
            yield (n, {"phi": [f["name"] for f in h["cand"].get("phi", [])],
                       "psi": ["name", *(f["name"] for f in h["cand"].get("psi", []))],
                       "candidate": f"r{h['round']}c{h['index']}"}, gp.candidate_code(h["cand"]))


JOBS: dict  # set before the fork: method -> Values, test set -> (Env, starts)


def _job(j: tuple[str, str, bool, int]) -> tuple[tuple, list[float]]:
    n, t, warm, seed = j
    return j, curve(JOBS[n], *JOBS[t], warm, seed)


def evaluate(name: str, op: str, jobs: int, few_shot: bool = True) -> None:
    """Scores the methods that the operator's result file does not have yet."""
    global JOBS
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True)  # noqa: E731
    path = place(name, CURVES, f"{name}_{op}.json")
    res = json.loads(path.read_text()) if path.exists() else {
        "domain": name, "operator": op, "steps": list(range(0, STEPS + 1, EVERY)), "methods": {}}
    train = training(name, op)
    res["train_states"] = train.n
    tests = {}
    for t in gd.grid(name).tests:
        env = test_env(name, op, t)
        saved = starts_file(name, op, t)
        tests[t] = (env, test_starts(env, saved))
    log(f"{name} {op}: {train.n} training states, starts "
        f"{ {t: (len(s), float(np.mean([n for _, n in s]))) for t, (_, s) in tests.items()} }")
    if "random" not in res["methods"]:
        res["methods"]["random"] = {"test": {
            t: {"zero_shot": share(e, s, lambda m, e=e: list(range(len(e.rows(m)))), SEEDS)}
            for t, (e, s) in tests.items()}}
    JOBS = dict(tests)
    new = []
    for n, info, code in methods(name, op, train, set(res["methods"]), log):
        bad = train.score(code)
        v = JOBS[n] = Values(train, code)
        r = res["methods"][n] = {**info, "uncovered": bad[0], "abstract_states": bad[1],
                                 "unsafe": bad[2], "test": {}}
        for t, (env, starts) in tests.items():
            r["test"][t] = {"zero_shot": zero_shot(v, env, starts)}
        new.append(n)
        log(f"{n}: {bad} { {t: x['zero_shot'] for t, x in r['test'].items()} }")
        path.parent.mkdir(parents=True, exist_ok=True)
    if few_shot:
        new = [n for n in new if not n.startswith(ZERO_SHOT_ONLY)]
        todo = [(n, t, w, sd) for n in new for t in tests for w in (True, False) for sd in SEEDS]
        # a fresh process per curve: the test states it meets are freed with it
        with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
            for (n, t, w, sd), c in pool.imap_unordered(_job, todo):
                res["methods"][n]["test"][t].setdefault("warm" if w else "cold", {})[sd] = c
        for n in new:
            last = {t: [round(float(np.mean([c[-1] for c in x[w].values()])), 3)
                        for w in ("warm", "cold")] for t, x in res["methods"][n]["test"].items()}
            log(f"{n} after {STEPS} steps: {last}")
    path.write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------ GRL
class Inputs:
    """GRL's inputs of a member's rows: the k = 9 features' values over their training maximum
    and its action's fixed-size description (``Env.lifted``)."""

    def __init__(self, train: gm.Train, names: list[str]) -> None:
        self.dl = gm.DL(train)
        fac = self.dl.factory
        self.feats = [fac.parse_boolean(n) if n.startswith("b_") else fac.parse_numerical(n)
                      for n in names]
        self.scale = np.ones(len(names), np.float32)
        kinds = sorted({a for m in range(train.n) for a in train.env.lifted_rows(m)}, key=str)
        self.kind = {a: k for k, a in enumerate(kinds)}
        self.size = len(self.feats) + len(kinds)
        self._memo: dict[tuple[int, int], np.ndarray] = {}
        raw = np.stack([self.state(train.env, m) for m in range(train.n)])
        self.scale = np.maximum(raw.max(0), 1)
        self._memo = {(id(train.env), m): x / self.scale for m, x in enumerate(raw)}

    def state(self, env: gd.Env, m: int) -> np.ndarray:
        key = (id(env), m)
        if key not in self._memo:
            if len(self._memo) % 500 == 0:  # DLPlan's cache of every state takes gigabytes
                self.dl.cache = self.dl.dc.DenotationsCaches()
            s = self.dl.state(env, *env.members[m])
            self._memo[key] = np.array([int(f.evaluate(s, self.dl.cache)) for f in self.feats],
                                       np.float32) / self.scale
        return self._memo[key]

    def rows(self, env: gd.Env, m: int) -> np.ndarray:
        """[action, input]; an action kind not seen in training has no name input."""
        x, acts = self.state(env, m), env.lifted_rows(m)
        out = np.zeros((len(acts), self.size), np.float32)
        out[:, :len(x)] = x
        for r, a in enumerate(acts):
            if a in self.kind:
                out[r, len(x) + self.kind[a]] = 1
        return out


def grl_learn(inp: Inputs, env: gd.Env, net: grl.MLP, seed: int,
              starts: list[tuple[int, int]] | None, episodes: list[int]) -> list[float]:
    """GRL's abstract TD as in ``planning_grl.learn``: a table over ground rows whose missing
    entries read the network, refit every 2,500 steps on the last 20,000 entries. With ``starts``,
    the greedy policy's share within twice the fewest steps every EVERY steps."""
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    table: dict[tuple[int, int], float] = {}
    cache: dict[int, list[float]] = {}

    def q(m: int) -> list[float]:
        if m not in cache:
            cache[m] = net.predict(inp.rows(env, m)).tolist()
            for r in range(len(cache[m])):
                if (m, r) in table:
                    cache[m][r] = table[m, r]
        return cache[m]

    def best(m: int) -> list[int]:
        v = np.round(q(m), 9)
        return np.flatnonzero(v == v.max(initial=-np.inf)).tolist()

    out = [share(env, starts, best, (seed,))["twice"]] if starts else []
    episodes = [m for m in episodes if env.rows(m)]
    s, left = rng.choice(episodes), env.dom.max_steps
    for step in range(1, STEPS + 1):
        v = q(s)
        r = rng.randrange(len(v)) if rng.random() < EPSILON else max(range(len(v)),
                                                                     key=v.__getitem__)
        j = env.outcome(env.rows(s)[r][1])
        target = env.reward(s, r) + (TERMINAL_REWARD if j == gd.SUCCESS else
                                   -TERMINAL_REWARD if j == gd.FAILURE else GAMMA * max(q(j)))
        v[r] += ALPHA * (target - v[r])
        table.pop((s, r), None)
        table[s, r] = v[r]
        left -= 1
        s, left = (j, left) if j >= 0 and left else (rng.choice(episodes), env.dom.max_steps)
        if step % grl.REFIT == 0:
            keys = list(table)[-grl.REPLAY:]
            x = np.stack([inp.rows(env, m)[k] for m, k in keys])
            net.fit(x, np.array([table[k] for k in keys]), nrng)
            cache.clear()
        if starts and step % EVERY == 0:
            out.append(share(env, starts, best, (seed,))["twice"])
    return out


GRL: tuple  # set before the fork: Inputs, Train, 200 training starts, test set -> (Env, starts)


def _grl_seed(seed: int) -> tuple[int, dict]:
    inp, train, on_train, tests = GRL
    net = grl.MLP(inp.size, np.random.default_rng(seed))
    fit = grl_learn(inp, train.env, net, seed, on_train, train.episodes())
    res: dict = {"train": fit}
    for t, (env, starts) in tests.items():
        memo: dict[int, list[int]] = {}

        def best(m: int, env: gd.Env = env, memo: dict = memo) -> list[int]:
            if m not in memo:
                v = np.round(net.predict(inp.rows(env, m)), 9)
                memo[m] = np.flatnonzero(v == v.max(initial=-np.inf)).tolist()
            return memo[m]

        res[t] = {"zero_shot": share(env, starts, best, (seed,)),
                  "warm": grl_learn(inp, env, net.copy(), seed, starts, env.starts)}
        print(seed, t, res[t], flush=True)
    return seed, res


def run_grl(name: str, op: str, jobs: int) -> None:
    global GRL
    train = training(name, op)
    names = json.loads(d2l_file(name, op, 9).read_text())["pool_names"]
    tests = {}
    for t in gd.grid(name).tests:
        env = test_env(name, op, t)
        saved = starts_file(name, op, t)
        tests[t] = (env, test_starts(env, saved))
    pick = np.random.default_rng(0).permutation(train.n)[:N_STARTS].tolist()
    on_train = [(m, n) for m in pick if (n := gd.fewest_steps(train.env, m)) is not None]
    GRL = (Inputs(train, names), train, on_train, tests)
    path = place(name, f"{CURVES}/grl", f"{name}_{op}.json")
    out: dict = {"k": 9, "inputs": GRL[0].size, "seeds": {}}
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for seed, r in pool.imap_unordered(_grl_seed, SEEDS):
            out["seeds"][seed] = r
            path.write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------- one table
LABELS = [("d2l_maxsat_k9", "D2L k=9"), ("d2l_maxsat_k5", "D2L k=5"), ("grl", "GRL"),
          ("rules", "Fixed rule list (no LLM)"), ("refined", "Refine only"),
          ("initial", "Initialize only"), ("expert", "Expert-written"), ("none", "No abstraction"),
          ("random", "Random actions"), ("d2l_greedy_k9", "D2L k=9 (greedy)"),
          ("d2l_greedy_k5", "D2L k=5 (greedy)")]


def table() -> str:
    """Every finished operator as Markdown, the mean over seeds (Haiku: over runs and seeds)."""
    def cell(xs: list[float]) -> str:
        return f"{np.mean(xs):.2f}" if xs else ""

    def last(ms: list[dict], t: str, key: str) -> list[float]:
        return [c[-1] for m in ms for c in m["test"][t].get(key, {}).values()]

    out = [f"Share of {N_STARTS} starts from which the operator finishes within twice the fewest "
           f"steps. Zero-shot: no learning on the new map. Few-shot: after {STEPS // 1000}k "
           "Q-learning steps there, from the training values (warm) or from nothing (cold). "
           f"{len(SEEDS)} seeds; Haiku: mean of its runs, each with {len(SEEDS)} seeds. "
           "Unsafe: abstract states whose members share no optimal abstract action."]
    for name in gd.NAMES:
        for op in [o for d, o in gd.OPS if d == name]:
            path = place(name, CURVES, f"{name}_{op}.json")
            if not path.exists():
                continue
            res = json.loads(path.read_text())
            ms = res["methods"]
            grl_path = place(name, f"{CURVES}/grl", f"{name}_{op}.json")
            nets = (list(json.loads(grl_path.read_text())["seeds"].values())
                    if grl_path.exists() else [])
            haiku = [m for n, m in ms.items() if n.startswith("haiku_")]
            out += ["", f"## {name}: {op} ({res['train_states']:,} training states)", "",
                    "| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | "
                    "Few-shot warm | Few-shot cold |", "|---|---|---|---|---|---|---|"]
            for t in gd.grid(name).tests:
                for key, label in [("haiku", f"Ours (Haiku, {len(haiku)} runs)"), *LABELS]:
                    if key == "grl":
                        if nets:
                            out.append(f"| {t} | {label} ({len(nets)} seeds) | | "
                                       f"{cell([r[t]['zero_shot']['twice'] for r in nets])} | | "
                                       f"{cell([r[t]['warm'][-1] for r in nets])} | |")
                        continue
                    group = haiku if key == "haiku" else [ms[key]] if key in ms else []
                    if not group:
                        continue
                    if "exact" in (sat := group[0].get("maxsat", {})) and not sat["exact"]:
                        label += f" (approximate, {sat['share_of_rows']:.1%} left out)"
                    size = ", ".join(f"{m['abstract_states']:,} ({m['unsafe']})" for m in group
                                     if "abstract_states" in m)
                    zs = [m["test"][t]["zero_shot"] for m in group]
                    out.append(f"| {t} | {label} | {size} | {cell([z['twice'] for z in zs])} | "
                               f"{cell([z['unseen'] for z in zs])} | {cell(last(group, t, 'warm'))}"
                               f" | {cell(last(group, t, 'cold'))} |")
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if argv[0] == "select":
        select(argv[1], argv[2], int(argv[3]))
    elif argv[0] == "eval":
        evaluate(argv[1], argv[2], int(argv[3]) if len(argv) > 3 else 4)
    elif argv[0] == "grl":
        run_grl(argv[1], argv[2], int(argv[3]) if len(argv) > 3 else 4)
    elif argv[0] == "table":
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
