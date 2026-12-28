"""Expert-written and no abstraction for the planning domains, and few-shot curves of
every tabular abstraction on the larger instances.

    python -m reprel.rddl.planning_practice blocksworld put_on [jobs]
    python -m reprel.rddl.planning_practice table

(DLPlan must be importable, see ``planning_d2l``; run ``planning_d2l`` first.)

Expert-written: the atoms an expert would list for the operator as D-FOCI statements (Kokel et al.,
ICAPS 2021), in the form used for Taxi: atoms about the operator's parameters and the objects next
to them, with cities and rods by name (as Taxi's cells are). Published statements do not exist for
these domains; these were not written by a domain expert, and were written on Dec 22, 2026, after the
no-LLM and Haiku results were known.

Few-shot is the protocol of ``taxi_fewshot``: tabular Q-learning over (abstract state, abstract
action) on the larger instance, epsilon 0.1, alpha 0.1, gamma 0.99, episodes from where the operator
starts in the plan of a freshly reset problem (``planning_starts``), up to MAX_STEPS steps, 50,000
environment steps. Warm starts from the mean training Q* of each pair, a pair not seen in training
at the mean of all training values; cold starts every pair there. So step 0 of a warm curve is not
strict zero-shot, where an unseen abstract state fails. The greedy policy (ties at random) is scored
from 2,000 of the same operator starts: ``success`` within MAX_STEPS, ``twice`` within twice the
fewest steps from that state. The third and fourth numbers of a curve are the same two from up to
2,000 uniformly sampled states, most of which the learner never starts from.
Training values are the Q* learned from sampled transitions (``planning_sampled``, run it first), in
the states kept there; the unsafe counts are over the same states. Each proposer run's candidate is
the one picked on them (``planning_sampled check``). The features of refinement,
the rule list and D2L were chosen with the exact Q* and are not chosen again here.
"random" takes uniformly random actions: it reaches beta often when the step limit is long (Hanoi).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys

import numpy as np

from . import planning_eval as pe
from . import planning_features as pf
from . import planning_haiku_table as ht
from . import planning_propose as pp
from . import planning_starts as ps
from .paths import ABSTRACTIONS, FEW_SHOT, LEARNED_Q, RESULTS, ZERO_SHOT, place
from .taxi_exact import GAMMA, TERMINAL_REWARD

STEPS, EVERY, SEEDS = 50_000, 1_000, (0, 1, 2, 3, 4)
ALPHA, EPSILON, SAMPLE = 0.1, 0.1, 2_000
SETS = {"blocksworld": ["blocks6"], "hanoi": ["disks6", "disks7"], "logistics": ["c4b3", "c6b4"]}

_BLOCK_ROLE = ('def g(s, P, a):\n'
               '    names = {v: k for k, v in P.items()}\n'
               '    return tuple(names.get(x, "other") for x in a["args"])')
_ON_X = ('def g(s, P, a):\n'
         '    x = a["args"][0]\n'
         '    y = a["args"][1] if len(a["args"]) > 1 else None\n'
         '    return (x == P["X"], s["below"][x] == P["X"], y == P["X"])')
_CITY = ('def g(s, P, a):\n'
         '    x = a["args"][0]\n'
         '    return x if a["name"] in ("drive", "dock", "undock") else x == P["B"]')
EXPERT: dict[str, dict[str, dict[str, str]]] = {
    "clear": {"phi": {
        "holding(Z)": 'def f(s, P):\n    return s["holding"] is not None',
        "on(Z,X), clear(Z)":
            'def f(s, P):\n    return any(s["below"][z] == P["X"] for z in s["clear"])'},
        "psi": {"role, on(arg,X)": _ON_X}},
    "put_on": {"phi": {
        "holding(X), holding(Y), holding(Z)": 'def f(s, P):\n    h = s["holding"]\n'
            '    return (h == P["X"], h == P["Y"], h is not None)',
        "clear(X)": 'def f(s, P):\n    return P["X"] in s["clear"]',
        "clear(Y)": 'def f(s, P):\n    return P["Y"] in s["clear"]',
        "on-table(X)": 'def f(s, P):\n    return s["below"][P["X"]] == "table"'},
        "psi": {"role": _BLOCK_ROLE}},
    "move_disk": {"phi": {
        "on-rod(D)": 'def f(s, P):\n    return s["rod"][P["D"]]',
        "R": 'def f(s, P):\n    return P["R"]',
        "on-rod(E,on-rod(D)), smaller(E,D)":
            'def f(s, P):\n    z = s["size"]\n    return any(s["rod"][e] == s["rod"][P["D"]] '
            'and z[e] < z[P["D"]] for e in z)',
        "on-rod(E,R), smaller(E,D)":
            'def f(s, P):\n    z = s["size"]\n    return any(s["rod"][e] == P["R"] '
            'and z[e] < z[P["D"]] for e in z)'},
        "psi": {"role, rod":
                'def g(s, P, a):\n    return (a["args"][0] == P["D"], a["args"][1])'}},
    "load": {"phi": {
        "at(truck)": 'def f(s, P):\n    return s["truck"]',
        "at(B)": 'def f(s, P):\n    return s["box"][P["B"]]',
        "docked": 'def f(s, P):\n    return s["docked"]',
        "in(Z)": 'def f(s, P):\n    return s["loaded"] is not None'},
        "psi": {"city or role": _CITY}},
    "deliver": {"phi": {
        "at(truck)": 'def f(s, P):\n    return s["truck"]',
        "dest(B)": 'def f(s, P):\n    return s["dest"][P["B"]]',
        "docked": 'def f(s, P):\n    return s["docked"]'},
        "psi": {"city or role": _CITY}},
}


def expert(op_name: str) -> dict:
    return {k: [{"name": n, "code": c} for n, c in v.items()] for k, v in EXPERT[op_name].items()}


# ------------------------------------------------------------------ codes of every method
class Methods:
    """Shared (train, test) codes per method and test set: ``codes[method, set] = (x, b)``, each
    a (train, test) pair, and the training data they refer to."""

    def __init__(self, dom_name: str, op_name: str) -> None:
        from . import planning_d2l as d2
        from . import planning_sampled as sq  # it imports this module

        self.train, self.tests = d2.load(dom_name, op_name)
        self.tests = {t: self.tests[t] for t in SETS[dom_name]}
        self.codes: dict[tuple[str, str], tuple[tuple, tuple]] = {}
        train = self.train
        self.learned = sq.saved(dom_name, op_name, train)
        self.starts = {t: ps.starts(d) for t, d in self.tests.items()}
        cands = self.cands = {"expert": (expert(op_name), False)}
        self.runs: dict[str, str] = {}
        result = f"{dom_name}_{op_name}.json"
        picks = json.loads(place(dom_name, LEARNED_Q, f"check_{result}").read_text())
        for kind, dirs in ht.runs(op_name).items():
            banned = set(ht.EXCLUDED)
            for i, d in enumerate(dirs):
                name = picks[f"{kind} {d.name}"]["sampled"]["candidate"]
                h = next(h for h in ht.allowed_first(d, op_name, banned)[1] if ht.name(h) == name)
                cands[f"haiku_{kind}_{i}"] = (h["cand"], kind == "disguised")
                self.runs[f"haiku_{kind}_{i}"] = f"{d.name} {ht.name(h)}"
        tr = {n: pp.values(train, c, hide)[:2] for n, (c, hide) in cands.items()}
        for t, data in self.tests.items():
            for n, (c, hide) in cands.items():
                x, b, _ = pp.values(data, c, hide)
                self.codes[n, t] = (tuple(pp._code(tr[n][0], x)), tuple(pp._code(tr[n][1], b)))
            ground = [[(str(op), inst, i) for op, inst, i in d.members] for d in (train, data)]
            self.codes["none", t] = (tuple(pp._code(*ground)),
                                     tuple(pp._code(train.actions, data.actions)))
        pe.run(dom_name, op_name, self._from_eval)
        full = json.loads(place(dom_name, ZERO_SHOT, result).read_text())["methods"]["rules"]
        sets = {None: pf.Concepts(train).all()}
        for t, data in self.tests.items():
            sets[t] = pf.Concepts(data).all()
            x = pf.codes(*([pf.state_feature(d, n, sets[k]) for n in full["phi"]]
                           for d, k in ((train, None), (data, t))), train.n, data.n)
            b = pf.codes(*([d.row_name, *(pf.action_feature(d, n, sets[k])
                                          for n in full["psi"] if n != "name")]
                           for d, k in ((train, None), (data, t))),
                         len(train.row_m), len(data.row_m))
            self.codes["rules", t] = (x, b)
        saved = json.loads(place(dom_name, d2.D2L, result).read_text())["methods"]
        for n, r in saved.items():
            if "psi" in r:
                for t, data in self.tests.items():
                    self.codes[n, t] = d2.static_codes(train, data, r["phi"], r["psi"])
            if "features" not in r:
                continue
            feats = d2.parse(dom_name, op_name, r["features"])
            cols = list(range(len(feats)))
            x, b = d2.Values(train, feats).codes(cols)
            for t, data in self.tests.items():
                xt, bt = d2.Values(data, feats).codes(cols)
                self.codes[n, t] = (
                    pf.codes(x, xt, train.n, data.n),
                    pf.codes([train.row_name, *b], [data.row_name, *bt], len(train.row_m),
                             len(data.row_m)))

    def _from_eval(self, name: str, t: str, x: tuple, b: tuple) -> None:
        if t in self.tests:
            self.codes[name, t] = (x, b)

    def scores(self, name: str, t: str) -> dict:
        x, b = self.codes[name, t]
        x, b, d = (x[0][self.learned.keep], x[1]), (b[0][self.learned.rows], b[1]), self.learned
        bad = pf.failing(pf.ids([x[0]], d.n), pf.pairs(d, pf.ids([b[0]], len(d.row_m))))
        return {"abstract_states": bad[1], "unsafe": bad[2],
                "zero_shot": pe.evaluate(d, self.tests[t], x, b),
                "zero_shot_starts": self._from_starts(t, x, b)}

    def _from_starts(self, t: str, x: tuple, b: tuple) -> dict:
        data, at = self.tests[t], sample(self.starts[t])
        r = pf.zero_shot(self.learned, data, x[0], b[0], x[1], b[1], starts=at)
        return {k: round(float(v.mean()), 4) for k, v in r.items()}


# ------------------------------------------------------------------ Q-learning on a test set
M: Methods  # set before the fork


KEYS = ("success", "twice")


def sample(starts: np.ndarray, seed: int = 0) -> np.ndarray:
    """SAMPLE of the operator starts, repetitions kept."""
    return np.random.default_rng(seed).choice(starts, SAMPLE)


def curve(job: tuple[str, str, str, int], learned: dict | None = None
          ) -> tuple[tuple, list[list[float]]]:
    """``learned``: gets the value of every row, before and after learning, and the rows whose
    pair was seen in training."""
    name, t, mode, seed = job
    train, data = M.learned, M.tests[t]
    (x_tr, x_te), (b_tr, b_te) = M.codes[name, t]
    x_tr, b_tr = x_tr[train.keep], b_tr[train.rows]
    nb = int(max(b_tr.max(), b_te.max())) + 1
    k_tr, k_te = x_tr[train.row_m] * nb + b_tr, x_te[data.row_m] * nb + b_te
    u, inv = np.unique(np.concatenate([k_tr, k_te]), return_inverse=True)
    tot = np.bincount(inv[:len(k_tr)], weights=train.row_q, minlength=len(u))
    cnt = np.bincount(inv[:len(k_tr)], minlength=len(u))
    seen = cnt > 0
    default = float((tot[seen] / cnt[seen]).mean())
    q = np.full(len(u), default)
    if mode == "warm":
        q[seen] = tot[seen] / cnt[seen]
    key = inv[len(k_tr):]
    Q, K = q.tolist(), key.tolist()
    first = np.searchsorted(data.row_m, np.arange(data.n + 1)).tolist()
    nxt = data.row_next.tolist()
    limit = pf.MAX_STEPS[data.dom.name]
    rng = random.Random(seed)
    begin, at = M.starts[t].tolist(), sample(M.starts[t], seed)
    anywhere = np.random.default_rng(seed).choice(data.n, min(SAMPLE, data.n), replace=False)

    def success() -> list[float]:
        val = np.round(np.array(Q)[key], 9)
        both = [pf.rollouts(data, val, 1, x) for x in (at, anywhere)]
        return [round(float(r[k].mean()), 4) for r in both for k in KEYS]

    out, s, left = [success()], rng.choice(begin), limit
    for step in range(1, STEPS + 1):
        lo, hi = first[s], first[s + 1]
        keys = K[lo:hi]
        if rng.random() < EPSILON:
            k = rng.choice(sorted(set(keys)))
        else:
            vals = [Q[k] for k in keys]
            top = max(vals)
            k = rng.choice([k for k, v in zip(keys, vals, strict=True) if v == top])
        j = nxt[rng.choice([r for r in range(lo, hi) if K[r] == k])]
        target = -0.1 + (TERMINAL_REWARD if j == -1 else -TERMINAL_REWARD if j == -2 else
                         GAMMA * max(Q[c] for c in K[first[j]:first[j + 1]]))
        Q[k] += ALPHA * (target - Q[k])
        left -= 1
        s, left = (j, left) if j >= 0 and left else (rng.choice(begin), limit)
        if step % EVERY == 0:
            out.append(success())
    if learned is not None:
        learned.update(before=q[key], after=np.array(Q)[key], seen=seen[key])
    return job, out


def run(dom_name: str, op_name: str, jobs: int, only_new: bool = False) -> None:
    """``only_new`` keeps the methods already in the result file and runs the others."""
    global M
    path = place(dom_name, FEW_SHOT, f"{dom_name}_{op_name}.json")
    old = json.loads(path.read_text())["methods"] if only_new else {}
    M = Methods(dom_name, op_name)
    res: dict = {"domain": dom_name, "operator": op_name, "steps": list(range(0, STEPS + 1, EVERY)),
                 "seeds": len(SEEDS), "haiku_runs": M.runs, "methods": {}}
    for n, t in M.codes:
        if n in old:
            res["methods"][n] = old[n]
            continue
        res["methods"].setdefault(n, {})[t] = M.scores(n, t)
        print(n, t, res["methods"][n][t], flush=True)
    for t, data in M.tests.items():
        r = pf.rollouts(data, np.zeros(len(data.row_m)))
        res["methods"].setdefault("random", {})[t] = {
            "abstract_states": 0, "unsafe": 0,
            "zero_shot": {k: round(float(v.mean()), 4) for k, v in r.items()},
            "zero_shot_starts": {k: round(float(v[sample(M.starts[t])].mean()), 4)
                                 for k, v in r.items()}}
    todo = [(n, t, mode, sd) for n, t in M.codes if n not in old
            for mode in ("warm", "cold") for sd in SEEDS]
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, ((n, t, mode, sd), c) in enumerate(pool.imap_unordered(curve, todo)):
            res["methods"][n][t].setdefault(mode, {})[sd] = c
            if i % 50 == 0:
                print(i, "/", len(todo), n, t, mode, np.round(c[::10], 2).tolist(), flush=True)
    path.write_text(json.dumps(res))


# D2L in the table: weighted MaxSAT is the main row, greedy selection the secondary one
LABELS = {"d2l_maxsat_k9": "D2L k=9", "d2l_maxsat_k5": "D2L k=5",
          "d2l_greedy_k9": "D2L k=9 (greedy)", "d2l_greedy_k5": "D2L k=5 (greedy)",
          "dl_static_k9": "D2L features k=9, no next state",
          "dl_static_k5": "D2L features k=5, no next state"}


def table() -> str:
    lines = ["Zero-shot, all states: share of all states of the larger instance. Every other "
             "column: share of the states where the operator starts in the plan of a freshly reset "
             "problem. Few-shot: after 10k or 50k steps there, with episodes from those starts and "
             "values from training (warm) or not (cold), 5 seeds. "
             "Every cell is reached within twice the fewest steps (reached within the step limit). "
             "Haiku: mean of 5 proposer runs; GRL: mean of 5 networks. "
             "D2L: weighted MaxSAT; "
             "approximate = no exact solution exists, and the given share of training transitions, "
             "which no feature separates, is left out; no solution = that is all of them.", ""]
    for f in pe.result_files(FEW_SHOT):
        d = json.loads(f.read_text())
        lines += [f"## {d['operator']} ({d['domain']})", "",
                  "| Set | Abstraction | States (unsafe) | Zero-shot, all states | Zero-shot "
                  "| Few-shot warm 0 "
                  "| Warm 10k | Warm 50k | Few-shot cold 10k | Cold 50k |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        merged: dict[tuple[str, str], list[dict]] = {}
        for n, sets in d["methods"].items():
            label = n.rsplit("_", 1)[0] if n.startswith("haiku") else n
            for t, r in sets.items():
                merged.setdefault((t, label), []).append(r)
        g = f.parent / "grl" / f.name
        if g.exists():  # one network per seed: scores are (success, twice, ...)
            for r in json.loads(g.read_text())["seeds"].values():
                for t in d["methods"]["random"]:
                    merged.setdefault((t, "grl"), []).append(
                        {**r[t], "warm": {0: r[t]["warm"]}, "cold": {0: r[t]["cold"]}})
        d2l = json.loads(place(d["domain"], f"{ABSTRACTIONS}/d2l", f.name).read_text())["methods"]
        for n, r in d2l.items():
            if r.get("maxsat", {}).get("status") == "UNSAT":
                merged.update({(t, n): [] for t in d["methods"]["random"]})
        names = dict(LABELS)
        for n, r in d2l.items():
            if "features" in r and not r.get("maxsat", {}).get("exact", True):
                share = r["maxsat"]["share_of_rows"]
                names[n] += (f" (approximate, {100 * share:.1f}% left out)" if share else
                             " (approximate, some goal states look like others)")
        order = list(LABELS)
        for (t, label), rs in sorted(merged.items(), key=lambda kv: (
                kv[0][0], order.index(kv[0][1]) if kv[0][1] in order else 99, kv[0][1])):
            if not rs:
                lines.append(f"| {t} | {LABELS[label]} | no solution |" + " |" * 7)
                continue
            size = "" if label in ("grl", "random") else ", ".join(
                f"{r['abstract_states']} ({r['unsafe']})" for r in rs)
            cells = []
            for where in ("zero_shot", "zero_shot_starts"):
                zero = [np.mean([r[where][k] for r in rs]) for k in KEYS]
                cells.append(f"{zero[1]:.2f} ({zero[0]:.2f})")
            for mode, k in (("warm", 0), ("warm", 10), ("warm", 50), ("cold", 10), ("cold", 50)):
                c = [c[k] for r in rs for c in r.get(mode, {}).values()]
                cells.append(f"{np.mean(c, 0)[1]:.2f} ({np.mean(c, 0)[0]:.2f})" if c else "")
            lines.append(f"| {t} | {names.get(label, label)} | {size} | "
                         + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if argv == ["table"]:
        (RESULTS / "studies/planning/few_shot_table.md").write_text(table())
        print(table())
    else:
        new = "new" in argv
        argv = [a for a in argv if a != "new"]
        run(argv[0], argv[1], int(argv[2]) if len(argv) > 2 else 4, new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
