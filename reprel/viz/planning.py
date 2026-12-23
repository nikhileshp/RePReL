"""Policies and episodes of the operators of Blocksworld, Hanoi and Logistics.

    PYTHONHASHSEED=0 python -m reprel.viz.planning <domain> <operator> [jobs] [grl | method ...]

These domains have results for single operators only, so an episode is one operator, from where a
plan starts it on a larger instance. Learns every policy of ``planning_practice`` (``grl``: of
``planning_grl``) again and compares it with the saved numbers. The scores there break ties between
equal values with one random generator for 2,000 episodes at once; the episodes kept here break
them with their own.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys

import numpy as np

from reprel.rddl import planning_d2l as d2
from reprel.rddl import planning_eval as pe
from reprel.rddl import planning_features as pf
from reprel.rddl import planning_grl as pg
from reprel.rddl import planning_practice as pp
from reprel.rddl import planning_propose as prop
from reprel.rddl import planning_starts as ps
from reprel.rddl.paths import FEW_SHOT, ZERO_SHOT, place
from reprel.rddl.planning_domains import DOMS
from reprel.rddl.planning_exact import reachable

from . import record as rc

Shown = tuple[list[str], list[str], list[tuple], list[tuple]]  # names, names, per state, per row
SHOWN: dict[tuple[str, str], Shown] = {}  # (method, test set); set before the fork
SCORES: dict[tuple[str, str], dict] = {}
GRL: dict = {}


def _rows(cols: list, n: int) -> list[tuple]:
    return [tuple(rc.text(_plain(v)) for v in r) for r in zip(*cols, strict=True)] if cols \
        else [()] * n


def _plain(v):  # noqa: ANN001, ANN202
    return v.item() if isinstance(v, np.generic) else v


def shown(m: pp.Methods, dom: str, op: str) -> None:
    """The values behind the codes of ``planning_practice.Methods``, as tuples of text."""
    zero = json.loads(place(dom, ZERO_SHOT, f"{dom}_{op}.json").read_text())["methods"]
    lib = json.loads(place(dom, d2.D2L, f"{dom}_{op}.json").read_text())["methods"]
    cols = pe.columns(DOMS[dom], op, DOMS[dom].sets["train"])[0]
    for (n, t) in m.codes:
        data = m.tests[t]
        names = [data.names[k] for k in data.row_name]
        if n == "none":
            x, b, phi, psi = None, None, ["ground state"], ["ground action"]
        elif n == "expert" or n.startswith("haiku"):
            cand, hide = m.cands[n]
            x, b, _ = prop.values(data, cand, hide)
            x, b = [tuple(map(rc.text, v)) for v in x], [tuple(map(rc.text, v)) for v in b]
            phi = [f["name"] for f in cand.get("phi", [])]
            psi = ["name", *(f["name"] for f in cand.get("psi", []))]
        elif n in ("initial", "refined"):
            phi, psi = zero[n]["phi"], zero[n]["psi"]
            te, _ = pe.ab_rows(DOMS[dom], op, DOMS[dom].sets[t],
                               [c for c in cols if c.name in {*phi, *psi}],
                               pe.FIRST.get(dom, lambda op: True))
            first = np.searchsorted(data.row_m, np.arange(data.n))
            x = _rows([[te.values[c][r] for r in first] for c in phi], data.n)
            b = _rows([te.values[c] for c in psi], len(names))
        elif n == "rules":
            phi, psi = zero[n]["phi"], zero[n]["psi"]
            sets = pf.Concepts(data).all()
            x = _rows([pf.state_feature(data, f, sets) for f in phi], data.n)
            b = _rows([names, *(pf.action_feature(data, f, sets) for f in psi if f != "name")],
                      len(names))
        elif "psi" in lib[n]:  # DL features of the state and of the action's arguments
            phi, psi = lib[n]["phi"], ["name", *lib[n]["psi"]]
            nz = d2.Values(data, d2.parse(dom, op, phi)).nz
            fac = d2.encoder(dom, op).factory
            mem = d2.arg_inputs(data, [fac.parse_concept(f.split(":", 1)[1]) for f in psi[1:]])
            x = _rows(list(nz.T), data.n)
            b = _rows([names, *(mem[:, int(f[3]), c].astype(int)
                                for c, f in enumerate(psi[1:]))], len(names))
        else:
            phi, psi = lib[n]["features"], ["name", "sign of each change"]
            v = d2.Values(data, d2.parse(dom, op, phi))
            x = _rows(list(v.nz.T), data.n)
            b = _rows([names, *(v.chg.astype(int) - 1).T], len(names))
        if x is not None:
            for text, code, what in ((x, m.codes[n, t][0][1], "states"),
                                     (b, m.codes[n, t][1][1], "actions")):
                if len(set(zip(text, code.tolist(), strict=True))) != len(set(code.tolist())):
                    raise ValueError(f"{n} {t}: the shown abstract {what} are not the coded ones")
        SHOWN[n, t] = phi, psi, x, b


def episodes(data: pf.Data, at: np.ndarray, vals: np.ndarray, usable: np.ndarray, mode: str,
             seed: int, show: Shown, known_x: np.ndarray, known: np.ndarray) -> list[rc.Episode]:
    """Greedy episodes on the row values ``vals`` from the picked starts; ties at random."""
    _phi, _psi, x, b = show
    first = np.searchsorted(data.row_m, np.arange(data.n + 1))
    fewest, limit = pf.optimal_steps(data), pf.MAX_STEPS[data.dom.name]
    out = []
    for k in rc.picked(len(at)):
        s, how, steps, rng = int(at[k]), "slow", [], random.Random(1000 * seed + k)
        start = s
        for _ in range(limit):
            lo, hi = int(first[s]), int(first[s + 1])
            op, inst, i = data.members[s]
            state = reachable(data.dom, inst)[i]
            q = [round(float(vals[r]), 9) if usable[r] else None for r in range(lo, hi)]
            d = rc.Decision(str(op), inst, tuple(sorted(map(str, state.atoms))),
                            None if x is None else x[s], bool(known_x[s]),
                            tuple((data.actions[r], (data.actions[r],) if b is None else b[r],
                                   bool(known[r])) for r in range(lo, hi)))
            top = max((v for v in q if v is not None), default=None)
            r = -1 if top is None else rng.choice([c for c, v in enumerate(q) if v == top])
            steps.append((d, r, [None if v is None else round(v, 3) for v in q]))
            if r < 0:
                how = "unseen"
                break
            j = int(data.row_next[lo + r])
            state = dict(data.dom.successors(state))[data.actions[lo + r]]
            if j < 0:
                how = "done" if j == -1 else "failed"
                break
            s = j
        out.append(rc.Episode(mode, seed, k, int(fewest[start]), steps, how,
                              tuple(sorted(map(str, state.atoms)))))
    return out


def job(j: tuple[str, str, int]) -> tuple:
    n, t, seed = j
    m, data, learned = pp.M, pp.M.tests[t], {}
    _, curve = pp.curve((n, t, "warm", seed), learned)
    (x_tr, x_te), _b = m.codes[n, t]
    known_x = np.isin(x_te, x_tr[m.learned.keep])
    at = pp.sample(m.starts[t])
    out = []
    for mode, vals, usable in (("zero", learned["before"], learned["seen"]),
                               ("warm", learned["after"], np.ones(len(data.row_m), bool))):
        out += episodes(data, at, vals, usable, mode, seed, SHOWN[n, t], known_x,
                        learned["seen"])
    _phi, _psi, x, b = SHOWN[n, t]
    q = {(repr(m.tests[t].members[s]) if x is None else x[s],
          data.actions[r] if b is None else b[r]): float(learned["after"][r])
         for r, s in enumerate(data.row_m)}
    name = data.members[0][0].spec.name
    rc.save({name: {"q": [(*k, v) for k, v in q.items()]}}, "policies", data.dom.name,
            rc.slug(name, t, n, f"s{seed}") + ".pkl.gz")
    return j, curve, out


def grl_job(seed: int) -> tuple:
    train, x, begin = GRL["train"]
    net = pg.MLP(x.shape[1], np.random.default_rng(seed))
    pg.learn(train, x, begin, net, seed)
    res = {}
    for t, (data, xt, at) in GRL.items():
        if t == "train":
            continue
        before, after = net.predict(xt), []
        zero = pf.rollouts(data, np.round(before, 9), 1)
        mine, all_ = net.copy(), np.ones(len(data.row_m), bool)
        curve = pg.learn(data, xt, at, mine, seed, after)
        show = ([pg.__name__], ["ground action"], None, None)
        eps = []
        for mode, v in (("zero", before), ("warm", np.array(after))):
            eps += episodes(data, pp.sample(at), v, all_, mode, seed, show,
                            np.ones(data.n, bool), all_)
        name = data.members[0][0].spec.name
        rc.save({name: {"weights": mine.p, "trained on small instances": net.p, "q": after}},
                "policies", data.dom.name, rc.slug(name, t, "grl", f"s{seed}") + ".pkl.gz")
        res[t] = {k: round(float(zero[k][pp.sample(at)].mean()), 4) for k in pg.METRICS}, curve, eps
    return seed, res


def recording(dom: str, op: str, t: str, n: str, phi: list, psi: list, data: pf.Data
              ) -> rc.Recording:
    r = rc.Recording(dom, f"{op}, {t}", n, {op: {"phi": list(phi), "psi": list(psi)}})
    r.maps = {i: rc.layout_map(reachable(data.dom, i)[:1])
              for i in dict.fromkeys(i for _, i, _ in data.members)}
    return r


def run(dom: str, op: str, jobs: int, only: list[str]) -> None:
    saved = json.loads(place(dom, FEW_SHOT, f"{dom}_{op}.json").read_text())["methods"]
    m = pp.M = pp.Methods(dom, op)
    todo = [(n, t) for n, t in m.codes if n in saved and (not only or n in only)
            and not rc.recorded(dom, f"{op}, {t}", n)]
    m.codes = {k: m.codes[k] for k in todo}
    shown(m, dom, op)
    got = {(n, t): recording(dom, op, t, n, *SHOWN[n, t][:2], m.tests[t]) for n, t in todo}
    for (n, t), r in got.items():
        z = m.scores(n, t)["zero_shot_starts"]
        r.success["zero"] = {sd: z["twice"] for sd in pp.SEEDS}
        if z != saved[n][t]["zero_shot_starts"]:
            r.note += "Zero-shot differs from the saved numbers. "
    with mp.get_context("fork").Pool(jobs) as pool:
        for (n, t, sd), curve, eps in pool.imap_unordered(
                job, [(n, t, sd) for n, t in todo for sd in pp.SEEDS]):
            r = got[n, t]
            r.success.setdefault("warm", {})[sd] = curve[-1][1]
            r.episodes += eps
            if curve != saved[n][t]["warm"][str(sd)]:
                r.note += f"few-shot seed {sd} differs from the saved numbers. "
            if len(r.success["warm"]) == len(pp.SEEDS):
                rc.save_recording(r)
                print(dom, op, n, t, r.note or "identical", flush=True)


def run_grl(dom: str, op: str, jobs: int) -> None:
    saved = json.loads(place(dom, pg.GRL, f"{dom}_{op}.json").read_text())["seeds"]
    train, tests = d2.load(dom, op)
    inp = pg.Inputs(train)
    GRL["train"] = (train, inp.train, ps.starts(train))
    for t in pp.SETS[dom]:
        GRL[t] = (tests[t], inp.of(tests[t]), ps.starts(tests[t]))
    text = [f"the network reads {len(inp.feats)} description-logic features and the action, "
            "no abstraction"]
    got = {t: recording(dom, op, t, "grl", text, ["ground action"], tests[t])
           for t in pp.SETS[dom]}
    with mp.get_context("fork").Pool(jobs) as pool:
        for sd, res in pool.imap_unordered(grl_job, pp.SEEDS):
            for t, (zero, curve, eps) in res.items():
                r, old = got[t], saved[str(sd)][t]
                r.success.setdefault("zero", {})[sd] = zero["twice"]
                r.success.setdefault("warm", {})[sd] = curve[-1][1]
                r.episodes += eps
                if zero != old["zero_shot_starts"] or curve != old["warm"]:
                    r.note += f"seed {sd} differs from the saved numbers. "
    for r in got.values():
        rc.save_recording(r)
        print(dom, op, "grl", r.set, r.note or "identical", flush=True)


def main(argv: list[str]) -> int:
    dom, op = argv[:2]
    jobs, only = int(argv[2]) if len(argv) > 2 else 4, argv[3:]
    if only == ["grl"]:
        run_grl(dom, op, jobs)
    else:
        run(dom, op, jobs, only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
