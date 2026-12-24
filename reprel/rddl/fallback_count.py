"""How often a proposal run would fall back to PDDL with refinement and pruning (Nick, Dec 24).

    GRID_SAMPLED=1 PYTHONHASHSEED=0 python -m reprel.rddl.fallback_count score [jobs]
    python -m reprel.rddl.fallback_count table

A comparison on the saved proposal runs, training data only; it changes no pick. Every allowed
candidate of a run and the refined pair get three numbers: abstract states, unsafe abstract states
and mean Q-value error (Q-values learned from samples). Two rules:

  least  safe, smallest error, then fewest states (Nick's rule of Dec 24)
  few    safe, error at most epsilon, then fewest states (proposed)

Either falls back when no candidate passes ("none") or when its pick has at least as many abstract
states as the refined pair ("size"). In Blocksworld, Hanoi and Logistics the pair is refined on the
exact model, as in ``planning_eval``, and scored on the sampled data.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from collections.abc import Hashable

import numpy as np

from . import abstraction as ab
from . import bw_propose as bp
from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_propose as gp
from . import grid_run as gr
from . import planning_eval as pe
from . import planning_features as pf
from . import planning_haiku_table as ht
from . import planning_propose as pp
from . import planning_sampled as ps
from . import proposal_picks as pk
from . import taxi_cells as tc
from . import taxi_propose as tp
from .grid_sampled import saved
from .paths import RESULTS
from .planning_domains import DOMS

OUT = RESULTS / "studies/fallback"
EPSILONS = (0.01, 0.05, 0.1, 0.2)
# the refined pairs of ``bw_eval.builtin`` as candidate code
BW_REFINED = {
    "pick_key": "def f(s, P):\n    return (s['agent'], s['keys'][P]['at'], tuple(sorted("
                "x['at'] for x in s['locks'].values() if x['at'])))",
    "unlock": "def f(s, P):\n    return (s['agent'], s['locks'][P]['at'], s['owned'] is not None)"}
BW_MOVE = ("def f(s, P, a):\n"
           "    return (a['to'][0] - s['agent'][0], a['to'][1] - s['agent'][1])")


def ids(values: list[Hashable]) -> np.ndarray:
    seen: dict = {}
    return np.array([seen.setdefault(v, len(seen)) for v in values])


def measure(t, x: np.ndarray, b: np.ndarray) -> dict:  # noqa: ANN001
    """``grid_propose.score`` without its examples; x per state and b per row of ``t``."""
    _, states, unsafe = pf.failing(pf.ids([x], t.n), pf.pairs(t, pf.ids([b], len(b))))
    pair = np.unique(x[t.row_m] * (int(b.max()) + 1) + b, return_inverse=True)[1]
    mean = np.bincount(pair, weights=t.row_q) / np.bincount(pair)
    per = np.zeros(t.n)
    np.maximum.at(per, t.row_m, np.abs(t.row_q - mean[pair]))
    return {"states": int(states), "unsafe": int(unsafe), "error": float(per.mean())}


def grid(name: str, op: str) -> dict:
    train = saved(name, op)

    def of(code) -> dict:  # noqa: ANN001
        cs = [code(train.env, m) for m in range(train.n)]
        return measure(train, ids([c[0] for c in cs]), ids([k for c in cs for k in c[1]]))

    out: dict = {"train_states": train.n, "runs": {}}
    out["refined"] = of(gm.lifted_methods(train, log=lambda s: None)["refined"][1])
    for d in gr.proposer_runs(name):
        for h in gp.history(d, f"{name}_{op}"):
            key = f"r{h['round']}c{h['index']}"
            if "error" not in h["result"] and (d.name, f"{name}_{op}", key) not in gr.EXCLUDED:
                out["runs"].setdefault(d.name, {})[key] = of(gp.candidate_code(h["cand"]))
    return out


def planning(name: str, op: str) -> dict:
    dom, insts = DOMS[name], DOMS[name].sets["train"]
    keep = pe.FIRST.get(name, lambda op: True)
    data = pf.load(name, op, insts, keep)
    d = ps.saved(name, op, data)
    # Refine, then Prune, as in ``planning_eval.run``
    quiet = lambda s: None  # noqa: E731
    cols, phi0, psi0 = pe.columns(dom, op, insts)
    rows, qs = pe.ab_rows(dom, op, insts, cols, keep)
    _, psi, _ = pe.refine(rows, cols, phi0, psi0, log=quiet)
    key = {tuple(b.values()): f"{b['_inst']}:{op}(" + ",".join(
        v for r, v in b.items() if r != "_inst") + ")" for b in rows.bindings}
    pruned = ab.never_optimal(rows, qs, psi, lambda b: key[tuple(b.values())])
    bs = ab.keys(rows, psi)
    sub = ab.restrict(rows, [k for k in range(len(rows)) if bs[k] not in pruned])
    phi, psi, _ = pe.refine(sub, cols, phi0, psi, log=quiet)
    if len(rows) != len(data.row_m):
        raise ValueError("the rows of the refinement are not those of the training data")
    x = ids(ab.keys(rows, phi))[np.searchsorted(data.row_m, np.arange(data.n))]
    b = ids(ab.keys(rows, psi))
    out: dict = {"train_states": d.n, "refined": measure(d, x[d.keep], b[d.rows]), "runs": {}}
    for run in ht.runs(op)["named"]:
        for h in ht.allowed_first(run, op, set(ht.EXCLUDED))[1]:
            x, b, _ = pp.values(data, h["cand"])
            out["runs"].setdefault(run.name, {})[ht.name(h)] = measure(
                d, ids(list(map(repr, x)))[d.keep], ids(list(map(repr, b)))[d.rows])
    return out


def tabular(name: str, op: str) -> dict:
    """Taxi and Box World: the proposer's own scores."""
    module = tp if name == "taxi" else bp
    rows, data = module.load_rows(op)
    cand = tc.table_candidate(op, "refined") if name == "taxi" else {
        "phi": [{"name": "refined", "code": BW_REFINED[op]}],
        "psi": [{"name": "move", "code": BW_MOVE}]}
    short = lambda r: {"states": r["abstract_states"], "unsafe": r["unsafe"],  # noqa: E731
                       "error": r["mean_dev"]}
    out: dict = {"train_states": len({(i, p) for i, p, *_ in rows}),
                 "refined": short(module.score(op, cand, rows, data)), "runs": {}}
    for n in pk.RUNS:
        for h in tp.history(pk.folder(op) / op / f"run{n}", op):
            if "error" not in h["result"] and (op, n, h["round"], h["index"]) not in pk.EXCLUDED:
                out["runs"].setdefault(f"run{n}", {})[f"r{h['round']}c{h['index']}"] = \
                    short(h["result"])
    return out


def job(j: tuple[str, str]) -> None:
    name, op = j
    f, t0 = OUT / f"{name}_{op}.json", time.time()
    if f.exists():
        return
    fn = grid if name in gd.NAMES else planning if name in DOMS else tabular
    out = fn(name, op)
    f.write_text(json.dumps(out, indent=1))
    print(f"[{time.time() - t0:.0f}s]", name, op, out["train_states"], out["refined"], flush=True)


def pick(cands: dict, eps: float | None) -> dict | None:
    """The rule's candidate: "least" without an epsilon, else "few"."""
    ok = [c for c in cands.values() if c["unsafe"] == 0 and (eps is None or c["error"] <= eps)]
    size = lambda c: (c["states"], c["error"])  # noqa: E731
    least = lambda c: (round(c["error"], 6), c["states"])  # noqa: E731
    return min(ok, key=least if eps is None else size, default=None)


def verdict(cands: dict, eps: float | None, limit: int) -> str:
    got = pick(cands, eps)
    return "none" if got is None else "size" if got["states"] >= limit else str(got["states"])


def main(argv: list[str]) -> int:
    ops = [("taxi", "pickup"), ("taxi", "drop"), ("boxworld", "pick_key"), ("boxworld", "unlock")]
    ops += [(n, getattr(o, "name", o)) for n in gd.NAMES for o in gd.grid(n).operators]
    ops += [(n, o.name) for n in DOMS for o in DOMS[n].operators]
    if argv[0] == "score":
        OUT.mkdir(parents=True, exist_ok=True)
        with mp.Pool(int(argv[1]) if len(argv) > 1 else 4, maxtasksperchild=1) as p:
            for _ in p.imap_unordered(job, ops):
                pass
        return 0
    rules = {"least": None, **{f"few, epsilon {e:g}": e for e in EPSILONS}}
    lines = [__doc__.split("\n")[0], "", "A number is the pick's abstract states; none / size are "
             "the two reasons to fall back.", "",
             "| domain | operator | training states | refined: states, unsafe, error | "
             + " | ".join(rules) + " |", "|---" * (4 + len(rules)) + "|"]
    total = dict.fromkeys(rules, (0, 0))
    runs = 0
    for name, op in ops:
        f = OUT / f"{name}_{op}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        r, row = d["refined"], []
        runs += len(d["runs"])
        for n, eps in rules.items():
            got = [verdict(c, eps, r["states"]) for c in d["runs"].values()]
            total[n] = (total[n][0] + got.count("none"), total[n][1] + got.count("size"))
            row.append(" ".join(got))
        lines.append(f"| {name} | {op} | {d['train_states']} | {r['states']}, {r['unsafe']}, "
                     f"{r['error']:.3f} | " + " | ".join(row) + " |")
    lines.append(f"| all | | | fall back, of {runs} runs: none + size | "
                 + " | ".join(f"{a} + {b}" for a, b in total.values()) + " |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
