"""Does the LLM need the refined and pruned abstraction? The proposal loop with and without it in
the prompt; everything else is the same (results/studies/refine_prune/PLAN.md).

    python -m reprel.rddl.prompt_ablation prepare [--jobs 4]  # Refine and Prune for every operator
    python -m reprel.rddl.prompt_ablation run OUT [--runs 0-4] [--rounds 3] [--jobs 12]
    python -m reprel.rddl.prompt_ablation table OUT

    ... prepare --refine-only, run OUT --refine-only, compare OUT  # PLAN_PRUNE.md

``run`` asks the model as ``propose_runs`` does. A round with scores is skipped, so an interrupted
call can be repeated. It needs the training models of Taxi and Box World (``taxi_exact
--wall-layouts 3 --passengers 2``, ``bw_exact --set train``) and Gold Miner's sampled data
(``grid_sampled``).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import subprocess
import tempfile
import time
from ast import literal_eval
from pathlib import Path

import numpy as np

from reprel.core.atoms import Atom

from . import abstraction as ab
from . import bw_propose as bp
from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_propose as gp
from . import planning_eval as pe
from . import planning_features as pf
from . import planning_propose as pp
from . import taxi_propose as tp
from .grid_sampled import saved
from .planning_domains import DOMS
from .propose_runs import ASK, parse

HOME = Path("results/studies/refine_prune")
KINDS = ("with", "without")
REMOVED = "removed"  # Taxi only: as "with", and the never-optimal actions are gone from the data
REFINE = "refine"  # the prompt shows the abstraction of Refine alone (PLAN_PRUNE.md)
OPS = [("taxi", "pickup"), ("taxi", "drop"), ("boxworld", "pick_key"), ("boxworld", "unlock"),
       ("blocksworld", "clear"), ("blocksworld", "put_on"), ("hanoi", "move_disk"),
       *((n, getattr(o, "name", o)) for n in gd.NAMES for o in gd.grid(n).operators)]
TAXI_KEPT = ("Actions available to the learner: move(to an adjacent free cell), {}(P). Other "
             "actions were already removed (never optimal).")
TAXI_ALL = ("Actions available to the learner in every state: move(to an adjacent free cell), "
            "pickup(p) and drop(p) of any passenger p. A pickup or drop that is not possible "
            "changes nothing and costs 1 extra. The subtask fails, with -11, if its precondition "
            "stops holding before it ends.")
READ = {"name": "the action's name", "object": "whether its object is the subtask's parameter",
        "way": "its direction"}
TRAIN: dict[tuple[str, str], object] = {}
KEPT = dict(tp.ACTIONS_KEPT)


# ------------------------------------------------------------------ training data and scores
def load(dom: str, op: str):  # noqa: ANN201
    if dom == "taxi":  # every legal action: Prune must not act on the side without it
        tp.ACTIONS_KEPT[op] = lambda a, p: True
        out = tp.load_rows(op)
        tp.ACTIONS_KEPT[op] = KEPT[op]
        return out
    if dom == "boxworld":
        return bp.load_rows(op)
    if dom in DOMS:
        return pf.load(dom, op, DOMS[dom].sets["train"])
    if dom == "goldminer":
        return saved(dom, op)
    g = gd.grid(dom)
    return gm.Train(gd.Env(g, op, g.instances(op, "train")))


def score(dom: str, op: str, cand: dict, kind: str = "with") -> dict:
    data = TRAIN[dom, op]
    if kind == REMOVED:
        data = ([r for r in data[0] if KEPT[op](Atom.parse(r[2]), r[1])], data[1])
    if dom in ("taxi", "boxworld"):
        return (tp if dom == "taxi" else bp).score(op, cand, *data)
    return pp.score(data, cand) if dom in DOMS else gp.score(data, cand)


# ------------------------------------------------------------------ Refine and Prune
def refined(dom: str, op: str, prune: bool = True) -> dict:
    """phi, psi, the never-optimal abstract actions and the size of Refine and Prune's pair, or
    of the pair of Refine alone."""
    if dom in ("taxi", "boxworld") and not prune:
        out = json.loads(((tp if dom == "taxi" else bp).OUT / "models" / (
            tp if dom == "taxi" else bp).SET / "stages.json").read_text())
        s = out["operators"][op]["stages"]["refine"]
        return {"phi": s["phi"], "psi": s["psi"], "states": s["abstract_states"],
                "unsafe": s["unsafe_abstract_states"], "pruned": []}
    if dom in ("taxi", "boxworld"):
        s = (tp if dom == "taxi" else bp).baseline(op)
        return {"phi": s["phi"], "psi": s["psi"], "states": s["abstract_states"],
                "unsafe": s["unsafe_abstract_states"], "pruned": [
                    [b["name"], b.get("role(0)")] for b in s.get("pruned", [])]}
    if dom not in DOMS:
        meta, code = gm.lifted_methods(load(dom, op), log=lambda s: None, unpruned=not prune)[
            "refined" if prune else "unpruned"]
        _, states, unsafe = load(dom, op).score(code)
        return {"phi": meta["phi"], "psi": meta["psi"], "states": int(states),
                "unsafe": int(unsafe), "pruned": meta["pruned"]}
    d, insts = DOMS[dom], DOMS[dom].sets["train"]
    keep = pe.FIRST.get(dom, lambda op: True)
    data = pf.load(dom, op, insts, keep)
    cols, phi0, psi0 = pe.columns(d, op, insts)
    rows, qs = pe.ab_rows(d, op, insts, cols, keep)
    quiet = lambda s: None  # noqa: E731
    phi, psi, _ = pe.refine(rows, cols, phi0, psi0, log=quiet)
    key = {tuple(b.values()): f"{b['_inst']}:{op}(" + ",".join(
        v for r, v in b.items() if r != "_inst") + ")" for b in rows.bindings}
    pruned = {}
    if prune:
        pruned = ab.never_optimal(rows, qs, psi, lambda b: key[tuple(b.values())])
        bs = ab.keys(rows, psi)
        sub = ab.restrict(rows, [k for k in range(len(rows)) if bs[k] not in pruned])
        phi, psi, _ = pe.refine(sub, cols, phi0, psi, log=quiet)
    ids = lambda v: np.unique([repr(x) for x in v], return_inverse=True)[1]  # noqa: E731
    x = ids(ab.keys(rows, phi))[np.searchsorted(data.row_m, np.arange(data.n))]
    _, states, unsafe = pf.failing(x, pf.pairs(data, ids(ab.keys(rows, psi))))
    return {"phi": phi, "psi": psi, "states": int(states), "unsafe": int(unsafe),
            "pruned": [str(b) for b in pruned]}


def readable(column: str) -> str:
    if m := re.fullmatch(r"(role|object)\((\d)\)", column):
        return f"argument {int(m[2]) + 1}, as the subtask's parameter or by name"
    if column.startswith("rel("):
        return "the direction of a move"
    if m := re.fullmatch(r"eq\((\d),(.*)\)", column):
        return f"whether argument {int(m[1]) + 1} is in {m[2]}"
    return READ[column]


def acts(dom: str, op: str) -> bool:
    """Whether Prune removes an action of this operator."""
    return bool(json.loads((HOME / "abstractions.json").read_text())[f"{dom}/{op}"]["pruned"])


def paragraph(dom: str, op: str, kind: str = "with") -> str:
    f = "abstractions_refine.json" if kind == REFINE else "abstractions.json"
    r = json.loads((HOME / f).read_text())[f"{dom}/{op}"]
    pruned = "; ".join(" ".join(str(x) for x in (literal_eval(p) if isinstance(p, str) else p)
                                if x is not None) for p in r["pruned"])
    holds = "the values of its other arguments (Location, Q, ...) for which it holds" + (
        ", or the number of objects Q for which it holds" if dom in DOMS else "")
    then = "" if kind == REFINE else ", then pruned to what the optimal actions need"
    return (
        "Abstraction already found by selecting among the domain's own predicates (refined with "
        f"counterexamples{then}): state = "
        f"{r['phi']}, where a predicate stands for {holds}; action = "
        f"[{', '.join(readable(c) for c in r['psi'])}]. It has {r['states']} abstract states on "
        f"the training data, {r['unsafe']} of them unsafe. "
        + (f"Abstract actions that are never optimal: {pruned}. " if pruned else "")
        + "It is not the answer: it depends on concrete cells or objects, or is not safe. Start "
        "from the information that it keeps.")


# ------------------------------------------------------------------ the loop
def tag(dom: str, op: str) -> str:
    return f"{dom}_{op}" if dom in gd.NAMES else op


def prompt(dom: str, op: str, run: Path, kind: str) -> str:
    if dom == "taxi":
        text = tp.prompt_text(op, run, 0, 4, rule=True)
        old = TAXI_KEPT.format(op)
        if text.count(old) != 1:
            raise ValueError("Taxi's prompt has changed")
        text = text if kind == REMOVED else text.replace(old, TAXI_ALL)
    elif dom == "boxworld":
        text = bp.prompt_text(op, run, 0, 4, rule=True, plain=True)
    else:
        text = (pp if dom in DOMS else gp).prompt_text(dom, op, run, 4)
    lines = [x for x in text.split("\n") if not x.startswith("Current abstraction (exact but")]
    at = [i for i, x in enumerate(lines) if x.startswith("Training data:")]
    if len(at) != 1:
        raise ValueError(f"{dom} {op}: no single line on the training data")
    if kind != "without":
        lines.insert(at[0] + 1, paragraph(dom, op, kind))
    return "\n".join(lines)


def ask(text: str, rd: Path, name: str) -> dict:
    for attempt in range(1, 5):
        try:
            with tempfile.TemporaryDirectory() as empty:
                p = subprocess.run([*ASK, "--output-format", "json"], input=text, text=True,
                                   capture_output=True, cwd=empty, timeout=900)
            (rd / f"reply_{name}_a{attempt}.json").write_text(p.stdout or p.stderr)
            return parse(json.loads(p.stdout)["result"])
        except (ValueError, KeyError, SyntaxError, TypeError, AttributeError,
                subprocess.TimeoutExpired) as e:
            print(f"{rd} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(20 * attempt)
    raise RuntimeError("no valid answer in 4 attempts")


def chain(job: tuple[str, str, str, int, Path, int]) -> str:
    dom, op, kind, n, out, rounds = job
    run, name = out / dom / op / kind / f"run{n}", tag(dom, op)
    try:
        for r in range(1, rounds + 1):
            rd = run / f"r{r}"
            if (rd / f"scores_{name}.json").exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            text = prompt(dom, op, run, kind)
            (rd / f"prompt_{name}.txt").write_text(text)
            ans = ask(text, rd, name)
            (rd / f"answer_{name}.json").write_text(json.dumps(ans, indent=1))
            res = [score(dom, op, c, kind) for c in ans["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


# ------------------------------------------------------------------ picks and the table
def least(r: dict) -> tuple:
    """Nick's rule of Dec 24, as ``proposal_picks.least_rank``."""
    if "error" in r:
        return (9,)
    return ((0, round(r["mean_dev"], 6), r["abstract_states"]) if r["unsafe"] == 0
            else (1, r["uncovered_share"]))


def history(out: Path, dom: str, op: str, kind: str, n: int) -> list[dict]:
    """The scored candidates of a run, in the order they were proposed."""
    run, name, found = out / dom / op / kind / f"run{n}", tag(dom, op), []
    for f in sorted(run.glob(f"r*/scores_{name}.json")):
        cands = json.loads((f.parent / f"answer_{name}.json").read_text())["candidates"]
        found += [{"round": int(f.parent.name[1:]), "index": i, "cand": cands[i], "result": r}
                  for i, r in enumerate(json.loads(f.read_text()))]
    return found


def interval(pairs: list[tuple[list[float], list[float]]], level: float = 97.5) -> list[float]:
    """Mean over groups of mean(with) - mean(without), and its interval from resampling runs within
    each group and side."""
    rng = np.random.default_rng(0)
    draws = np.zeros(20_000)
    for a, b in pairs:
        for v, sign in ((np.array(a, float), 1), (np.array(b, float), -1)):
            draws += sign * v[rng.integers(0, len(v), (len(draws), len(v)))].mean(1)
    mean = float(np.mean([np.mean(a) - np.mean(b) for a, b in pairs]))
    cut = (100 - level) / 2
    return [mean, *(float(x) for x in np.percentile(draws / len(pairs), [cut, 100 - cut]))]


def table(out: Path) -> dict:
    """Training measures of every run's pick."""
    rows: dict = {}
    for dom, op in OPS:
        for kind in (*KINDS, REMOVED):
            for d in sorted((out / dom / op / kind).glob("run*")):
                hist = history(out, dom, op, kind, int(d.name[3:]))
                if not hist or max(h["round"] for h in hist) < 3:
                    continue
                ok = [h for h in hist if "error" not in h["result"]]
                best = min(ok, key=lambda h: least(h["result"]))
                few = min(ok, key=lambda h: gp.rank(h["result"]))
                r = best["result"]
                rows.setdefault(f"{dom}/{op}", {}).setdefault(kind, {})[d.name] = {
                    "pick": f"r{best['round']}c{best['index']}", "safe": int(r["unsafe"] == 0),
                    "uncovered": r["uncovered_share"], "states": r["abstract_states"],
                    "error": r["mean_dev"], "first_safe": min(
                        (h["round"] for h in ok if h["result"]["unsafe"] == 0), default=None),
                    "fewest_states": few["result"]["abstract_states"],
                    "candidate_errors": len(hist) - len(ok)}
    names = ("safe", "uncovered", "states", "error")
    lines = ["| operator | " + " | ".join(f"{m}, with / without" for m in names)
             + " | runs |", "|---" * (len(names) + 2) + "|"]
    val = lambda k, kind, m: [v[m] for v in rows[k].get(kind, {}).values()]  # noqa: E731
    full = [k for k in rows if all(rows[k].get(kind) for kind in KINDS)]
    for k in full:
        cells = [" / ".join(f"{np.mean(val(k, kind, m)):.3g}" for kind in KINDS) for m in names]
        lines.append(f"| {k} | " + " | ".join(cells)
                     + f" | {len(val(k, 'with', 'safe'))} / {len(val(k, 'without', 'safe'))} |")
    diffs = {m: interval([(val(k, "with", m), val(k, "without", m)) for k in full])
             for m in ("safe", "uncovered")}
    lines += ["", *(f"{k}, never-optimal actions also removed: " + ", ".join(
        f"{m} {np.mean(val(k, REMOVED, m)):.3g}" for m in names)
        for k in full if REMOVED in rows[k])]
    lines += ["", *(f"{m}: with - without = {d[0]:+.3f}, 97.5% interval [{d[1]:+.3f}, {d[2]:+.3f}]"
                    for m, d in diffs.items())]
    (out / "table.json").write_text(json.dumps({"runs": rows, "differences": diffs}, indent=1))
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")
    return rows


def compare(out: Path) -> None:
    """Refine alone against Refine and Prune and against neither, on the operators where Prune
    removes an action: rounds until the first safe candidate (4: none in three), and the pick."""
    sides = ("with", REFINE, "without")
    found: dict = {}
    for dom, op in (o for o in OPS if acts(*o)):
        for kind in sides:
            got = found.setdefault(f"{dom}/{op}", {}).setdefault(kind, [])
            for n in range(10):
                hist = history(out, dom, op, kind, n)
                if not hist or max(h["round"] for h in hist) < 3:
                    continue
                r = min(hist, key=lambda h: least(h["result"]))["result"]
                got.append({"rounds": min((h["round"] for h in hist if "error" not in h["result"]
                                           and h["result"]["unsafe"] == 0), default=4),
                            "safe": float(r["unsafe"] == 0), "uncovered": r["uncovered_share"],
                            "states": r["abstract_states"]})
    lines = ["| operator | rounds, Refine and Prune / Refine / neither | safe | uncovered | "
             "states | runs |", "|---|---|---|---|---|---|"]
    for o, v in found.items():
        cell = lambda k: " / ".join(f"{np.mean([r[k] for r in v[s]]):.3g}" for s in sides)  # noqa: B023, E731
        lines.append(f"| {o} | {cell('rounds')} | {cell('safe')} | {cell('uncovered')} | "
                     f"{cell('states')} | {' / '.join(str(len(v[s])) for s in sides)} |")
    lines.append("")
    diffs = {}
    for a, b in (("with", REFINE), (REFINE, "without"), ("with", "without")):
        for k in ("rounds", "safe", "uncovered"):
            d = interval([([r[k] for r in v[a]], [r[k] for r in v[b]]) for v in found.values()])
            diffs[f"{a} - {b}, {k}"] = d
            lines.append(f"{k}, {a} - {b}: {d[0]:+.3f}, 97.5% interval [{d[1]:+.3f}, {d[2]:+.3f}]")
    (out / "table_prune.md").write_text("\n".join(lines) + "\n")
    (out / "table_prune.json").write_text(json.dumps({"runs": found, "differences": diffs},
                                                     indent=1))
    print(*lines, sep="\n")


def _prepare(job: tuple) -> tuple[str, dict]:
    t0 = time.time()
    r = refined(*job)
    print(f"[{time.time() - t0:.0f}s]", *job, r, flush=True)
    return "/".join(job[:2]), r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prepare", "run", "table", "compare"])
    ap.add_argument("out", type=Path, nargs="?", default=HOME / "proposals")
    ap.add_argument("--runs", default="0-4")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="", help="domains, comma separated")
    ap.add_argument("--refine-only", action="store_true", help="the side of Refine alone")
    a = ap.parse_args(argv)
    ops = [o for o in OPS if not a.only or o[0] in a.only.split(",")]
    if a.refine_only:
        ops = [o for o in ops if acts(*o)]
    fork = mp.get_context("fork")
    if a.cmd == "table":
        table(a.out)
        return 0
    if a.cmd == "compare":
        compare(a.out)
        return 0
    if a.cmd == "prepare":
        f = HOME / ("abstractions_refine.json" if a.refine_only else "abstractions.json")
        with fork.Pool(a.jobs, maxtasksperchild=1) as pool:
            found = dict(pool.imap_unordered(
                _prepare, [(*o, not a.refine_only) for o in ops]))
        found = (json.loads(f.read_text()) if f.exists() else {}) | found
        f.write_text(json.dumps({"/".join(o): found["/".join(o)] for o in OPS
                                 if "/".join(o) in found}, indent=1))
        return 0
    for o in ops:
        TRAIN[o] = load(*o)
    print(f"loaded {len(TRAIN)} operators", flush=True)
    first, last = (int(x) for x in a.runs.split("-"))
    jobs = [(*o, kind, n, a.out.resolve(), a.rounds)
            for n in range(first, last + 1) for o in ops
            for kind in ([REFINE] if a.refine_only else [
                *KINDS, *([REMOVED] if o[0] == "taxi" else [])])]
    bad = 0
    with fork.Pool(a.jobs) as pool:
        for i, end in enumerate(pool.imap_unordered(chain, jobs), 1):
            bad += "FAILED" in end
            print(f"{i}/{len(jobs)} {end}", flush=True)
    print(f"ALL DONE, {bad} failed", flush=True)
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
