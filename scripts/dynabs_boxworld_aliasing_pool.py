# ruff: noqa: E501
"""Box World aliasing on one fixed row set (follow-up to ``dynabs_boxworld_aliasing.py``).

1. One held-out pool, the same for every phi: 20K environment steps of a uniform random
   low-level policy (epsilon fixed at 1; the planner picks operators as in training), seed
   ``POOL_SEED``, recorded per operator with the loop's own hook and node columns. Stored in
   ``results/dynabs/boxworld_aliasing/pool/``.
2. Size-free metric: group the pool's rows by (phi(s), action); keep groups with at least
   ``MIN_ROWS`` rows; draw exactly ``MIN_ROWS`` rows from each (``DRAWS`` draws, averaged);
   report the share of groups whose drawn rows conflict.
3. Two conflicts: on (reward, ending) only, comparable across phis; and on (reward, ending,
   phi(s')) as in the first analysis (phi(s') compared over rows that continue).
4. Whether each run's final phi differs from its iteration-1 phi, with the variables added or
   removed.

phis scored: Ours iteration 0, iteration 1 and final (every Box World Ours run, LLM and PDDL
start, full_state on, N = 10K-100K, seeds 3000-3009) and D-FOCI (RePReL) (the columns of
``dynabs_boxworld_aliasing.dfoci_columns``). Read-only for the stored runs.

Writes ``results/dynabs/boxworld_aliasing/pool_{rows.csv,summary.md}``.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_boxworld_aliasing_pool.py
"""

from __future__ import annotations

import csv
import dataclasses
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_boxworld_aliasing import NAMES, STARTS, _codes, _group, _many, dfoci_columns
from dynabs_epsilon_replay import rebuild
from dynabs_exp1 import problem_of, store
from dynabs_exp1_coverage import _table
from dynabs_fullstate_n import NS, file_name, folder

from reprel.agents.schedules import ConstantSchedule
from reprel.dynabs.loop import collect_with_sizes
from reprel.dynabs.model import ModelSet, make_dbn
from reprel.dynabs.settings import Settings

OUT = Path("results/dynabs/boxworld_aliasing")
POOL = OUT / "pool"
POOL_STEPS = 20_000
POOL_SEED = 77_000
MIN_ROWS = 5
DRAWS = 20
DRAW_SEED = 5


def make_pool() -> None:
    """Record the pool once (uniform random actions; the learner never acts greedily)."""
    if all((POOL / f"pool_{op}.npz").exists() for op in ("pick_key", "unlock")):
        return
    problem = problem_of("boxworld", 1, "1d")
    nodes = problem.node_sets()
    problem = dataclasses.replace(problem, schedule=ConstantSchedule(1.0), eval_every=10**9)
    model = ModelSet({op: make_dbn(nodes[op], {}) for op in problem.operators})
    hook, _, _ = collect_with_sizes(problem, model, Settings(steps_per_round=POOL_STEPS), (POOL_SEED,))
    store(POOL, "pool", hook)


class Scorer:
    """The pool of one operator and the size-free conflict share of any phi on it."""

    def __init__(self, op: str) -> None:
        self.table, a = _table(POOL / f"pool_{op}")
        self.cols = list(self.table.columns)
        self.codes = _codes(self.table)
        self.now = np.asarray(a["now"], dtype=np.int64)
        self.next = np.asarray(a["next"], dtype=np.int64)
        self.action = np.asarray(a["action"], dtype=np.int64)
        self.done = np.asarray(a["done"]).astype(np.int64)
        self.reward = np.asarray(a["reward"]).astype(np.int64)
        self.cache: dict[tuple[str, ...], dict[str, float]] = {}

    def score(self, kept: list[str]) -> dict[str, float]:
        key = tuple(sorted(kept))
        if key in self.cache:
            return self.cache[key]
        missing = [c for c in key if c not in self.cols]
        if missing:
            raise ValueError(f"phi variables not in the pool's columns: {missing}")
        idx = [self.cols.index(c) for c in key]
        codes = self.codes[:, idx] if idx else np.zeros((len(self.codes), 1), dtype=np.int64)
        now = _group(*codes[self.now].T)
        nxt = _group(*codes[np.clip(self.next, 0, None)].T)
        group = _group(now, self.action)
        size = np.bincount(group)
        ok = size >= MIN_ROWS
        rng = np.random.default_rng(DRAW_SEED)
        a_share, b_share = [], []
        for _ in range(DRAWS):
            order = np.lexsort((rng.random(len(group)), group))
            g = group[order]
            first = np.searchsorted(g, g)
            pick = order[((np.arange(len(g)) - first) < MIN_ROWS) & ok[g]]
            gp = group[pick]
            ab = _many(gp, self.reward[pick]) | _many(gp, self.done[pick])
            cont = (self.done[pick] == 0) & (self.next[pick] >= 0)
            b = ab | _many(gp, nxt[pick], cont)
            n_ok = int(ok.sum())
            a_share.append(float(_fit(ab, len(ok))[ok].sum()) / n_ok if n_ok else float("nan"))
            b_share.append(float(_fit(b, len(ok))[ok].sum()) / n_ok if n_ok else float("nan"))
        out = {"groups": int(len(size)), "groups_5": int(ok.sum()),
               "rows_in_groups_5": float(size[ok].sum() / len(group)),
               "conflict_rd": float(np.mean(a_share)), "conflict_rd_next": float(np.mean(b_share))}  # fmt: skip
        self.cache[key] = out
        return out


def _fit(flags: np.ndarray, n: int) -> np.ndarray:
    """Per-group flags padded or cut to ``n`` groups (``_many`` sizes by the largest group seen)."""
    out = np.zeros(n, dtype=bool)
    out[: min(n, len(flags))] = flags[:n]
    return out


def kept_of(nodes: Any, dbn: dict[str, Any]) -> list[str]:
    return sorted(rebuild(nodes, dbn).kept())


def main() -> int:
    if sys.argv[1:] == ["--summary-only"]:  # rewrite pool_summary.md from the stored CSVs, no rescoring
        scorers = {op: Scorer(op) for op in ("pick_key", "unlock")}
        num = lambda v: v if v == "" else (float(v) if "." in v or "e" in v else int(v))  # noqa: E731
        rows = [{k: (v if k in ("start", "stage", "operator", "phi") else num(v)) for k, v in r.items()}
                for r in csv.DictReader((OUT / "pool_rows.csv").open())]
        changes = [{**r, "N": int(r["N"]), "same": r["same"] == "True"} for r in csv.DictReader((OUT / "pool_phi_changes.csv").open())]
        (OUT / "pool_summary.md").write_text(summary(rows, changes, scorers))
        return 0
    make_pool()
    scorers = {op: Scorer(op) for op in ("pick_key", "unlock")}
    nodes = problem_of("boxworld", 1, "1d").node_sets()
    rows: list[dict[str, Any]] = []
    for op, sc in scorers.items():
        rows.append({"N": "", "start": "dfoci", "seed": "", "stage": "D-FOCI (RePReL)", "operator": op,
                     "phi": "|".join(dfoci_columns(op, sc.cols)), **sc.score(dfoci_columns(op, sc.cols))})
    changes: list[dict[str, Any]] = []
    for n in NS:
        for start in STARTS:
            for seed in range(3000, 3010):
                path = folder("on", n, "boxworld", start) / "runs" / file_name("boxworld", start, seed)
                if not path.exists():
                    continue
                record = json.loads(path.read_text())
                stages = {f"iteration {r}": record["rounds"][r]["trained_on"] for r in (0, 1) if r < len(record["rounds"])}
                stages["final"] = {op: f["dbn"] for op, f in record["final"].items()}
                for op, sc in scorers.items():
                    phis = {st: kept_of(nodes[op], d[op]) for st, d in stages.items() if op in d}
                    for st, phi in phis.items():
                        rows.append({"N": n, "start": start, "seed": seed, "stage": st, "operator": op,
                                     "phi": "|".join(phi), **sc.score(phi)})
                    if "iteration 1" in phis:
                        one, fin = set(phis["iteration 1"]), set(phis["final"])
                        changes.append({"N": n, "start": start, "seed": seed, "operator": op,
                                        "same": one == fin, "removed": "|".join(sorted(one - fin)),
                                        "added": "|".join(sorted(fin - one)),
                                        "iterations": len(record["rounds"])})
    with (OUT / "pool_rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (OUT / "pool_phi_changes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(changes[0]))
        w.writeheader()
        w.writerows(changes)
    (OUT / "pool_summary.md").write_text(summary(rows, changes, scorers))
    print(f"{len(rows)} scored phis, {len(changes)} final-vs-iteration-1 checks -> {OUT}")
    return 0


def med(v: list[float]) -> str:
    v = [x for x in v if x == x]
    return f"{statistics.median(v):.3f} [{min(v):.3f}–{max(v):.3f}]" if v else "—"


def summary(rows: list[dict[str, Any]], changes: list[dict[str, Any]], scorers: dict[str, Scorer]) -> str:
    L = ["# Box World on one fixed pool: Ours' phi (iterations 0, 1, final) vs D-FOCI (RePReL)", "",
         "Replaces the earlier per-iteration numbers (share of rows in conflicting groups, each iteration's own rows; "
         "now in `summary_own_rows.md`), which depended on each phi's own sample.", "",
         f"Pool: {POOL_STEPS:,} environment steps, uniform random low-level actions (epsilon 1), planner as in training, "
         f"seed {POOL_SEED}; the same rows for every phi. Rows per operator: "
         + ", ".join(f"{op} {len(sc.now):,}" for op, sc in scorers.items()) + ".",
         f"Metric: (phi(s), action) groups with >= {MIN_ROWS} rows; {MIN_ROWS} rows drawn per group, {DRAWS} draws averaged; "
         "share of those groups whose drawn rows disagree. **Reward/ending aliased**: the drawn rows disagree on the reward or "
         "the ending. **Next abstract state unpredictable**: they disagree on the reward, the ending or phi(s') (rows that "
         "continue); a coarser phi has fewer next abstract states to disagree on, so this column is not a measure of "
         "reward aliasing. Median [min–max] over seeds. Columns 'groups ≥5' and 'rows covered': how much of the pool the metric sees.",
         "Script: `scripts/dynabs_boxworld_aliasing_pool.py`.", ""]
    for op in ("pick_key", "unlock"):
        d = next(r for r in rows if r["start"] == "dfoci" and r["operator"] == op)
        L += [f"## {op}", "",
              "| phi | N | stage | seeds | reward/ending aliased | next abstract state unpredictable | groups ≥5 | rows covered |", "|---|---|---|---|---|---|---|---|",
              f"| D-FOCI (RePReL) | all | fixed | — | {d['conflict_rd']:.3f} | {d['conflict_rd_next']:.3f} | {d['groups_5']} | {d['rows_in_groups_5']:.2f} |"]
        for start in STARTS:
            for n in NS:
                for st in ("iteration 0", "iteration 1", "final"):
                    c = [r for r in rows if (r["start"], r["N"], r["operator"], r["stage"]) == (start, n, op, st)]
                    if c:
                        L.append(f"| {NAMES[start]} | {n // 1000}K | {st} | {len(c)} | {med([r['conflict_rd'] for r in c])} | "
                                 f"{med([r['conflict_rd_next'] for r in c])} | {med([r['groups_5'] for r in c]).replace('.000', '')} | "
                                 f"{med([r['rows_in_groups_5'] for r in c])} |")
        L.append("")
    L += ["## Final phi vs iteration-1 phi", "",
          "| operator | start | N | runs | final = iteration 1 | variables removed (runs) | variables added (runs) |",
          "|---|---|---|---|---|---|---|"]
    for op in ("pick_key", "unlock"):
        for start in STARTS:
            for n in NS:
                c = [x for x in changes if (x["operator"], x["start"], x["N"]) == (op, start, n)]
                if not c:
                    continue
                rem: dict[str, int] = {}
                add: dict[str, int] = {}
                for x in c:
                    for v in filter(None, x["removed"].split("|")):
                        rem[v] = rem.get(v, 0) + 1
                    for v in filter(None, x["added"].split("|")):
                        add[v] = add.get(v, 0) + 1
                fmt = lambda m: ", ".join(f"{k} ({v})" for k, v in sorted(m.items())) or "—"  # noqa: E731
                L.append(f"| {op} | {NAMES[start]} | {n // 1000}K | {len(c)} | {sum(x['same'] for x in c)} | {fmt(rem)} | {fmt(add)} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
