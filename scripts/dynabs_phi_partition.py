# ruff: noqa: E501
"""Compare phis by the partition of states they induce on one fixed pool, not by variable set.

Pool per setting: 20,000 environment steps, uniform random low-level actions, planner as in
training, seed 77000 (Box World: the pool of scripts/dynabs_boxworld_aliasing_pool.py). The
states are the distinct (lifted) states the pool visits, before and after each step. Two phis are
partition-equivalent on an operator when they group those states identically; the adjusted Rand
index (ARI) is reported as well. A run's phi is equivalent to another's when every operator is.

Comparisons:
- P7 (plan/2026-12-10-online-replay-k.md): k = 64 Ours' final phi vs its old burst run's.
- Final phi vs iteration-1 phi in Box World (the fixed-pool report's "differs" cases).
- P1 (plan/2026-12-10-online-k64-prompts.md): final phi across prompts, per seed, when runs of
  two prompts exist for a setting and N.
- Ours' modal Box World phi vs dfoci_pos (reprel/dfoci/boxworld_pos.yaml) and D-FOCI (RePReL).

Writes ``results/dynabs/phi_partition/{pairs.csv,report.md}`` and the Taxi and Office pools.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_phi_partition.py
"""

from __future__ import annotations

import csv
import dataclasses
import json
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_boxworld_aliasing import _codes, _group, dfoci_columns
from dynabs_boxworld_aliasing_pool import POOL as BOX_POOL
from dynabs_boxworld_aliasing_pool import POOL_SEED, POOL_STEPS
from dynabs_boxworld_aliasing_pool import make_pool as make_box_pool
from dynabs_epsilon_replay import rebuild
from dynabs_exp1 import problem_of, store
from dynabs_exp1_coverage import _table
from dynabs_fullstate_n import NS, file_name, folder

from reprel.agents.schedules import ConstantSchedule
from reprel.dynabs.loop import collect_with_sizes
from reprel.dynabs.model import ModelSet, make_dbn
from reprel.dynabs.settings import Settings

OUT = Path("results/dynabs/phi_partition")
K64 = Path("results/dynabs/online_k64")
PROMPTS_ROOT = Path("results/dynabs/online_k64_prompts")
SETTINGS = ("taxi_p2", "taxi_p3", "office", "boxworld")
LABEL = {"taxi_p2": "Taxi 2p", "taxi_p3": "Taxi 3p", "office": "Office", "boxworld": "Box World"}
START = {"1d": "LLM start", "1p": "PDDL start"}
SEEDS = range(3000, 3010)
# The prompt of the k64 main batch's LLM start, per setting (plan/2026-12-10-online-k64-prompts.md).
MAIN_PROMPT = {"taxi_p2": "v1", "taxi_p3": "v1", "office": "reward-parent", "boxworld": "reward-parent"}
POS = {"pick_key": ["at(agent,Location)", "at(K,Location)", "own(K)"],
       "unlock": ["at(agent,Location)", "at(L,Location)", "open(L)"]}  # fmt: skip


def split(setting: str) -> tuple[str, int]:
    return ("taxi", int(setting[-1])) if setting.startswith("taxi") else (setting, 1)


def pool_dir(setting: str) -> Path:
    return BOX_POOL if setting == "boxworld" else OUT / "pool" / setting


def make_pool(setting: str) -> None:
    """Record the setting's pool once (same recipe as the Box World pool)."""
    if setting == "boxworld":
        make_box_pool()
        return
    problem = problem_of(*split(setting), "1d")
    if all((pool_dir(setting) / f"pool_{op}.npz").exists() for op in problem.operators):
        return
    nodes = problem.node_sets()
    problem = dataclasses.replace(problem, schedule=ConstantSchedule(1.0), eval_every=10**9)
    model = ModelSet({op: make_dbn(nodes[op], {}) for op in problem.operators})
    hook, _, _ = collect_with_sizes(problem, model, Settings(steps_per_round=POOL_STEPS), (POOL_SEED,))
    store(pool_dir(setting), "pool", hook)


class Partitioner:
    """The distinct states one operator's pool visits, and the partition any phi makes of them."""

    def __init__(self, setting: str, op: str) -> None:
        table, a = _table(pool_dir(setting) / f"pool_{op}")
        self.cols = list(table.columns)
        now = np.asarray(a["now"], dtype=np.int64)
        nxt = np.asarray(a["next"], dtype=np.int64)
        states = np.unique(np.concatenate([now, nxt[nxt >= 0]]))
        self.codes = _codes(table)[states]
        self.n_states = len(states)
        self.cache: dict[tuple[str, ...], np.ndarray] = {}

    def labels(self, kept: list[str]) -> np.ndarray:
        key = tuple(sorted(kept))
        if key not in self.cache:
            missing = [c for c in key if c not in self.cols]
            if missing:
                raise ValueError(f"phi variables not in the pool's columns: {missing}")
            idx = [self.cols.index(c) for c in key]
            self.cache[key] = _group(*self.codes[:, idx].T) if idx else np.zeros(self.n_states, dtype=np.int64)
        return self.cache[key]


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    joint = _group(a, b)
    return int(a.max()) == int(b.max()) == int(joint.max())


def ari(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index of two labelings of the same states (1.0: identical partitions)."""
    def pairs(x: np.ndarray) -> float:
        return float((x * (x - 1) / 2).sum())
    n = len(a)
    _, cont = np.unique(np.stack([a, b], axis=1), axis=0, return_counts=True)
    index, sa, sb = pairs(cont), pairs(np.bincount(a)), pairs(np.bincount(b))
    total = n * (n - 1) / 2
    expected = sa * sb / total if total else 0.0
    top = (sa + sb) / 2
    return 1.0 if top == expected else (index - expected) / (top - expected)


def kept(record: dict[str, Any], nodes: Any, where: str = "final") -> dict[str, list[str]]:
    dbns = ({op: f["dbn"] for op, f in record["final"].items()} if where == "final"
            else record["rounds"][1]["trained_on"])  # fmt: skip
    return {op: sorted(rebuild(nodes[op], d).kept()) for op, d in dbns.items()}


def compare(parts: dict[str, Partitioner], a: dict[str, list[str]], b: dict[str, list[str]]) -> dict[str, Any]:
    ops = sorted(set(a) & set(b))
    eq = {op: same_partition(parts[op].labels(a[op]), parts[op].labels(b[op])) for op in ops}
    ar = {op: ari(parts[op].labels(a[op]), parts[op].labels(b[op])) for op in ops}
    return {"same_vars": all(a[op] == b[op] for op in ops), "same_partition": all(eq.values()),
            "min_ari": min(ar.values()),
            "ops_differing": "|".join(op for op in ops if a[op] != b[op]),
            "ops_partition_differing": "|".join(op for op in ops if not eq[op])}  # fmt: skip


def load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def prompt_runs(setting: str, n: int) -> dict[str, Path]:
    """Per prompt, the folder of LLM-start k64 runs of this setting and N."""
    out = {MAIN_PROMPT[setting]: K64 / f"steps_{n}" / "runs"}
    for prompt in ("v1", "reward-parent", "v2"):
        d = PROMPTS_ROOT / prompt / f"steps_{n}" / "runs"
        if d.exists() and prompt not in out:
            out[prompt] = d
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    modal: dict[str, Any] = {}
    for setting in SETTINGS:
        make_pool(setting)
        problem = problem_of(*split(setting), "1d")
        nodes = problem.node_sets()
        parts = {op: Partitioner(setting, op) for op in problem.operators}
        finals: Counter = Counter()
        for n in NS:
            for start in START:
                for seed in SEEDS:
                    r = load(K64 / f"steps_{n}" / "runs" / file_name(setting, start, seed))
                    o = load(folder("on", n, setting, start) / "runs" / file_name(setting, start, seed))
                    if o is not None and r is None and setting == "boxworld" and len(o["rounds"]) > 1:
                        rows.append({"comparison": "old run: final vs iteration 1", "setting": setting, "N": n, "start": start,
                                     "seed": seed, "a": "final", "b": "iteration 1",
                                     **compare(parts, kept(o, nodes), kept(o, nodes, "iteration 1"))})
                    if r is None:
                        continue
                    fin = kept(r, nodes)
                    if n in (25_000, 100_000):
                        finals[tuple((op, tuple(v)) for op, v in sorted(fin.items()))] += 1
                    if o is not None and setting == "boxworld" and len(o["rounds"]) > 1:
                        rows.append({"comparison": "old run: final vs iteration 1", "setting": setting, "N": n, "start": start,
                                     "seed": seed, "a": "final", "b": "iteration 1",
                                     **compare(parts, kept(o, nodes), kept(o, nodes, "iteration 1"))})
                    if o is not None:
                        rows.append({"comparison": "P7 final vs old run", "setting": setting, "N": n, "start": start,
                                     "seed": seed, "a": "k64", "b": "old", **compare(parts, fin, kept(o, nodes))})
                    if setting == "boxworld" and len(r["rounds"]) > 1:
                        rows.append({"comparison": "final vs iteration 1", "setting": setting, "N": n, "start": start,
                                     "seed": seed, "a": "final", "b": "iteration 1",
                                     **compare(parts, fin, kept(r, nodes, "iteration 1"))})
            runs = prompt_runs(setting, n)
            for (pa, da), (pb, db) in combinations(sorted(runs.items()), 2):
                for seed in SEEDS:
                    ra, rb = load(da / file_name(setting, "1d", seed)), load(db / file_name(setting, "1d", seed))
                    if ra and rb:
                        rows.append({"comparison": "P1 across prompts", "setting": setting, "N": n, "start": "1d",
                                     "seed": seed, "a": pa, "b": pb, **compare(parts, kept(ra, nodes), kept(rb, nodes))})
        if setting == "boxworld":
            top, count = finals.most_common(1)[0]
            phi = {op: list(v) for op, v in top}
            per_op = {op: Counter() for op in phi}
            for key, c in finals.items():
                for op, v in key:
                    per_op[op][v] += c
            modal = {"runs": sum(finals.values()), "count": count, "phi": phi,
                     "per_op": {op: per_op[op].most_common(1)[0] for op in phi},
                     "vs": {}}  # fmt: skip
            refs = {"dfoci_pos": POS, "D-FOCI (RePReL)": {op: dfoci_columns(op, parts[op].cols) for op in phi}}
            for name, ref in refs.items():
                for which, cand in (("modal joint phi", phi), ("modal phi per operator",
                                                               {op: list(per_op[op].most_common(1)[0][0]) for op in phi})):
                    modal["vs"][(name, which)] = {
                        op: (same_partition(parts[op].labels(cand[op]), parts[op].labels(ref[op])),
                             ari(parts[op].labels(cand[op]), parts[op].labels(ref[op])),
                             len(np.unique(parts[op].labels(cand[op]))), len(np.unique(parts[op].labels(ref[op]))),
                             parts[op].n_states) for op in phi}  # fmt: skip
    with (OUT / "pairs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "report.md").write_text(report(rows, modal))
    print(f"{len(rows)} comparisons -> {OUT}")
    return 0


def report(rows: list[dict[str, Any]], modal: dict[str, Any]) -> str:
    L = ["# Phi compared by partition on a fixed pool", "",
         f"Pool per setting: {POOL_STEPS:,} uniform-random steps, seed {POOL_SEED}; the distinct states it visits. "
         "Partition-equivalent: every operator groups those states identically. ARI: adjusted Rand index, minimum over "
         "operators, median [min–max] over the pairs. Script: `scripts/dynabs_phi_partition.py`.", ""]
    for comp, title in (("P7 final vs old run", "P7: k = 64 final phi vs the old burst run's"),
                        ("final vs iteration 1", "Box World, k = 64 runs: final phi vs iteration-1 phi"),
                        ("old run: final vs iteration 1", "Box World, old burst runs (the fixed-pool report's runs): final phi vs iteration-1 phi"),
                        ("P1 across prompts", "P1: final phi across prompts (LLM start, same seed)")):
        c = [r for r in rows if r["comparison"] == comp]
        L += [f"## {title}", ""]
        if not c:
            L += ["No pairs yet (the runs of a second prompt do not exist).", ""]
            continue
        L += ["| setting | start / prompts | N | pairs | same variables | same partition | differ by variables but same partition | min ARI |",
              "|---|---|---|---|---|---|---|---|"]
        keys = sorted({(r["setting"], r["start"] if comp != "P1 across prompts" else f"{r['a']} vs {r['b']}", r["N"]) for r in c},
                      key=lambda k: (SETTINGS.index(k[0]), k[1], k[2]))
        for s, st, n in keys:
            g = [r for r in c if r["setting"] == s and r["N"] == n
                 and (r["start"] if comp != "P1 across prompts" else f"{r['a']} vs {r['b']}") == st]
            ar = [r["min_ari"] for r in g]
            rescued = sum((not r["same_vars"]) and r["same_partition"] for r in g)
            L.append(f"| {LABEL[s]} | {START.get(st, st)} | {n // 1000}K | {len(g)} | {sum(r['same_vars'] for r in g)} | "
                     f"{sum(r['same_partition'] for r in g)} | {rescued} of {sum(not r['same_vars'] for r in g)} | "
                     f"{statistics.median(ar):.3f} [{min(ar):.3f}–{max(ar):.3f}] |")
        L.append("")
        if comp == "P7 final vs old run":
            L += ["P7 per setting and start (pooled over N; held at >= 80%):", ""]
            for s in SETTINGS:
                for st in START:
                    g = [r for r in c if r["setting"] == s and r["start"] == st]
                    if g:
                        v, p = sum(r["same_vars"] for r in g), sum(r["same_partition"] for r in g)
                        L.append(f"- {LABEL[s]}, {START[st]}: by variables {v}/{len(g)} "
                                 f"({'held' if v >= 0.8 * len(g) else 'failed'}); by partition {p}/{len(g)} "
                                 f"({'held' if p >= 0.8 * len(g) else 'failed'})")
            L.append("")
    if modal:
        L += ["## Box World: Ours' modal final phi vs dfoci_pos and D-FOCI (RePReL)", "",
              f"k = 64 runs at N = 25K and 100K on disk: {modal['runs']}. Modal joint phi ({modal['count']} runs): "
              + "; ".join(f"{op}: {', '.join(v)}" for op, v in modal["phi"].items()) + ".",
              "Modal per operator: " + "; ".join(f"{op} ({c} runs): {', '.join(v)}" for op, (v, c) in modal["per_op"].items()) + ".",
              "", "| reference | Ours' phi | operator | same partition | ARI | groups (Ours) | groups (reference) | pool states |",
              "|---|---|---|---|---|---|---|---|"]
        for (name, which), per in modal["vs"].items():
            for op, (eq, a, ga, gb, ns) in per.items():
                L.append(f"| {name} | {which} | {op} | {'yes' if eq else 'no'} | {a:.3f} | {ga} | {gb} | {ns} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
