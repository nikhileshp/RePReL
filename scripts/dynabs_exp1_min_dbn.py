"""Exact minimum DBN from a run's trajectories, against the loop's final DBN (README 3l).

For every finished run of 1b, 1c, 1d (``llm/llama3.3-70b``) and 1g (``runs``) in the five
settings (100,000 steps per round), per operator and target (reward, termination, the
next value of each predicate): the smallest sets S of predicates such that, over the
in-scope rows of all the run's rounds, any two rows with the same action, the same values
on S and the same out-of-scope part have the same target value. Two rows that agree on the
out-of-scope part and differ in the target form a singleton or non-singleton conflict set
(the predicates they differ in); S is a hitting set of all of them, and the smallest S a
minimum hitting set. Rows that differ out of scope (mixed conflict sets, missing-predicate
conflicts) constrain nothing, as in the loop. Every subset of the operator's predicates
(at most 5) is checked, so the minimum and the number of minima are exact.

Compared with the loop's final DBN (state parents of the target among the predicates):
whether they contain a minimum, edges beyond the minimum (beyond the nearest minimum when
there are several), and whether the target is one the loop compares (reward, termination,
or a predicate the final DBN keeps).

Usage:
    uv run python scripts/dynabs_exp1_min_dbn.py [--workers 2]

Writes ``results/dynabs/exp1/min_dbn/{targets.csv,summary.md}``. No training, no LLM call.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1_starts import kept_of

from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/exp1")
LLM = OUT / "llm/llama3.3-70b"
SETTINGS = ("switches", "grabber", "taxi_p1", "taxi_p2", "taxi_p3")
CONDITIONS = {"1b": LLM, "1c": LLM, "1d": LLM, "1g": OUT}


def load_rounds(raw: Path, op: str) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    """The in-scope rows of every round of one operator, with one decoding table."""
    parts, values, hidden = [], {}, {}
    columns: tuple[str, ...] | None = None
    for path in sorted(raw.glob(f"round_*_{op}.npz")):
        z = np.load(path)
        meta = pickle.load(path.with_suffix(".pkl").open("rb"))  # noqa: S301 - our own files
        columns = columns or tuple(meta["columns"])
        if tuple(meta["columns"]) != columns:
            raise ValueError(f"{path}: columns differ between rounds")
        scope = z["scope"].astype(bool)
        # Codes are per round: decode to global codes through the value tuples.
        to_value = [values.setdefault(v, len(values)) for v in meta["values"]]
        to_hidden = [hidden.setdefault(h, len(hidden)) for h in meta["hidden_values"]]
        parts.append({
            "now": np.asarray(to_value, dtype=np.int64)[z["now"][scope]],
            "next": np.asarray(to_value, dtype=np.int64)[z["next"][scope]],
            "hidden": np.asarray(to_hidden, dtype=np.int64)[z["hidden"][scope]],
            "action": np.array([meta["actions"][a] for a in z["action"][scope]], dtype=object),
            "reward": np.array([meta["rewards"][r] for r in z["reward"][scope]]),
            "ending": np.array([meta["endings"][e] for e in z["done"][scope]], dtype=object),
        })  # fmt: skip
    if not parts:
        return None
    rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return rows, {"columns": columns, "values": list(values)}


def sufficient(keys: np.ndarray, target: np.ndarray) -> bool:
    """True when rows with the same key never differ in the target."""
    seen: dict[Any, Any] = {}
    for k, t in zip(map(tuple, keys), target, strict=True):
        if seen.setdefault(k, t) != t:
            return False
    return True


def minima(rows: dict[str, np.ndarray], table: dict[str, Any],
           target: np.ndarray) -> list[frozenset[str]]:  # fmt: skip
    """Every smallest predicate set that decides ``target`` on these rows."""
    columns = table["columns"]
    values = table["values"]
    # One column per predicate: the predicate's value (index of the value tuple slot).
    per = {c: np.array([hash(values[v][i]) for v in rows["now"]]) for i, c in enumerate(columns)}
    action = np.array([hash(a) for a in rows["action"]])
    base = np.stack([action, rows["hidden"]], axis=1)
    for size in range(len(columns) + 1):
        found = []
        for subset in combinations(columns, size):
            keys = np.concatenate([base, np.stack([per[c] for c in subset], axis=1)], axis=1) \
                if subset else base
            if sufficient(keys, target):
                found.append(frozenset(subset))
        if found:
            return found
    return []


def one(job: tuple[str, str, int]) -> list[dict[str, Any]]:
    condition, setting, seed = job
    base = CONDITIONS[condition]
    name = f"{condition}_{setting}_{seed}"
    record = json.loads((base / "runs" / f"{name}.json").read_text())
    rows_out = []
    for op, final in record["final"].items():
        loaded = load_rounds(base / "raw" / name, op)
        if loaded is None:
            continue
        rows, table = loaded
        columns = table["columns"]
        values = table["values"]
        parents = {t: set(ps) & set(columns) for t, ps in final["dbn"]["parents"].items()}
        edges = {(p, t) for t, ps in parents.items() for p in ps}
        kept = kept_of(edges, set(columns))
        targets = {"reward": rows["reward"], "terminated": rows["ending"]}
        for i, c in enumerate(columns):
            targets[c] = np.array([hash(values[v][i]) for v in rows["next"]])
        for target, series in targets.items():
            began = time.monotonic()
            found = minima(rows, table, series)
            have = parents.get(target, set())
            contains = [m for m in found if m <= have]
            nearest = min(found, key=lambda m: len(have - m)) if found else frozenset()
            rows_out.append({
                "condition": condition, "setting": setting, "seed": seed, "operator": op,
                "target": target, "compared": target in ("reward", "terminated") or
                target in kept, "rows": len(series),
                "minimum_size": len(found[0]) if found else "",
                "minima": len(found), "unique": len(found) == 1,
                "minimum": " | ".join(", ".join(sorted(m)) for m in found),
                "final_parents": ", ".join(sorted(have)),
                "final_contains_a_minimum": bool(contains),
                "edges_beyond_minimum": len(have - nearest),
                "missing_from_nearest_minimum": len(nearest - have),
                "seconds": round(time.monotonic() - began, 3),
            })  # fmt: skip
    return rows_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT / "min_dbn")
    parser.add_argument("--only", type=int, default=None, help="first N runs (smoke test)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with run_log("dynabs_exp1_min_dbn", args.out, argv):
        jobs = [(c, s, int(p.stem.rsplit("_", 1)[1]))
                for c, base in CONDITIONS.items() for s in SETTINGS
                for p in sorted((base / "runs").glob(f"{c}_{s}_*.json"))]  # fmt: skip
        jobs = jobs[: args.only] if args.only else jobs
        began = time.monotonic()
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [r for found in pool.map(one, jobs) for r in found]
        with (args.out / "targets.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        note(f"{len(jobs)} runs, {len(rows)} targets, {time.monotonic() - began:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
