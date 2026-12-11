# ruff: noqa: E501
"""Box World: does refinement fix the expert D-FOCI's aliasing? Read-only, stored runs.

For every Ours run in Box World (LLM start 1d and PDDL start 1p, full_state on, N = 10K-100K,
seeds 3000-3009) and every iteration (round r trained on ``rounds[r].trained_on``; then the final
DBN), the iteration's own rows (``raw/<run>/round_<r>_<op>``, ``final_<op>``) are grouped two ways:

- by Ours' phi at that iteration (the kept variables of the DBN trained on, ``DBN.kept``);
- by D-FOCI (RePReL), expressed in the same lifted node columns: every ``neighbor(Dir, *)``
  node, ``agent-at(Sensed)``, ``direction(<target>,Dir)`` and ``own(K)`` (pick_key) or
  ``open(L)`` (unlock), as the original code's substring filter keeps them.

For each: the share of rows in groups (phi(s), action) whose rows disagree on the reward, the
ending or phi(s') (``dynabs_replay_compare.test``). Approximation: the node columns are the
loop's lifted variables, so D-FOCI's grounding of other objects inside ``neighbor`` is the node's.

Writes ``results/dynabs/boxworld_aliasing/{rows.csv,summary_own_rows.md}`` (superseded by pool_summary.md).

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_boxworld_aliasing.py [--workers 2]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_epsilon_replay import rebuild
from dynabs_exp1 import problem_of
from dynabs_exp1_coverage import _table
from dynabs_fullstate_n import NS, file_name, folder

OUT = Path("results/dynabs/boxworld_aliasing")
STARTS = ("1d", "1p")
NAMES = {"1d": "Ours (LLM start)", "1p": "Ours (PDDL start)"}


def dfoci_columns(op: str, cols: list[str]) -> list[str]:
    target = "K" if op == "pick_key" else "L"
    keep = [c for c in cols if c.startswith("neighbor(") or c == "agent-at(Sensed)"
            or c == f"direction({target},Dir)"
            or c == (f"own({target})" if op == "pick_key" else f"open({target})")]  # fmt: skip
    return keep


def _codes(table: Any) -> np.ndarray:
    """Per value-code, the per-column integer codes of its values (one row per code)."""
    vals = sorted(table.values.items(), key=lambda kv: kv[1])
    width = len(table.columns)
    out = np.zeros((len(vals) + 1, width), dtype=np.int64)
    for j in range(width):
        seen: dict[Any, int] = {}
        for vs, code in vals:
            out[code, j] = seen.setdefault(vs[j], len(seen))
    return out


def _group(*cols: np.ndarray) -> np.ndarray:
    return np.unique(np.stack(cols, axis=1), axis=0, return_inverse=True)[1].ravel()


def _many(group: np.ndarray, value: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Per group: does it have more than one distinct value (over the masked rows)?"""
    g, v = (group, value) if mask is None else (group[mask], value[mask])
    pairs = np.unique(np.stack([g, v], axis=1), axis=0)
    return np.bincount(pairs[:, 0], minlength=group.max() + 1) > 1


def conflict(table: Any, arrays: Any, kept: list[str]) -> dict[str, Any]:
    """Share of rows in (phi(s), action) groups that disagree on reward, ending or phi(s')
    (``dynabs_replay_compare.test``, vectorised)."""
    cols = list(table.columns)
    idx = [cols.index(c) for c in kept if c in cols]
    codes = _codes(table)[:, idx] if idx else np.zeros((len(table.values) + 1, 1), dtype=np.int64)
    now = _group(*codes[np.asarray(arrays["now"], dtype=np.int64)].T)
    nxt_raw = np.asarray(arrays["next"], dtype=np.int64)
    nxt = _group(*codes[np.clip(nxt_raw, 0, None)].T)
    action = np.asarray(arrays["action"], dtype=np.int64)
    done = np.asarray(arrays["done"]).astype(np.int64)
    reward = np.asarray(arrays["reward"]).astype(np.int64)
    group = _group(now, action)
    bad = _many(group, reward) | _many(group, done) | _many(group, nxt, (done == 0) & (nxt_raw >= 0))
    return {"groups": int(group.max() + 1), "rows_in_conflict": float(bad[group].mean())}


def one(job: tuple[int, str, int]) -> list[dict[str, Any]]:
    n, start, seed = job
    name = file_name("boxworld", start, seed)
    path = folder("on", n, "boxworld", start) / "runs" / name
    if not path.exists():
        return []
    record = json.loads(path.read_text())
    nodes = problem_of("boxworld", 1, record["condition"]).node_sets()
    raw_dir = path.parent.parent / "raw" / Path(name).stem
    out = []
    stages = [(f"iteration {r}", f"round_{r}", rnd["trained_on"]) for r, rnd in enumerate(record["rounds"])]
    stages.append(("final", "final", {op: f["dbn"] for op, f in record["final"].items()}))
    for label, stem, dbns in stages:
        for op, dbn in dbns.items():
            raw = raw_dir / f"{stem}_{op}"
            if not raw.with_suffix(".npz").exists():
                continue
            phi = sorted(rebuild(nodes[op], dbn).kept())
            table, arrays = _table(raw)
            d = dfoci_columns(op, list(table.columns))
            ours, expert = conflict(table, arrays, phi), conflict(table, arrays, d)
            out.append({"N": n, "start": start, "seed": seed, "stage": label, "operator": op,
                        "rows": len(arrays["now"]), "phi": "|".join(phi),
                        "ours_conflict": ours["rows_in_conflict"], "ours_groups": ours["groups"],
                        "dfoci_conflict": expert["rows_in_conflict"], "dfoci_groups": expert["groups"]})  # fmt: skip
    return out


def med(v: list[float]) -> str:
    return f"{statistics.median(v):.3f} [{min(v):.3f}–{max(v):.3f}]" if v else "—"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    jobs = [(n, s, seed) for n in NS for s in STARTS for seed in range(3000, 3010)]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for found in pool.map(one, jobs):
            rows += found
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Box World: share of rows in conflicting groups, Ours' phi vs D-FOCI (RePReL), per iteration", "",
             "Rows: each iteration's own rows. Conflict: a (phi(s), action) group whose rows disagree on the "
             "reward, the ending or phi(s'). Median [min–max] over seeds. Script: `scripts/dynabs_boxworld_aliasing.py`.", ""]
    for op in ("pick_key", "unlock"):
        lines += [f"## {op}", "", "| start | N | stage | seeds | Ours' phi | D-FOCI (RePReL) |", "|---|---|---|---|---|---|"]
        for start in STARTS:
            for n in NS:
                cell = [r for r in rows if (r["start"], r["N"], r["operator"]) == (start, n, op)]
                order = sorted({r["stage"] for r in cell}, key=lambda s: (s == "final", s))
                for st in order:
                    c = [r for r in cell if r["stage"] == st]
                    lines.append(f"| {NAMES[start]} | {n // 1000}K | {st} | {len(c)} | {med([r['ours_conflict'] for r in c])} | "
                                 f"{med([r['dfoci_conflict'] for r in c])} |")
        lines.append("")
    (OUT / "summary_own_rows.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} rows from {len({(r['N'], r['start'], r['seed']) for r in rows})} runs -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
