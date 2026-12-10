"""Final abstraction of every ``full_state`` on/off run (N = 10K-100K): groups and conflicts left.

No training. For each run of the ``fullstate_n`` comparison (both modes, every N, setting,
start and seed; the 100K ``on`` cells are the stored Table 2 runs, as in
``scripts/dynabs_fullstate_n.py``) and each operator: the final DBN's kept variables (phi),
tested on the run's own final-training rows (``raw/<run>/final_<op>``, all rows) with
``dynabs_replay_compare.test``: distinct (phi(s), action) groups, rows per group, and groups
whose rows disagree on the reward, the ending or phi(s').

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_fullstate_n_final.py [--workers 12]

Writes ``results/dynabs/fullstate_n/analysis/final_phi.json`` (one entry per run and operator).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from dynabs_exp1_coverage import _table
from dynabs_fullstate_n import NS, OUT, SETTINGS, STARTS, file_name, folder
from dynabs_replay_compare import test


def one(job: tuple[str, int, str, str, int]) -> list[dict[str, Any]]:
    """Entries of one run; empty if the run or its final rows are missing."""
    mode, n, setting, start, seed = job
    name = file_name(setting, start, seed)
    path = folder(mode, n, setting, start) / "runs" / name
    if not path.exists():
        return []
    record = json.loads(path.read_text())
    out = []
    for op, final in record["final"].items():
        raw = path.parent.parent / "raw" / Path(name).stem / f"final_{op}"
        if not raw.with_suffix(".npz").exists():
            continue
        table, arrays = _table(raw)
        cols = list(table.columns)
        by_code = {code: vals for vals, code in table.values.items()}
        idx = [cols.index(c) for c in final["kept"]]
        keys = [tuple(by_code[int(c)][j] for j in idx) for c in arrays["now"]]
        nexts = [tuple(by_code[int(c)][j] for j in idx) for c in arrays["next"]]
        found = test(keys, nexts, arrays["action"], arrays["reward"], arrays["done"])
        out.append({"mode": mode, "N": n, "setting": setting, "start": start, "seed": seed,
                    "operator": op, "phi": list(final["kept"]), "rows": len(keys),
                    "file": str(path), **found})  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)
    jobs = [(m, n, s, c, seed) for m in ("on", "off") for n in NS for s in SETTINGS
            for c in STARTS for seed in range(3000, 3010)]  # fmt: skip
    entries: list[dict[str, Any]] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for found in pool.map(one, jobs):
            entries += found
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "final_phi.json").write_text(json.dumps(entries))
    runs = {(e["mode"], e["N"], e["setting"], e["start"], e["seed"]) for e in entries}
    print(f"{len(entries)} (run, operator) entries from {len(runs)} of {len(jobs)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
