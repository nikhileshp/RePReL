"""The held-out pick among the proposer's candidates: the highest strict zero-shot success on a
training map left out of the training values (mean over the training maps), then the fewest
abstract states. No test map is used.

    uv run python -m reprel.rddl.taxi_heldout --op drop
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .taxi_d2l import layout_key
from .taxi_exact import OUT
from .taxi_zeroshot_ties import choices
from .zeroshot_ties import expected


def held_out(cand: dict, rows: list, data: dict, maps: dict[int, str]) -> tuple[float, int]:
    """(mean success over the left-out maps, abstract states on all training maps)."""
    full, got = tf.TestMDP(cand, rows, data), []
    for m in sorted(set(maps.values())):
        q = tf.train_values(cand, [r for r in rows if maps[r[0]] != m], data)
        choice = choices(full, q)[0]
        got.append(expected({s: c for s, c in choice.items() if maps[s[1]] == m and c},
                            [s for s in full.states if maps[s[1]] == m], tf.MAX_STEPS))
    return float(np.mean(got)), len(set(full.x.values()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--op", required=True, choices=["pickup", "drop"])
    a = ap.parse_args(argv)
    rows, data = tp.load_rows(a.op)
    maps = {i: layout_key(data["model"].states[i]) for i in {r[0] for r in rows}}
    res = []
    for f in sorted((OUT / "proposals/main" / a.op).glob(f"r*/answer_{a.op}.json")):
        if not f.parent.name[1:].isdigit():
            continue
        for k, c in enumerate(json.loads(f.read_text())["candidates"]):
            try:
                h, n = held_out(c, rows, data, maps)
            except Exception as e:  # noqa: BLE001 - a proposer bug is a failed candidate
                print(f.parent.name, k, "error", e)
                continue
            res.append({"candidate": f"{f.parent.name}c{k}", "held_out": h, "abstract_states": n})
    res.sort(key=lambda r: (-round(r["held_out"], 6), r["abstract_states"]))
    out = OUT / "summary" / f"held_out_{a.op}.json"
    out.write_text(json.dumps(res, indent=1))
    for r in res[:6]:
        print(a.op, r["candidate"], r["abstract_states"], "states, held-out", round(r["held_out"], 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
