"""Why the Fickle Taxi refinement does not add dest-fixed(P): the CMI behind the rule.

Usage::

    env PYTHONPATH=$PWD python scripts/dynabs_fickle_cmi_check.py RUN [RUN ...]

For every stored round of the drop operator of each run (e.g. ``1p_taxi_p1_3000``),
prints the plug-in and the Miller-Madow corrected CMI(X ; T' | every other variable, the
out-of-scope part, action) for a few edges: the quantity the stochastic refinement compares
with epsilon before it adds X -> T. Also prints how many rows change the destination and
how many rows have each value of dest-fixed(P).

Needs the raw rows in ``results/dynabs/fickle/raw/RUN`` (not in git).
"""

from __future__ import annotations

import pickle
import sys

import numpy as np

from reprel.dynabs.epsilon import _joint, cmi, cmi_corrected

RAW = "results/dynabs/fickle/raw"
EDGES = (
    ("dest-fixed(P)", "dest(P,Location)"),
    ("at(taxi,Location)", "dest(P,Location)"),
    ("dest-fixed(P)", "at(taxi,Location)"),  # not an edge of the environment
)


def load(run: str, op: str, rnd: int):  # type: ignore[no-untyped-def]
    """Per-column codes of the now and next values, the action and the hidden part."""
    z = np.load(f"{RAW}/{run}/round_{rnd}_{op}.npz")
    with open(f"{RAW}/{run}/round_{rnd}_{op}.pkl", "rb") as handle:
        meta = pickle.load(handle)  # noqa: S301 - a file this pipeline wrote
    scope = z["scope"].astype(bool)
    values, columns = meta["values"], list(meta["columns"])
    codes: dict[str, int] = {}

    def column(rows: np.ndarray, i: int) -> np.ndarray:
        return np.array([codes.setdefault(repr(values[v][i]), len(codes)) for v in rows])

    now = {c: column(z["now"][scope], i) for i, c in enumerate(columns)}
    nxt = {c: column(z["next"][scope], i) for i, c in enumerate(columns)}
    return columns, now, nxt, z["action"][scope].astype(np.int64), z["hidden"][scope]


def main(runs: list[str]) -> None:
    for run in runs:
        for rnd in range(10):
            try:
                columns, now, nxt, action, hidden = load(run, "drop", rnd)
            except FileNotFoundError:
                break
            print(f"{run} round {rnd} drop rows={len(action)}")
            for x, t in EDGES:
                given = _joint(action, hidden.astype(np.int64),
                               *[now[c] for c in columns if c != x])  # fmt: skip
                plug, corr = cmi(now[x], nxt[t], given), cmi_corrected(now[x], nxt[t], given)
                print(f"   CMI({x}; {t}' | rest)  plug-in={plug:.5f}  corrected={corr:.5f}")
            changed = now["dest(P,Location)"] != nxt["dest(P,Location)"]
            counts = np.unique(now["dest-fixed(P)"], return_counts=True)[1]
            print(f"   dest changes: {changed.sum()} of {len(action)} rows ({changed.mean():.4%});"
                  f" rows by dest-fixed value: {counts}")  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:])
