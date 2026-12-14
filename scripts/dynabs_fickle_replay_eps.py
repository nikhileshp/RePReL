"""Replay the add/remove decisions of a stored Fickle Taxi run at another epsilon.

Usage::

    env PYTHONPATH=$PWD PYTHONHASHSEED=0 python scripts/dynabs_fickle_replay_eps.py RUN EPS

``RUN`` names a record in ``results/dynabs/fickle/runs`` (e.g. ``1p_taxi_p1_3000``). Each
operator starts from the DBN the run started round 0 with; every stored round's rows are
then fed through ``reprel.dynabs.loop.feed`` with the run's settings, ``epsilon`` replaced
by ``EPS``, and the model and update state are carried from round to round as the loop
does. Prints JSON with the replayed and the recorded final parents.

The rows are those the original run logged, under its own models and policies: a real run
at ``EPS`` would log different rows from round 1 on, so later rounds are an approximation.
Round 0 is exact. At the run's own epsilon the replay gives the recorded final DBN.

Needs the raw rows in ``results/dynabs/fickle/raw/RUN`` (not in git).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import reprel.dynabs.loop as loop
from dynabs_problems import make_problem
from reprel.abstraction.dbn import DBN
from reprel.data_driven.stored import load_rows
from reprel.dynabs.rows import GroundView
from reprel.dynabs.settings import Settings
from reprel.dynabs.update import UpdateState

OUT = Path("results/dynabs/fickle")
SLIP, FICKLE = 0.2, 0.3

# The stored table is a plain CodedRows, so loop.view_of would build a view without the
# out-of-scope part; the loop itself had it (full_state). Rebuild the GroundView instead.
_hidden: dict[str, list[Any]] = {}


def _ground_view(table, arrays, rows, columns):  # type: ignore[no-untyped-def]
    return GroundView(table, arrays, rows, columns, _hidden["values"])


loop.view_of = _ground_view  # type: ignore[assignment]


def read_record(run: str) -> dict[str, Any]:
    """The run record, plain or gzipped."""
    plain = OUT / "runs" / f"{run}.json"
    if plain.exists():
        return json.loads(plain.read_text())
    with gzip.open(plain.with_suffix(".json.gz"), "rt") as handle:
        return json.load(handle)


def replay(run: str, epsilon: float) -> tuple[dict[str, Any], dict[str, dict[str, list[str]]]]:
    """(record, operator -> replayed final parents)."""
    record = read_record(run)
    nodes = make_problem("taxi", record["passengers"], SLIP, FICKLE).node_sets()
    settings = dataclasses.replace(Settings(**record["settings"]), epsilon=epsilon)
    out = {}
    for op in ("pickup", "drop"):
        start = record["rounds"][0]["candidates"][op][0]["before"]["parents"]
        dbn = DBN(nodes[op], {k: frozenset(v) for k, v in start.items()})
        state = UpdateState()
        for r in range(len(record["rounds"])):
            table, arrays, small = load_rows(OUT / "raw" / run / f"round_{r}_{op}")
            _hidden["values"] = small.get("hidden_values", [()])
            fed = loop.feed(table, arrays, arrays["scope"], dbn, settings, state=state,
                            round_index=r)  # fmt: skip
            dbn, state = fed.dbn, fed.state
        out[op] = {k: sorted(v) for k, v in dbn.parents.items()}
    return record, out


if __name__ == "__main__":
    name, eps = sys.argv[1], float(sys.argv[2])
    rec, parents = replay(name, eps)
    print(json.dumps({
        "run": name, "eps": eps, "replayed": parents,
        "recorded": {op: rec["final"][op]["dbn"]["parents"] for op in parents},
    }))  # fmt: skip
