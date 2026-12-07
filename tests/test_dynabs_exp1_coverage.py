"""Coverage per round: every added edge's first one-suspect pair, found in the stored rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dynabs_exp1_coverage as coverage  # noqa: E402

OUT = Path("results/dynabs/exp1")


def test_edges_from_the_edge_check_also_have_a_one_suspect_pair() -> None:
    record = json.loads((OUT / "runs" / "1g_grabber_3000.json").read_text())
    entries = coverage.of_run(record, OUT)
    added = [x for e in entries for x in e["edges"] if x["action"] == "add"]
    assert added and {x["basis"] for x in added} >= {"proven", "edge_check_missing"}
    # One learner per round; the first pair of every added edge lies inside the round.
    assert all(e["learners"] == 1 for e in entries)
    assert all(x["first_one_suspect_step"] is not None for x in added)
    assert all(0 <= x["first_one_suspect_step"] <= e["steps"] for e in entries
               for x in e["edges"] if x["action"] == "add")  # fmt: skip
