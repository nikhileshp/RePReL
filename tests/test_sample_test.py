"""The final test reads every pick from its own run, and the table reads the saved scores."""

import json

import numpy as np

from reprel.rddl import grid_run as gr
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import sample_efficiency as se
from reprel.rddl import sample_test as st


def test_every_pick_is_a_working_candidate_of_its_run():
    for dom in se.NAMES:
        for m in st.METHODS:
            for b in se.BUDGETS:
                for n in range(se.RUNS):
                    got = st.picked(m, dom, b, n)
                    assert set(got) == set(nf.OPS[dom])
                    for op, cid in got.items():
                        assert st.candidate(m, dom, op, b, n, cid)["phi"] is not None


def test_table_compares_run_by_map(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(st, "HOME", tmp_path)
    for dom in se.NAMES:
        res = {f"{st.name_of(m, b, n)}|{t}|{s}": [0.5 + 0.25 * (m == "staged")] * 4
               for m in st.METHODS for b in se.BUDGETS for n in range(se.RUNS)
               for t in nf.TESTS[dom] for s in gr.SEEDS}
        (tmp_path / f"{dom}.json").write_text(json.dumps(res))
    x = st.success("goldminer", "staged", 100_000)
    assert len(x) == len(nf.TESTS["goldminer"]) and np.allclose(x[0], 0.75) and x[0].shape == (5, 4)
    st.table()
    out = capsys.readouterr().out
    assert "+0.250 [+0.250, +0.250]" in out and "+0.000 [+0.000, +0.000]" in out
