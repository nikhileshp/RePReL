"""The DBN-building GIFs: names, row layout, pair search, frame shortening, one whole run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dynabs_dbn_draw as draw  # noqa: E402
import dynabs_dbn_story as story  # noqa: E402
import dynabs_exp1_dbn_gif as gif  # noqa: E402

OUT = Path("results/dynabs/exp1")


def test_short_names_and_next_values() -> None:
    assert draw.short("at(taxi,Location)") == "taxi at"
    assert draw.short("in(P,taxi)") == "P in taxi"
    assert draw.short("delivered(P)") == "P delivered"
    assert draw.next_name("dest(P,Location)") == "P dest′"
    assert draw.next_name("terminated") == "subtask ended"


def test_rows_keep_the_given_order_for_every_dbn_of_an_operator() -> None:
    final = {"b": ["a"], "reward": ["b"]}
    truth = {"a": ["a"], "b": ["b"], "reward": ["a", "b"], "terminated": ["wall"]}
    rows = draw.rows_of(["a", "b"], final, truth)
    # One row per variable (now on the left, next on the right), then fixed facts, then
    # reward and subtask ended; the same list draws both DBNs.
    assert rows == ["a", "b", "wall", "reward", "terminated"]


def test_a_column_value_gives_its_atoms() -> None:
    assert story._fill("at(P,Location)", (("l_7_0",),), "p1") == ["at(p1,l_7_0)"]
    assert story._fill("in(P,taxi)", ((),), "p1") == ["in(p1,taxi)"]
    assert story._fill("in(P,taxi)", (), "p1") == []


def rows_of(cols: list[list[int]], hidden: list[int], reward: list[int]) -> story.Rows:
    n = len(cols)
    return story.Rows(("x", "y"), ("go",), np.arange(n), np.zeros(n, dtype=np.int64),
                      np.array(cols), np.array(hidden), {"reward": np.array(reward)},
                      {"reward": [0, 1]}, lambda r: [], lambda r: None)  # type: ignore[arg-type, return-value]  # fmt: skip


def test_the_earliest_one_suspect_pair() -> None:
    # Rows 0 and 2 differ only in x with different rewards (one suspect for x); rows 0 and
    # 1 differ in x and y (several suspects); row 3 differs from row 0 only outside scope.
    rows = rows_of([[0, 0], [1, 1], [1, 0], [0, 0]], [0, 0, 0, 1], [0, 1, 1, 1])
    assert story.pair_for(rows, "reward", ["x"]) == (0, 2)
    assert story.pair_for(rows, "reward", ["x", "y"]) == (0, 1)
    assert story.other_object_pair(rows, "reward") == (0, 3)
    assert story.pair_for(rows, "reward", ["y"]) is None


def test_a_round_with_many_edges_shows_three_and_a_list() -> None:
    edges = [gif.Frame(0, float(i), lambda: None, edge=True, text=str(i)) for i in range(14)]
    other = [gif.Frame(0, 100.0, lambda: None)]
    kept = gif._shorten(edges + other)
    assert sum(f.edge for f in kept) == gif.FULL
    assert len(kept) == gif.FULL + 1 + 1
    few = gif._shorten(edges[:12])
    assert len(few) == 12


def test_one_whole_run_writes_a_gif_and_its_frames(tmp_path: Path) -> None:
    path = gif.build(OUT, "1g_grabber_3000", tmp_path)
    frames = sorted((tmp_path / "1g_grabber_3000").glob("frame_*.png"))
    assert path == tmp_path / "1g_grabber_3000.gif" and path.exists()
    # Start per operator, the legend, at least one edge, the final frame per operator.
    assert len(frames) >= 6


def test_each_frame_starts_from_the_previous_frames_dbn() -> None:
    rd = {"round": 0, "before": {"r": ["a"]}, "after": {"r": ["b", "c"]}}
    story = {"op": [rd]}
    # Frames come in out of the loop's order; the second drops what the first did not add.
    one = gif.Frame(0, 5.0, lambda: None, op="op", seq=1, add=[("b", "r")], drop=[("a", "r")])
    two = gif.Frame(0, 2.0, lambda: None, op="op", seq=0, add=[("c", "r")])
    gif.sequence([one, two], story)
    assert two.box["before"] == {"r": ["a"]}
    assert one.box["before"] == two.box["after"]
    assert set(one.box["after"]["r"]) == {"b", "c"}


def test_frames_that_cannot_give_the_stored_dbn_stop_the_build() -> None:
    rd = {"round": 0, "before": {"r": []}, "after": {"r": ["b"]}}
    frame = gif.Frame(0, 1.0, lambda: None, op="op", add=[("c", "r")])
    try:
        gif.sequence([frame], {"op": [rd]})
    except story.ReplayMismatch:
        return
    raise AssertionError("expected ReplayMismatch")
