"""Learning speed: steps to first reach 0.9 of the final success, and mean curves."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dynabs_exp1_compare as compare  # noqa: E402

CURVE = [{"steps": 5000, "success": 0.0}, {"steps": 10000, "success": 0.5},
         {"steps": 15000, "success": 0.95}, {"steps": 20000, "success": 0.8},
         {"steps": 25000, "success": 1.0}]  # fmt: skip


def test_steps_to_reach_a_share_of_the_final_success() -> None:
    # 0.9 of the final 1.0 is first reached at 15,000 steps.
    assert compare.steps_to_share(CURVE) == 15000
    # A final success of 0 is reached at once: no learning to time.
    assert compare.steps_to_share([{"steps": 5000, "success": 0.0}]) is None


def test_the_mean_curve_over_runs() -> None:
    other = [{**p, "success": 1.0} for p in CURVE]
    assert compare.mean_curve([CURVE, other])[1] == (10000, 0.75)
