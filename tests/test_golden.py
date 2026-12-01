"""Default settings must reproduce the outputs recorded at ``bdb71a6`` exactly."""

from pathlib import Path

from tests.golden import DIGEST, METRICS, golden_run


def test_default_settings_reproduce_the_reference_run(tmp_path: Path) -> None:
    """The executor changes of this branch leave a default run bit-for-bit unchanged.

    ``tests/golden.py`` holds a short Taxi training run (``reprel_dfoci``, seed 0) whose
    outputs were stored at commit ``bdb71a6``, before the subtask code was reworked. All new
    behaviour is behind options that are off by default, so the same run must still give
    the same numbers.
    """
    # run the reference config now: the text of metrics.csv and a SHA-256 over all logged
    # transitions
    metrics, digest = golden_run(tmp_path)
    # the evaluation metrics are identical, character for character
    assert metrics == METRICS.read_text()
    # every transition (state, action, reward, operator) is identical; the log is compared
    # through its digest because the full log is tens of megabytes
    assert digest == DIGEST.read_text().strip()
