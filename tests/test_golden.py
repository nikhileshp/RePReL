"""Default settings must reproduce the outputs recorded at ``bdb71a6`` exactly."""

from pathlib import Path

from tests.golden import DIGEST, METRICS, golden_run


def test_default_settings_reproduce_the_reference_run(tmp_path: Path) -> None:
    metrics, digest = golden_run(tmp_path)
    assert metrics == METRICS.read_text()
    assert digest == DIGEST.read_text().strip()
