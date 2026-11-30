"""Reference run used to prove that default settings reproduce the outputs of ``bdb71a6``.

``python -m tests.golden`` rewrites the reference files; it was run once, at ``bdb71a6``,
before any executor change. The transition log is stored as a SHA-256 of its rows because the
full log is tens of megabytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from reprel.logging.transitions import read_transitions
from reprel.scripts import run as run_script

DATA = Path(__file__).parent / "data"
METRICS = DATA / "golden_p2_seed0_metrics.csv"
DIGEST = DATA / "golden_p2_seed0_transitions.sha256"

CONFIG = """
name: golden
condition: reprel_dfoci
domain: {name: taxi, num_passengers: 2, layout: eight, max_steps: 1000}
abstraction: {name: dfoci, spec: taxi}
agent: {alpha: 0.1, gamma: 0.99, terminal_reward: 10.0}
epsilon: {schedule: linear, start: 0.75, end: 0.01, episodes: 2000}
training: {total_steps: 20000, eval_every: 5000, eval_episodes: 10, eval_epsilon: 0.01}
logging: {transitions: true}
seeds: [0]
"""


def golden_run(tmp_path: Path, config: str = CONFIG) -> tuple[str, str]:
    """Run the reference config; return (metrics.csv text, digest of the transition rows)."""
    cfg_path = tmp_path / "golden.yaml"
    cfg_path.write_text(config)
    out = tmp_path / "out"
    code = run_script.main(["--config", str(cfg_path), "--out", str(out)])
    if code != 0:
        raise RuntimeError(f"golden run failed with exit code {code}")
    run_dir = next((out / "golden").glob("*/seed_0"))
    digest = hashlib.sha256()
    for record in read_transitions(run_dir / "transitions.parquet"):
        row = record.to_row(record.run_id, record.seed)
        digest.update(json.dumps(row, sort_keys=True).encode())
    return (run_dir / "metrics.csv").read_text(), digest.hexdigest()


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        metrics, digest_hex = golden_run(Path(tmp))
    DATA.mkdir(exist_ok=True)
    METRICS.write_text(metrics)
    DIGEST.write_text(digest_hex + "\n")
