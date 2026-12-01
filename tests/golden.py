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

# Folder of the committed reference files.
DATA = Path(__file__).parent / "data"
# The reference ``metrics.csv`` (evaluation results at each evaluation point), kept in full.
METRICS = DATA / "golden_p2_seed0_metrics.csv"
# The reference digest of the transition log: one line of hexadecimal text.
DIGEST = DATA / "golden_p2_seed0_transitions.sha256"

# The reference experiment: the method under study (``reprel_dfoci``) on Taxi with two
# passengers, one seed, and only 20,000 steps so that the test stays short. Every transition
# is logged, so that a change in behaviour shows up even when the evaluation metrics happen
# to stay the same. The text must not be edited: the reference files were produced from it.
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
    # Write the config to a file, because the run script takes a path.
    cfg_path = tmp_path / "golden.yaml"
    cfg_path.write_text(config)
    # Run the real ``run`` script exactly as the command line would, into a scratch folder.
    out = tmp_path / "out"
    code = run_script.main(["--config", str(cfg_path), "--out", str(out)])
    # A failed run has no outputs worth comparing.
    if code != 0:
        raise RuntimeError(f"golden run failed with exit code {code}")
    # Outputs are in ``<out>/golden/<condition>/seed_0``. The condition folder is matched
    # with ``*`` so that a caller's ``config`` may name another condition.
    run_dir = next((out / "golden").glob("*/seed_0"))
    # Hash the transition log row by row, in order. Each row is written as JSON with sorted
    # keys, so the digest depends on the values and not on column order or on how the
    # Parquet file happens to be encoded.
    digest = hashlib.sha256()
    for record in read_transitions(run_dir / "transitions.parquet"):
        row = record.to_row(record.run_id, record.seed)
        digest.update(json.dumps(row, sort_keys=True).encode())
    # The metrics as text and the digest as hexadecimal, the forms the reference files hold.
    return (run_dir / "metrics.csv").read_text(), digest.hexdigest()


# ``python -m tests.golden`` regenerates the reference files. Doing so redefines what
# "unchanged behaviour" means, so it is only right when a change of behaviour is intended.
if __name__ == "__main__":
    # Imported here because only this entry point needs it.
    import tempfile

    # Run in a temporary folder that is deleted afterwards; only the two results are kept.
    with tempfile.TemporaryDirectory() as tmp:
        metrics, digest_hex = golden_run(Path(tmp))
    # Overwrite the reference files with the new results.
    DATA.mkdir(exist_ok=True)
    METRICS.write_text(metrics)
    DIGEST.write_text(digest_hex + "\n")
