"""Where results are kept: one folder per domain, results/<domain>/<kind> (results/README.md)."""

from pathlib import Path

RESULTS = Path("results")
ABSTRACTIONS = "abstractions"  # features selected by D2L
PROPOSALS = "proposals"  # Haiku's rounds: prompts, answers, scores
LEARNED_Q = "learned_q"  # training data and Q-values learned from sampled transitions
ZERO_SHOT, FEW_SHOT, WHOLE_TASK = "runs/zero_shot", "runs/few_shot", "runs/whole_task"


def place(domain: str, kind: str, name: str) -> Path:
    """The file results/<domain>/<kind>/<name>; makes its folder."""
    path = RESULTS / domain / kind / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
