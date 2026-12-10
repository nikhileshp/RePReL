"""Job list for the replay-control baselines at N = 10K, 25K, 50K (Part 2 of the fullstate_n study).

For every setting (Taxi 2p, Taxi 3p, Office, Box World), N and seed 3000..3009, the
segments are those of the matching Ours run (LLM start 1d, full_state on, same N, same seed):
one segment per round with the round's own recorded steps, then the final training's steps;
the total is their sum. Abstractions: D-FOCI (Box World: the corrected spec, agent-at read as
at(agent,L)) and full state (``none``). Box World's corrected D-FOCI also at N = 100K (Ours'
stored Table 2 run).

Writes one line of ``scripts/dynabs_replay_control.py`` arguments per job to
``results/dynabs/replay_control_n/jobs.txt``.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_replay_control_n_jobs.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dynabs_fullstate_n import file_name, folder

OUT = Path("results/dynabs/replay_control_n")
SETTINGS = ("taxi_p2", "taxi_p3", "office", "boxworld")
SEEDS = range(3000, 3010)
SPEC_BOXWORLD = "reprel/dfoci/boxworld_table1_agentpos.yaml"


def lengths_of(record: dict[str, Any]) -> list[int]:
    """Steps of every round, then of the final training, as Ours recorded them."""
    final = record.get("final_training_domain_schedule") or record["final_training"]
    return [r["steps"] for r in record["rounds"]] + [final["steps"]]


def main() -> int:
    lines = []
    for setting in SETTINGS:
        for n in (10_000, 25_000, 50_000, 100_000):
            only_box = ("dfoci",) if setting == "boxworld" else ()
            kinds = ("dfoci", "none") if n < 100_000 else only_box
            for name in kinds:
                for seed in SEEDS:
                    src = folder("on", n, setting, "1d") / "runs" / file_name(setting, "1d", seed)
                    if not src.exists():
                        src = folder("on", n, setting, "1d") / file_name(setting, "1d", seed)
                    lengths = lengths_of(json.loads(src.read_text()))
                    fixed = name == "dfoci" and setting == "boxworld"
                    spec = f" --spec {SPEC_BOXWORLD}" if fixed else ""
                    lines.append(f"--setting {setting} --abstraction {name} --seed {seed} "
                                 f"--steps {sum(lengths)} --lengths {','.join(map(str, lengths))}"
                                 f"{spec} --out {OUT}/steps_{n}")  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "jobs.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} jobs -> {OUT / 'jobs.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
