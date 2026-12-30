"""results/studies/grl_authors/runs -> RESULT.md (means over seeds, [lowest, highest])."""

import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent


def cell(x: list[float]) -> str:
    return f"{mean(x):.2f} [{min(x):.2f}, {max(x):.2f}]"


def table(version: str) -> list[str]:
    runs: dict = {}
    for f in sorted((HERE / "runs" / version).glob("*_s?_goal.json")):
        r = json.loads(f.read_text())
        runs.setdefault((r["domain"], r["mode"]), []).append(r)
    out = [f"## {version}", "", "| domain | learner | seeds | training steps (thousands) | "
           "training maps, last part | training maps, network alone | test set | "
           "zero-shot | after 50,000 steps |", "|" + "---|" * 9]
    for (d, m), rs in runs.items():
        steps = [sum(x["steps"] for x in r["training"]) / 1000 for r in rs]
        head = (f"| {d} | {m} | {len(rs)} | {mean(steps):.0f} | "
                f"{cell([r['training'][-1]['greedy']['done'] for r in rs])} | "
                f"{cell([r['network_on_training']['done'] for r in rs])} |")
        for t in rs[0]["zero"]:
            out.append(f"{head} {t} | {cell([r['zero'][t]['done'] for r in rs])} | "
                       f"{cell([r['few'][t][-1] for r in rs])} |")
            head = "| | | | | | |"
    return [*out, ""]


text = ["# GRL with the authors' code: success on the whole task", "",
        "Setup \"goal\" (README). Mean over seeds [lowest seed, highest seed]. Made by "
        "table.py.", ""]
for v in sys.argv[1:] or ["through"]:
    text += table(v)
(HERE / "RESULT.md").write_text("\n".join(text))
