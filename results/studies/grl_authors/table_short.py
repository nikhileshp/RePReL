"""runs/through/*_goal_short*.json -> SHORT.md: success by the number of steps to the end, mean over
seeds [lowest, highest]; the network alone, zero-shot and few-shot, beside random actions."""

import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent


def cell(x: list[float]) -> str:
    return f"{mean(x):.2f} [{min(x):.2f}, {max(x):.2f}]"


runs: dict = {}
for f in (HERE / "runs/through").glob("*_goal_short*.json"):
    r = json.loads(f.read_text())
    runs.setdefault((r["domain"], r["mode"], int(f.stem.split("_short")[1])), []).append(r)
out = ["# Success with short tasks", "", "Tasks start this many steps from "
       "their end, on the same maps. "
       "GRL trains on 50,000 steps per part. Made by table_short.py.", "",
       "| domain | learner | steps to the end | seeds | maps | random actions | GRL, no "
       "training on these maps | GRL after 50,000 steps on them |", "|" + "---|" * 8]
for (d, m, n), rs in sorted(runs.items()):
    out.append(f"| {d} | {m} | {n} | {len(rs)} | training, network alone | "
               f"{mean(r['random']['training']['done'] for r in rs):.2f} | "
               f"{cell([r['network_on_training']['done'] for r in rs])} | |")
    out += [f"| | | | | {t} | {mean(r['random'][t]['done'] for r in rs):.2f} | "
            f"{cell([r['zero'][t]['done'] for r in rs])} | {cell([r['few'][t][-1] for r in rs])} |"
            for t in rs[0]["zero"]]
(HERE / "SHORT.md").write_text("\n".join([*out, ""]))
