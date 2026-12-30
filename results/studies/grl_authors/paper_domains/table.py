"""OUT (see run.sh) -> RESULT.md: mean zero-shot reward per episode, over runs [lowest, highest].
python table.py OUT"""

import re
import sys
from pathlib import Path
from statistics import mean

HERE, OUT = Path(__file__).parent, Path(sys.argv[1])


def reward(folder: Path) -> tuple[float, int] | None:
    f = folder / "l3_td_dl_full_episode_cost.csv"
    if not f.exists():
        return None
    r = [float(x) for x in re.findall(r'"\(\d+, (-?[\d.]+(?:e[-+]?\d+)?)\)"', f.read_text())]
    return (mean(r), len(r)) if r else None


out = ["# GRL on the domains of its paper, zero-shot", "", "Mean reward per episode of 40 steps. "
       "Made by table.py.", "", "| domain | instance | runs | episodes per run | GRL, mean "
       "[lowest run, highest run] | random actions |", "|---|---|---|---|---|---|"]
for d in ("sysadmin", "academic_advising", "game_of_life_2", "wildfire_2"):
    for t in range(5, 11):
        got = [x for r in range(10) if (x := reward(OUT / "data" / d / f"l{r}" / f"t{t}"))]
        rnd = reward(OUT / "random" / d / "l0" / f"t{t}")
        if got:
            v, n = zip(*got, strict=True)
            out.append(f"| {d} | {t} | {len(v)} | {min(n)} to {max(n)} | {mean(v):.1f} "
                       f"[{min(v):.1f}, {max(v):.1f}] | {f'{rnd[0]:.1f}' if rnd else ''} |")
(HERE / "RESULT.md").write_text("\n".join([*out, ""]))
print("\n".join(out))
