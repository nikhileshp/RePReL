"""Plot few-shot curves (success vs environment steps) from the fewshot result files.

    python -m reprel.rddl.taxi_fewshot_plot --out /path/fewshot_curves.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path("results/taxi/runs/few_shot")
SOURCES = ["fewshot", "fewshot_d2l", "fewshot_d2l_k5", "fewshot_grl"]
# method key -> (label, colour, show scratch curve)
STYLE = {
    "haiku": ("Ours", "#1f6fb2", True),
    "dfoci": ("D-FOCI", "#d1495b", True),
    "d2l": ("D2L k=9", "#edae49", True),
    "d2l_k5": ("D2L k=5", "#8d6a9f", True),
    "grl": ("GRL", "#00798c", True),
    "refined": ("Refined DBN", "#66a182", False),
    "none": ("No abstraction", "#888888", False),
}
MAPS = {"four_new_2p": "new 4×4 walls", "five_2p": "5×5", "six_open_2p": "6×6 open",
        "six_walls_2p": "6×6 walls"}
OPS = {"pickup": "pickup(P)", "drop": "drop(P)"}


def load() -> tuple[list, dict, dict]:
    res, seeds, ck = {}, {}, None
    for s in SOURCES:
        f = ROOT / s / "results.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        ck = ck or d["checkpoints"]
        for m, v in d["results"].items():
            res[m] = v
            seeds[m] = d["seeds"]
    return ck, res, seeds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/taxi/runs/few_shot/fewshot_curves.png")
    a = ap.parse_args()
    ck, res, seeds = load()
    x = np.array(ck)  # linear axis: equal distance = equal number of steps
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharey=True)
    handles = {}
    for i, op in enumerate(OPS):
        for j, mp in enumerate(MAPS):
            ax = axes[i, j]
            for m, (lab, col, scratch) in STYLE.items():
                if m not in res or op not in res[m] or mp not in res[m][op]:
                    continue
                for mode, ls in (("warm", "-"), ("cold", "--")):
                    if mode == "cold" and not scratch:
                        continue
                    c = np.array(res[m][op][mp][mode]["curves"])
                    mu, sd = c.mean(0), c.std(0)
                    name = lab if not scratch else f"{lab} ({'transfer' if mode == 'warm' else 'scratch'})"
                    if seeds.get(m, 5) != 5:
                        name += f" [{seeds[m]} seeds]"
                    h, = ax.plot(x, mu, ls, color=col, marker=".", lw=2)
                    ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.12)
                    handles[name] = h
            ax.set_title(f"{OPS[op]}: {MAPS[mp]}")
            ax.set_xticks(np.arange(0, ck[-1] + 1, 1000))
            ax.tick_params(axis="x", labelsize=8)
            ax.set_ylim(0, 1.03)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("success")
            if i == 1:
                ax.set_xlabel("environment steps on the test map")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=6, frameon=False)
    fig.suptitle("Taxi: trained on four 4×4 maps, few-shot tabular Q-learning on held-out maps "
                 "(5 seeds, mean ± std; 0 steps = zero-shot)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(a.out, dpi=110)
    print(a.out)


if __name__ == "__main__":
    main()
