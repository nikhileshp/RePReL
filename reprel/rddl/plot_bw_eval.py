"""Box World zero-shot / few-shot success curves: Ours (eval_ours_rule), the bw_eval baselines and GRL
(bw_grl, no BFS features: 3 seeds, success over all start states, 50-step rollouts).

    uv run python -m reprel.rddl.plot_bw_eval
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .bw_exact import OUT  # noqa: E402

LABEL = {"ours": "Ours", "dfoci": "D-FOCI", "refined": "PDDL init DBN + refinement",
         "pddl": "PDDL init DBN, no refinement", "none": "No abstraction"}
COLOR = {"ours": "#2a78d6", "dfoci": "#eb6834", "refined": "#1baf7a", "pddl": "#eda100",
         "none": "#8a8983"}
TITLE = {"new6": "new 6x6 layouts", "eight": "8x8", "three": "7x7, 3 boxes"}


def main() -> int:
    base = json.loads((OUT / "runs/few_shot/eval" / "results.json").read_text())
    ours = json.loads((OUT / "runs/few_shot/eval_ours_rule" / "results.json").read_text())
    old = json.loads((OUT / "runs/few_shot/eval_ours" / "results.json").read_text())["methods"]["ours"]
    assert base["checkpoints"] == ours["checkpoints"] and base["seeds"] == ours["seeds"]
    x = base["checkpoints"]
    methods = {**{"ours": ours["methods"]["ours"]}, **base["methods"]}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for r, op in enumerate(("pick_key", "unlock")):
        for c, t in enumerate(("new6", "eight", "three")):
            ax = axes[r][c]
            for m in ("ours", "dfoci", "refined", "pddl", "none"):
                fs = methods[m][op]["fewshot"][t]
                ax.plot(x, np.mean(fs["warm"], 0), color=COLOR[m], lw=2, marker="o", ms=3,
                        label=f"{LABEL[m]} — transfer")
                ax.plot(x, np.mean(fs["cold"], 0), color=COLOR[m], lw=1.2, ls="--",
                        label=f"{LABEL[m]} — scratch")
            if op == "pick_key":
                ax.plot(x, np.mean(old[op]["fewshot"][t]["warm"], 0), color="#9db9de", lw=1.2, ls=":",
                        label="Ours until Dec 22 (449 states), excluded — transfer")
            grl = [json.loads(f.read_text()) for f in sorted((OUT / "runs/few_shot/grl").glob(f"grl_{op}_s*.json"))]
            keep = [grl[0]["checkpoints"].index(v) for v in x]
            for mode, tag, style in (("transfer", "transfer", {"lw": 2, "marker": "o", "ms": 3}),
                                     ("scratch", "scratch", {"lw": 1.2, "ls": "--"})):
                y = np.mean([g["runs"][t][mode]["success"] for g in grl], 0)[keep]
                ax.plot(x, y, color="#7b3fbf", label=f"GRL ({len(grl)} seeds) — {tag}", **style)
            ax.set_title(f"{op} — {TITLE[t]}")
            ax.set_ylim(0, 1.02)
            ax.set_xticks(x)
            ax.set_xticklabels(["0\n(zero-shot)"] + [f"{v // 1000}k" for v in x[1:]], fontsize=8)
            ax.grid(alpha=.25)
            ax.set_xlabel("environment steps on the test layout")
            if c == 0:
                ax.set_ylabel("success")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.suptitle(f"Box World: zero-shot (0 steps) and few-shot success; solid = start from "
                 f"training (warm), dashed = scratch; mean of {base['seeds']} seeds (GRL: 3)", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    out = OUT / "runs/few_shot/eval_ours_rule" / "success_curves.png"
    fig.savefig(out, dpi=150)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
