"""Zero-shot / few-shot curves: success vs environment steps on the test maps.

Reads results/taxi/runs/few_shot/fewshot_steps/fewshot_<op>.json (tabular rows), results/taxi/runs/few_shot/grl/
grl_<op>_s<seed>.json (GRL) and, when present, results/taxi/abstractions/d2l_k{9,5}/<op>/
fewshot_steps.json (D2L tables). Solid = transfer (start from training), dashed = scratch.
With --nobfs the GRL, D2L k=9 / k=5 and D2L Max-SAT rows come from the *_nobfs result dirs
(BFS-through-the-map Dist features removed, Nick Dec 21); a row whose _nobfs results are
missing is left out.

    uv run python -m reprel.rddl.plot_fewshot --out results/taxi/runs/few_shot/fewshot_steps/success_curves.png
    uv run python -m reprel.rddl.plot_fewshot --nobfs   # -> success_curves_nobfs.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .taxi_exact import OUT  # noqa: E402

COLORS = {"Ours": "#2a78d6", "D-FOCI": "#eb6834", "PDDL init DBN + refinement": "#1baf7a",
          "PDDL init DBN, no refinement": "#eda100", "No abstraction": "#8a8983",
          "GRL": "#7b3fbf", "D2L k=9": "#a0522d", "D2L k=5": "#c9a227",
          "D2L Max-SAT": "#000000",
          "Ours − straight_clear": "#e87ba4"}
TITLES = {"walls_new_2p": "new 4x4 walls", "five_2p": "5x5"}


def label(name: str) -> str:
    if name.startswith("Haiku drop pruned"):
        return "Ours − straight_clear (ablation)"
    if name.startswith("Haiku"):
        return "Ours"
    if name == "PDDL init DBN no refinement":
        return "PDDL init DBN, no refinement"
    return name


def series(op: str, sfx: str = "") -> tuple[list[int], dict]:
    """{set: {label: {mode: success curve}}} from every source present; ``sfx`` ("_nobfs")
    selects the result dirs of the GRL / D2L rows."""
    d = json.loads((OUT / "runs/few_shot/fewshot_steps" / f"fewshot_{op}.json").read_text())
    x = d["checkpoints"]
    out: dict = {}
    for s, runs in d["runs"].items():
        for name, res in runs.items():
            out.setdefault(s, {})[label(name)] = {m: res[m]["success_mean"] for m in res}
    grl = [json.loads(f.read_text()) for f in sorted((OUT / f"runs/few_shot/grl{sfx}").glob(f"grl_{op}_s*.json"))]
    for s in out:
        runs = [g["runs"][s] for g in grl if s in g.get("runs", {})]
        if runs and all(len(r.get(m, {}).get("success", [])) == len(x)
                        for r in runs for m in ("transfer", "scratch")):
            out[s][f"GRL ({len(runs)} seeds)"] = {
                m: np.mean([r[m]["success"] for r in runs], axis=0).tolist()
                for m in ("transfer", "scratch")}
    for k in (9, 5):
        f = OUT / f"abstractions/d2l_k{k}{sfx}" / op / "fewshot_steps.json"
        if not f.exists():
            continue
        dd = json.loads(f.read_text())
        if dd.get("checkpoints") != x:
            continue
        for s, runs in dd["runs"].items():
            for name, res in runs.items():
                if "success_mean" not in res.get("transfer", {}):
                    continue
                if k == 5 and "greedy" in name:  # empty subset (0 features): one abstract state
                    continue
                tag = f"D2L k={k} ({'greedy subset' if 'greedy' in name else 'all features'})"
                out.setdefault(s, {})[tag] = {m: res[m]["success_mean"] for m in res}
    f = OUT / f"abstractions/d2l_maxsat{sfx}" / op / "fewshot_steps.json"
    if f.exists():
        dd = json.loads(f.read_text())
        if dd.get("checkpoints") == x:
            for s, runs in dd["runs"].items():
                for name, res in runs.items():
                    if "phi=num" in name:  # feature values (the qualitative one is in the JSON)
                        out.setdefault(s, {})["D2L Max-SAT (Dist + empty, ψ = feature changes)"] = {
                            m: res[m]["success_mean"] for m in res}
    return x, out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None,
                    help="default results/taxi/runs/few_shot/fewshot_steps/success_curves(_nobfs).png")
    ap.add_argument("--nobfs", action="store_true",
                    help="GRL and D2L rows from the *_nobfs dirs (BFS features removed)")
    ap.add_argument("--xmax", type=int, default=None, help="crop the (linear) x-axis")
    a = ap.parse_args(argv)
    sfx = "_nobfs" if a.nobfs else ""
    a.out = a.out or str(OUT / "runs/few_shot/fewshot_steps" / f"success_curves{sfx}.png")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharey=True)
    for r, op in enumerate(("pickup", "drop")):
        x, data = series(op, sfx)
        xmax = a.xmax or x[-1]
        keep = [k for k, v in enumerate(x) if v <= xmax]
        xs = [x[k] for k in keep]  # linear: equal distance = equal number of steps
        for c, s in enumerate(("walls_new_2p", "five_2p")):
            ax = axes[r][c]
            for name, modes in data.get(s, {}).items():
                col = next((COLORS[k] for k in sorted(COLORS, key=len, reverse=True)
                            if name.startswith(k)), "#444")
                if "greedy subset" in name:
                    col = "#d2691e" if "k=9" in name else "#e0b84a"
                ax.plot(xs, [modes["transfer"][k] for k in keep], color=col, lw=2, marker="o", ms=3.5,
                        label=f"{name} — transfer")
                if modes.get("scratch") != modes["transfer"]:
                    ax.plot(xs, [modes["scratch"][k] for k in keep], color=col, lw=1.3, ls="--",
                            label=f"{name} — scratch")
            step = 10_000 if xmax > 20_000 else 1_000
            ticks = list(range(0, xmax + 1, step))
            ax.set_xticks(ticks)
            ax.set_xticklabels(["0\n(zero-shot)"] + [f"{v // 1000}k" for v in ticks[1:]], fontsize=8)
            ax.set_xlim(-xmax * 0.02, xmax * 1.02)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=.25)
            ax.set_title(f"{op}(P) — {TITLES[s]}")
            ax.set_xlabel("environment steps on the test map")
            if c == 0:
                ax.set_ylabel("success")
    handles: dict = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=8,
               frameon=False)
    fig.suptitle("Zero-shot (0 steps) and few-shot: solid = start from training, dashed = from "
                 "scratch; mean of 3 seeds"
                 + ("\nGRL and D2L rows: BFS features removed (Dist over adj)" if a.nobfs else ""),
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.15, 1, 0.96))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
