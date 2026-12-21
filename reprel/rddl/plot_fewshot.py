import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = sys.argv[1]
COLORS = {"Haiku": "#2a78d6", "D-FOCI": "#eb6834", "PDDL init DBN + refinement": "#1baf7a",
          "No abstraction": "#8a8983", "PDDL init DBN no refinement": "#eda100"}
def color(name):
    if "pruned" in name: return "#e87ba4"
    for k, c in COLORS.items():
        if name.startswith(k): return c
    return "#444"
def label(name):
    if "pruned" in name: return "Haiku selected − straight_clear (ablation)"
    return name.split(" (r")[0]
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
titles = {"walls_new_2p": "new 4x4 walls", "five_2p": "5x5"}
for r, op in enumerate(("pickup", "drop")):
    d = json.load(open(f"{root}/fewshot_{op}.json")); x = [c if c else 0.5 for c in d["checkpoints"]]
    for c, (s, runs) in enumerate(d["runs"].items()):
        ax = axes[r][c]
        for name, res in runs.items():
            col = color(name)
            ax.plot(x, res["transfer"]["mean"], color=col, lw=2, marker="o", ms=4, label=label(name) + " — transfer")
            if res["scratch"]["mean"] != res["transfer"]["mean"]:
                ax.plot(x, res["scratch"]["mean"], color=col, lw=1.5, ls="--", label=label(name) + " — scratch")
        ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels(["0\n(zero-shot)"] + [str(v) for v in d["checkpoints"][1:]])
        ax.set_ylim(0, 1.02); ax.grid(alpha=.25); ax.set_title(f"{op}(P) — {titles.get(s, s)}")
        ax.set_xlabel("Q-learning episodes on the test map"); 
        if c == 0: ax.set_ylabel("optimal-action share (test states)")
h, l = axes[1][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.suptitle("Zero-shot (episode 0) and few-shot transfer: solid = start from training values, dashed = from scratch (3 seeds)", fontsize=10)
fig.tight_layout(rect=(0, 0.1, 1, 0.96)); fig.savefig(f"{root}/fewshot_curves.png", dpi=150)
print("ok")
