"""Table, rank correlations and scatter plots of every proposer candidate's strict zero-shot
success, shared by Taxi and Box World.

A row: op, round, index, abstract_states, abstract_actions, unsafe, mean_dev, selected (the
paper's pick), train_success, and per test set success / coverage. Policy rule everywhere: the
abstract action with the highest mean training Q* among those that exist in the current state;
a random move of its group at every visit (zeroshot_ties, 5 seeds); a pair never seen in training
is skipped; an unseen abstract state fails. unsafe = abstract states where no abstract action of
the candidate is optimal in every training member; unsafe_dir = the same test with the ground
moves (directions) instead, which does not depend on how the candidate labels its actions.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
PREDICTORS = ("abstract_states", "unsafe", "unsafe_dir", "unsafe_share", "mean_dev", "train_success", "coverage")


def _ranks(v: list[float]) -> np.ndarray:
    a = np.asarray(v, float)
    return np.array([(a < x).sum() + ((a == x).sum() - 1) / 2 for x in a])


def unsafe_moves(x: dict, optimal: dict) -> int:
    """x: state -> abstract state; optimal: state -> its optimal ground moves (directions)."""
    common: dict = {}
    for s, v in x.items():
        common[v] = common[v] & optimal[s] if v in common else set(optimal[s])
    return sum(not c for c in common.values())


def spearman(a: list[float], b: list[float]) -> float | None:
    x, y = _ranks(a), _ranks(b)
    return None if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])


def mean_success(r: dict) -> float:
    return float(np.mean([v["success"] for v in r["sets"].values()]))


def rules(rows: list[dict]) -> dict:
    rows = [r for r in rows if not r.get("excluded")]
    """The candidate each selection rule picks. Only the last one looks at the test maps."""
    safe = [r for r in rows if r["unsafe"] == 0]
    out = {"selected (Ours)": next(r for r in rows if r["selected"])}
    safe_dir = [r for r in rows if r["unsafe_dir"] == 0]
    if safe_dir:
        out["no unsafe state by direction, fewest states"] = min(
            safe_dir, key=lambda r: r["abstract_states"])
    if safe:
        out["no unsafe state, fewest states"] = min(safe, key=lambda r: r["abstract_states"])
    out["highest training success, fewest states"] = min(
        rows, key=lambda r: (-round(r["train_success"], 6), r["abstract_states"]))
    out["training success >= 0.95, fewest states"] = min(
        (r for r in rows if r["train_success"] >= 0.95), key=lambda r: r["abstract_states"],
        default=None)
    out["best on the test maps (oracle)"] = max(rows, key=mean_success)
    return {k: r for k, r in out.items() if r}


def report(rows: list[dict], out: Path, title: str) -> None:
    ops = list(dict.fromkeys(r["op"] for r in rows))
    sets = list(rows[0]["sets"])
    lines = [f"# {title}", "", *__doc__.strip().split("\n\n")[1].split("\n"), ""]
    stats: dict = {}
    for op in ops:
        everyone = [r for r in rows if r["op"] == op]
        rs = [r for r in everyone if not r.get("excluded")]
        stats[op] = {"candidates": len(rs), "spearman_with_mean_success": {}, "rules": {}}
        ys = [mean_success(r) for r in rs]
        for p in PREDICTORS:
            xs = [r["unsafe"] / r["abstract_states"] if p == "unsafe_share" else
                  float(np.mean([v["coverage"] for v in r["sets"].values()])) if p == "coverage"
                  else r[p] for r in rs]
            stats[op]["spearman_with_mean_success"][p] = spearman(xs, ys)
        lines += [f"## {op} ({len(rs)} candidates"
                  + (f"; {len(everyone) - len(rs)} more excluded, their features solve the problem"
                     if len(everyone) > len(rs) else "") + ")", "", "Spearman correlation with the mean "
                  "success over the test sets: " + "; ".join(
                      f"{k} {v:+.2f}" for k, v in stats[op]["spearman_with_mean_success"].items()
                      if v is not None), "",
                  "| rule | candidate | states | unsafe (by direction) | train success | "
                  + " | ".join(sets) + " |", "|---" * (5 + len(sets)) + "|"]
        for k, r in rules(rs).items():
            stats[op]["rules"][k] = f"r{r['round']}c{r['index']}"
            lines.append(f"| {k} | r{r['round']}c{r['index']} | {r['abstract_states']} | "
                         f"{r['unsafe']} ({r['unsafe_dir']}) | {r['train_success']:.3f} | " + " | ".join(
                             f"{v['success']:.3f}" for v in r["sets"].values()) + " |")
        lines += ["", "| candidate | states | actions | unsafe (by direction) | mean Q* dev | train success | "
                  + " | ".join(f"{s} success (coverage)" for s in sets) + " |",
                  "|---" * (6 + len(sets)) + "|"]
        for r in sorted(everyone, key=lambda r: r["abstract_states"]):
            lines.append(f"| r{r['round']}c{r['index']}{' **Ours**' if r['selected'] else ' (excluded)' if r.get('excluded') else ''} | "
                         f"{r['abstract_states']} | {r['abstract_actions']} | {r['unsafe']} ({r['unsafe_dir']}) | "
                         f"{r['mean_dev']:.3f} | {r['train_success']:.3f} | " + " | ".join(
                             f"{v['success']:.3f} ({v['coverage']:.2f})" for v in r["sets"].values())
                         + " |")
        lines.append("")
    (out / "candidates_zeroshot.json").write_text(json.dumps({"rows": rows, "stats": stats}, indent=1))
    (out / "candidates_zeroshot.md").write_text("\n".join(lines) + "\n")

    for name, label, get in (
            ("size", "abstract states (training, log scale)", lambda r: r["abstract_states"]),
            ("unsafe", "unsafe abstract states (training, by direction)", lambda r: r["unsafe_dir"])):
        fig, axes = plt.subplots(len(ops), len(sets), figsize=(4.4 * len(sets), 3.7 * len(ops)),
                                 sharey=True, squeeze=False)
        for i, op in enumerate(ops):
            for j, s in enumerate(sets):
                ax = axes[i][j]
                rs = [r for r in rows if r["op"] == op]
                for safe, face, lab in ((True, COLORS[0], "no unsafe state (by direction)"),
                                        (False, "none", "some unsafe states")):
                    pts = [r for r in rs if (r["unsafe_dir"] == 0) == safe and not r.get("excluded")]
                    ax.scatter([get(r) for r in pts], [r["sets"][s]["success"] for r in pts],
                               s=34, facecolors=face, edgecolors=COLORS[0], label=lab)
                out_ = [r for r in rs if r.get("excluded")]
                if out_:
                    ax.scatter([get(r) for r in out_], [r["sets"][s]["success"] for r in out_], s=26,
                               marker="x", color="#8a8983", lw=1, label="excluded (solves the problem)")
                o = next(r for r in rs if r["selected"])
                ax.scatter([get(o)], [o["sets"][s]["success"]], s=170, marker="*", color=COLORS[1],
                           zorder=3, label="Ours (selected)")
                if name == "size":
                    ax.set_xscale("log")
                    ax.set_xticks([v for v in (10, 20, 50, 100, 200, 500, 1000)
                                   if min(map(get, rs)) * 0.7 <= v <= max(map(get, rs)) * 1.3])
                    ax.xaxis.set_major_formatter("{x:.0f}")
                    ax.xaxis.set_minor_formatter("")
                ax.set_ylim(-0.03, 1.04)
                ax.grid(alpha=.25)
                ax.set_title(f"{op}: {s}", fontsize=10)
                ax.set_xlabel(label, fontsize=9)
                if j == 0:
                    ax.set_ylabel("success")
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9, frameon=False)
        fig.suptitle(f"{title}\nrandom among tied moves, mean of 5 seeds; one point per candidate",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fig.savefig(out / f"candidates_{name}_vs_success.png", dpi=150)
        plt.close(fig)
