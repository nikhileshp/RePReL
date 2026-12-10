# ruff: noqa: E501
"""Report of the replay-control baselines at N = 10K, 25K, 50K (and Box World corrected D-FOCI at 100K).

Steps and Q-updates (online plus replay) to the first evaluation with success >= 0.9, per
setting, method and N, median [min–max] over the runs that reached it, and how many runs reached
it; Ours' three starts (full_state on) at the same N from
``results/dynabs/fullstate_n/analysis/updates.csv``; the stored 100K replay-control baselines
(``results/dynabs/exp1/replay_control``, segments of 100K) at N = 100K. Counting as
``scripts/dynabs_fullstate_n_updates.py``.

Writes ``results/dynabs/replay_control_n/analysis/{runs.csv,report.md,steps_to_09.png,.pdf}``.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_replay_control_n_report.py
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dynabs_fullstate_n_updates import counts, learners_of_segments, med

ROOT = Path("results/dynabs/replay_control_n")
OUT = ROOT / "analysis"
UPDATES = Path("results/dynabs/fullstate_n/analysis/updates.csv")
SETTINGS = ("taxi_p2", "taxi_p3", "office", "boxworld")
LABEL = {"taxi_p2": "Taxi, 2 passengers", "taxi_p3": "Taxi, 3 passengers", "office": "Office World",
         "boxworld": "Box World"}
NS = (10_000, 25_000, 50_000, 100_000)
# (method key, label, colour, line style)
METHODS = (("1g+action", "Ours, Empty + action start", "#257de0", "-"),
           ("1d", "Ours, LLM start", "#f47230", "-"),
           ("1p", "Ours, PDDL start", "#00b894", "-"),
           ("dfoci", "D-FOCI, replay control", "#444444", "--"),
           ("none", "Full state, replay control", "#9a6fb0", ":"))
NAME = {k: lab for k, lab, _, _ in METHODS}


def rows() -> list[dict[str, Any]]:
    out = []
    for n in NS:
        for f in sorted((ROOT / f"steps_{n}").glob("*.json")):
            r = json.loads(f.read_text())
            c = counts(learners_of_segments(r))
            out.append({"source": "new", "N": n, "setting": r["setting"], "method": r["abstraction"],
                        "spec": r.get("spec", ""), "seed": r["seed"], **c})
    for r in csv.DictReader(UPDATES.open()):
        num = lambda k, r=r: int(r[k]) if r[k] else None  # noqa: E731
        base = {"steps_09": num("steps_09"), "updates_09": num("updates_09"), "steps_end": num("steps_end"),
                "updates_end": num("updates_end"), "replay_end": num("replay_end"), "seed": int(r["seed"])}
        if r["kind"] == "loop" and r["mode"] == "on" and r["setting"] in SETTINGS:
            out.append({"source": "fullstate_n", "N": int(r["N"]), "setting": r["setting"], "method": r["start"],
                        "spec": "", **base})
        elif r["kind"] == "replay control" and r["start"] in ("dfoci", "none") and r["setting"] in SETTINGS:
            out.append({"source": "exp1/replay_control", "N": 100_000, "setting": r["setting"],
                        "method": r["start"] + ("_uncorrected" if r["setting"] == "boxworld" and r["start"] == "dfoci" else ""),
                        "spec": "", **base})
    return out


def cell(data: list[dict], setting: str, method: str, n: int) -> list[dict]:
    return [d for d in data if (d["setting"], d["method"], d["N"]) == (setting, method, n)]


def report(data: list[dict]) -> str:
    lines = ["# Replay-control baselines at N = 10K, 25K, 50K against Ours", "",
             "Steps and Q-updates (online plus replay) to the first evaluation with success ≥ 0.9, in thousands, "
             "median [min–max] over the runs that reached it; `k/10` = runs that reached it. "
             "D-FOCI and full state are trained with the segments of the matching Ours run "
             "(LLM start, full_state on, same N and seed); at N = 100K the D-FOCI and full-state rows are "
             "the stored `exp1/replay_control` runs (segments of 100K over the setting's budget), except "
             "Box World D-FOCI, which is the corrected spec (`agent-at(X)` read as `at(agent,X)`) with Ours' "
             "100K split; the stored uncorrected one is listed as `D-FOCI (uncorrected)`. "
             "Predictions: `plan/2026-12-10-replay-control-n.md`.", ""]
    for s in SETTINGS:
        lines += [f"## {LABEL[s]}", "", "| method | N | reached | steps to 0.9 (K) | Q-updates to 0.9 (K) | total steps (K) |",
                  "|---|---|---|---|---|---|"]
        methods = [k for k, *_ in METHODS] + (["dfoci_uncorrected"] if s == "boxworld" else [])
        for n in NS:
            for m in methods:
                c = cell(data, s, m, n)
                if not c:
                    continue
                hit = [d for d in c if d["steps_09"] is not None]
                lab = NAME.get(m, "D-FOCI (uncorrected), replay control")
                lines.append(f"| {lab} | {n // 1000}K | {len(hit)}/{len(c)} | {med([d['steps_09'] for d in hit], 1e-3)} | "
                             f"{med([d['updates_09'] for d in hit], 1e-3)} | {med([d['steps_end'] for d in c], 1e-3)} |")
        lines.append("")
    return "\n".join(lines)


def figure(data: list[dict]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=False)
    for ax, s in zip(axes, SETTINGS, strict=True):
        for k, lab, col, ls in METHODS:
            xs, ys, lo, hi, txt = [], [], [], [], []
            for n in NS:
                c = cell(data, s, k, n)
                hit = sorted(d["steps_09"] / 1e3 for d in c if d["steps_09"] is not None)
                if not c:
                    continue
                if hit:
                    xs.append(n / 1e3)
                    ys.append(statistics.median(hit))
                    lo.append(hit[0])
                    hi.append(hit[-1])
                txt.append((n / 1e3, len(hit), len(c)))
            if xs:
                ax.plot(xs, ys, ls, color=col, marker="o", ms=4, lw=1.8, label=lab)
                ax.fill_between(xs, lo, hi, color=col, alpha=0.10, lw=0)
            for x, h, t in txt:
                if h < t:
                    y = ys[[*xs].index(x)] if x in xs else None
                    ax.annotate(f"{h}/{t}", (x, y if y is not None else 0), fontsize=7, color=col,
                                xytext=(3, 3), textcoords="offset points")
        if s == "boxworld":
            c = cell(data, s, "dfoci_uncorrected", 100_000)
            hit = sorted(d["steps_09"] / 1e3 for d in c if d["steps_09"] is not None)
            if hit:
                ax.plot([100], [statistics.median(hit)], "x", color="#444444", ms=7, label="D-FOCI uncorrected (stored)")
        never = [lab.replace(", replay control", "").replace(" start", "") for k, lab, *_ in METHODS
                 if any(cell(data, s, k, n) for n in NS)
                 and not any(d["steps_09"] for n in NS[:3] for d in cell(data, s, k, n))]
        if never:
            ax.text(0.02, 0.98, "no run reached 0.9 at N ≤ 50K:\n" + "; ".join(never), transform=ax.transAxes,
                    fontsize=7, va="top", color="#555")
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100], ["10K", "25K", "50K", "100K"])
        ax.minorticks_off()
        ax.set_title(LABEL[s], fontsize=10)
        ax.set_xlabel("N (steps per iteration)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("steps to first success ≥ 0.9 (K)")
    h, lab = axes[-1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.095))
    fig.text(0.5, 0.005, "", fontsize=7)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.text(0.01, 0.01, "Median over runs reaching 0.9, band min–max; k/10 marks cells where fewer runs reached it. "
             "Missing points: no run reached 0.9.\n"
             "D-FOCI's line coincides with Ours, PDDL start, in Taxi and Office (same final abstraction).\n"
             "Box World D-FOCI: corrected spec (at(agent,L)); x = stored uncorrected spec at 100K.", fontsize=7, color="#555")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"steps_to_09.{ext}", dpi=160)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = rows()
    with (OUT / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    (OUT / "report.md").write_text(report(data) + "\n")
    figure(data)
    print(f"{sum(d['source'] == 'new' for d in data)} new runs -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
