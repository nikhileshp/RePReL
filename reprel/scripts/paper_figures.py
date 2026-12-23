"""Paper figures and tables for the Experiments questions (Q1-Q5), from results/archive/largo/.

Figures follow RePReL's format: success rate against environment steps, one panel per
domain, mean over seeds with +-1 SD shaded, one legend row above the panels.
Colours: ours green, the closest baseline (D-FOCI) red, others yellow, purple, blue.

Usage:
    uv run python -m reprel.scripts.paper_figures --out /mnt/project-files/paper/figures
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

L = "results/archive/largo/learn"
S = "results/archive/largo/shift"
GREEN, RED, YELLOW, PURPLE, BLUE = "#1b9e3a", "#d62728", "#e0a800", "#7b3fbf", "#1f6bc2"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "legend.fontsize": 9, "font.family": "serif"})  # fmt: skip


def runs(pattern: str, condition: str, key: str = "points") -> list[list[dict]]:
    files = sorted(glob.glob(pattern)) or sorted(glob.glob(pattern.replace("curves", "s*/curves")))
    out = []
    for f in files:
        out += [r[key] for r in json.loads(Path(f).read_text()) if r["condition"] == condition]
    return [r for r in out if r]


def band(rs: list[list[dict]], grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys = np.array([np.interp(grid, [p["step"] for p in r], [p["success"] for p in r]) for r in rs])
    return ys.mean(0), ys.std(0)


def final(rs: list[list[dict]]) -> tuple[float, float]:
    v = np.array([r[-1]["success"] for r in rs])
    return float(v.mean()), float(v.std())


def panel(ax, lines, steps: int, title: str) -> None:  # noqa: ANN001
    grid = np.linspace(0, steps, 101)
    for label, rs, color, style in lines:
        m, sd = band(rs, grid)
        # Ours on top: several curves coincide exactly (same state partition).
        z = 5 if color == GREEN else 3
        ax.plot(grid, m, color=color, lw=1.8, ls=style, label=label, zorder=z)
        ax.fill_between(grid, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=color,
                        alpha=0.15, lw=0)  # fmt: skip
    ax.set_title(title)
    ax.set_xlabel("Number of steps")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, steps)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.grid(alpha=0.3)


def legend_above(fig, axes) -> None:  # noqa: ANN001
    seen = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            seen.setdefault(lab, h)
    ncol = len(seen) if len(axes) > 1 else 2
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip


def q1(out: Path) -> dict:
    cfg = {
        "Taxi (3 passengers)": (500_000, [
            ("TRIM (ours)", runs(f"{L}/taxi_fixed/curves.json", "largo_fixed"), GREEN, "-"),
            ("D-FOCI (expert)", runs(f"{L}/taxi/curves.json", "reprel_dfoci"), RED, "-"),
            ("Initial graph only", runs(f"{L}/taxi_start_only/curves.json", "largo_fixed"),
             YELLOW, "-"),
            ("TRIM before fixed-size step", runs(f"{L}/taxi/curves.json", "largo"), BLUE, "-"),
            ("No abstraction", runs(f"{L}/taxi/curves.json", "reprel_none"), PURPLE, "-"),
        ]),
        "Office World": (200_000, [
            ("TRIM (ours)", runs(f"{L}/office/curves.json", "largo"), GREEN, "-"),
            ("D-FOCI (expert)", runs(f"{L}/office/curves.json", "reprel_dfoci"), RED, "-"),
            ("Initial graph only", runs(f"{L}/office_start_only/curves.json", "largo_fixed"),
             YELLOW, "-"),
            ("No abstraction", runs(f"{L}/office/curves.json", "reprel_none"), PURPLE, "-"),
        ]),
        "Box World (2 boxes)": (500_000, [
            ("TRIM (ours)", runs(f"{L}/boxworld_fixed/curves.json", "largo_fixed"), GREEN, "-"),
            ("D-FOCI (expert)", runs(f"{L}/boxworld/curves.json", "reprel_dfoci"), RED, "-"),
            ("Initial graph only", runs(f"{L}/boxworld_start_only/curves.json", "largo_fixed"),
             YELLOW, "-"),
            ("TRIM before fixed-size step", runs(f"{L}/boxworld/curves.json", "largo"), BLUE,
             "-"),
            ("No abstraction", runs(f"{L}/boxworld/curves.json", "reprel_none"), PURPLE, "-"),
        ]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=200)
    table = {}
    for ax, (title, (steps, lines)) in zip(axes, cfg.items(), strict=True):
        panel(ax, lines, steps, title)
        table[title] = {lab: (*final(rs), len(rs), reach(rs)) for lab, rs, _, _ in lines}
    axes[0].set_ylabel("Success rate")
    legend_above(fig, axes)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out / "q1_learning_curves")
    return table


def reach(rs: list[list[dict]], thr: float = 0.9) -> str:
    """Median steps at which the seed first reaches thr (counted over seeds that do)."""
    hits = [next((p["step"] for p in r if p["success"] >= thr), None) for r in rs]
    got = [h for h in hits if h is not None]
    if not got:
        return "--"
    return f"{np.median(got) / 1000:.0f}k ({len(got)}/{len(rs)})"


def q2(out: Path) -> dict:
    warm = (f"{L}/boxworld_warm3/s*/curves.json", "target_points")
    lines = [
        ("TRIM, warm start", runs(warm[0], "largo_fixed", warm[1]), GREEN, "-"),
        ("D-FOCI, warm start", runs(warm[0], "reprel_dfoci", warm[1]), RED, "-"),
        ("TRIM, from scratch", runs(f"{L}/boxworld_scratch3/s*/curves.json", "largo_fixed"),
         GREEN, "--"),
        ("D-FOCI, from scratch",
         runs(f"{L}/boxworld_scratch3_dfoci/s*/curves.json", "reprel_dfoci"), RED, "--"),
    ]
    panels = [("Box World, 2 $\\rightarrow$ 3 boxes", lines, 300_000)]
    tw = f"{L}/taxi_warm4/s*/curves.json"
    if glob.glob(tw) and glob.glob(f"{L}/taxi_scratch4/s*/curves.json"):
        panels.insert(0, ("Taxi, 3 $\\rightarrow$ 4 passengers", [
            ("TRIM, warm start", runs(tw, "largo_fixed", "target_points"), GREEN, "-"),
            ("D-FOCI, warm start", runs(tw, "reprel_dfoci", "target_points"), RED, "-"),
            ("TRIM, from scratch", runs(f"{L}/taxi_scratch4/s*/curves.json", "largo_fixed"),
             GREEN, "--"),
            ("D-FOCI, from scratch",
             runs(f"{L}/taxi_scratch4/s*/curves.json", "reprel_dfoci"), RED, "--"),
        ], 300_000))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 0.4, 3.2), dpi=200,
                             squeeze=False)  # fmt: skip
    table = {}
    for ax, (title, ls, steps) in zip(axes[0], panels, strict=True):
        panel(ax, ls, steps, title)
        ax.set_xlabel("Number of steps in the larger task")
        table[title] = {
            lab: (float(np.mean([r[0]["success"] for r in rs])), *final(rs), len(rs))
            for lab, rs, _, _ in ls
        }
    axes[0][0].set_ylabel("Success rate")
    legend_above(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.84 if len(panels) > 1 else 0.78))
    save(fig, out / "q2_transfer")
    return table


def q4(out: Path) -> dict:
    lines = [
        ("TRIM, operator-definition start", runs(f"{S}/office_pddl/curves.json", "largo"),
         GREEN, "-"),
        ("D-FOCI (expert)", runs(f"{S}/office_pddl/curves.json", "reprel_dfoci"), RED, "-"),
        ("TRIM, empty start", runs(f"{S}/office_empty/curves.json", "largo"), BLUE, "-"),
        ("No abstraction", runs(f"{S}/office_pddl/curves.json", "reprel_none"), PURPLE, "-"),
    ]
    fig, ax = plt.subplots(figsize=(4.2, 3.4), dpi=200)
    panel(ax, lines, 300_000, "Office World, office moves")
    ax.set_ylabel("Success rate")
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout()
    save(fig, out / "q4_office_shift")
    rr = runs(f"{S}/office_rerefine/curves.json", "largo")
    table = {lab: final(rs) for lab, rs, _, _ in lines}
    table["TRIM, empty start, refined on the moving office (control)"] = final(rr)
    return table


def save(fig, stem: Path) -> None:  # noqa: ANN001
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def pm(m: float, s: float) -> str:
    return f"{m:.2f} $\\pm$ {s:.2f}"


def tables(out: Path, t1: dict, t2: dict, t4: dict) -> None:
    rows = []
    for dom, conds in t1.items():
        for i, (lab, (m, s, _n, r)) in enumerate(conds.items()):
            d = f"\\multirow{{{len(conds)}}}{{*}}{{{dom}}}" if i == 0 else ""
            rows.append(f"{d} & {lab} & {pm(m, s)} & {r} \\\\")
        rows.append("\\midrule")
    (out / "q1_table.tex").write_text(tex_table(
        "Q1: final success (mean $\\pm$ SD, 5 seeds) and median steps to 0.9 success "
        "(seeds that reach it).", "tab:q1", "llcc",
        "Domain & Abstraction & Final success & Steps to 0.9", rows[:-1]))  # fmt: skip

    rows = []
    for dom, conds in t2.items():
        for i, (lab, (s0, m, s, _n)) in enumerate(conds.items()):
            d = f"\\multirow{{{len(conds)}}}{{*}}{{{dom}}}" if i == 0 else ""
            rows.append(f"{d} & {lab} & {s0:.2f} & {pm(m, s)} \\\\")
        rows.append("\\midrule")
    (out / "q2_table.tex").write_text(tex_table(
        "Q2: success in the larger task at its first evaluation (jumpstart) and after 300k "
        "steps of training there (mean $\\pm$ SD, 5 seeds). Warm start: trained on the smaller "
        "task first.", "tab:q2", "llcc",
        "Task & Learner & Step 0 & After 300k", rows[:-1]))  # fmt: skip

    rows = []
    for op, f in (("pick\\_key", "pick_key"), ("unlock", "unlock")):
        for boxes, suffix in (("2", ""), ("3", "_3boxes")):
            d = json.loads(Path(f"results/archive/largo/exact_astar/{f}{suffix}.json").read_text())
            a = d["abstractions"]
            for lab, key in (("TRIM (ours)", "fixed-size (ours)"), ("D-FOCI", "hand D-FOCI")):
                x = a[key]
                share = 100 * x["bad_ground"] / d["ground_states"]
                rows.append(f"{op} & {boxes} & {lab} & {x['abstract']:,} & {x['bad']} & "
                            f"{share:.1f}\\% & {x['max_loss']:.2f} \\\\")  # fmt: skip
    (out / "q3_table.tex").write_text(tex_table(
        "Q3: exact check against $Q^*$ (value iteration on every reachable state of the seen "
        "Box World layouts). Bad groups: abstract states with no action optimal for all their "
        "ground states.", "tab:q3", "lllrrrr",
        "Operator & Boxes & Abstraction & Abstract states & Bad groups & Ground states in bad "
        "groups & Max value lost", rows))  # fmt: skip

    rows = []
    start = {
        "Taxi": (f"{L}/taxi_start_only/curves.json", f"{L}/taxi_fixed/curves.json"),
        "Office World": (f"{L}/office_start_only/curves.json", f"{L}/office/curves.json"),
        "Box World": (f"{L}/boxworld_start_only/curves.json", f"{L}/boxworld_fixed/curves.json"),
    }
    for dom, (so, full) in start.items():
        cond = "largo" if dom == "Office World" else "largo_fixed"
        rows.append(f"{dom} & {pm(*final(runs(so, 'largo_fixed')))} & "
                    f"{pm(*final(runs(full, cond)))} \\\\")  # fmt: skip
    t4lab = list(t4)
    rows.append("\\midrule")
    rows.append(f"Office World, office moves & \\multicolumn{{2}}{{c}}{{empty start "
                f"{pm(*t4[t4lab[2]])}; operator-definition start {pm(*t4[t4lab[0]])}}} \\\\")
    (out / "q4_table.tex").write_text(tex_table(
        "Q4: initial graph without refinement vs. \\method{} (initial graph + refinement), "
        "final success (mean $\\pm$ SD, 5 seeds). Last row: refined on the fixed map, trained "
        "where the office moves among four rooms.", "tab:q4", "lcc",
        "Domain & Initial graph only & \\method{}", rows))  # fmt: skip

    rows = []
    for dom, f in (("Taxi", "taxi"), ("Office World", "office"), ("Box World", "boxworld")):
        recs = json.loads(Path(f"results/archive/largo/rows/{f}/rows.json").read_text())
        groups: dict[tuple[str, str], list[dict]] = {}
        for r in recs:
            groups.setdefault((r["operator"], r["start"]), []).append(r)
        for (op, st), rs in groups.items():
            need = [r["rows_needed"] for r in rs]
            secs = [r["runs"][-1]["s"] for r in rs]
            star = "$^*$" if max(need) >= rs[0]["runs"][-1]["n"] else ""
            start = "operator def." if st == "pddl" else st
            rows.append(f"{dom} & {op.replace('_', chr(92) + '_')} & {start} & "
                        f"{int(np.median(need)):,}{star} ({min(need):,}--{max(need):,}) & "
                        f"{np.median(secs):.0f} \\\\")
    (out / "q5_table.tex").write_text(tex_table(
        "Q5: rows needed per operator (median and range over 5 seeds): smallest data size "
        "from which refinement returns its final graph. $^*$: some seed changes until the "
        "largest size tried (15k rows). Last column: refinement time at 15k rows (s).",
        "tab:q5", "lllrr", "Domain & Operator & Start & Rows needed & Time (s)", rows))


def tex_table(caption: str, label: str, cols: str, head: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (f"\\begin{{table}}[t]\n\\centering\\small\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
            f"{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="results/archive/largo/paper")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t1, t2, t4 = q1(out), q2(out), q4(out)
    tables(out, t1, t2, t4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
