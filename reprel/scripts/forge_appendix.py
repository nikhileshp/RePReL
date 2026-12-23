"""Appendix panels for the FORGE paper (Dec 14): one small PDF per panel, so the LaTeX can put
two panels, or a panel and a table, side by side. Also writes the learning-number tables as
LaTeX fragments, computed from curves.json (nothing typed in by hand except labels).

    uv run --with matplotlib --with numpy python reprel/scripts/forge_appendix.py

Writes results/archive/forge_dec14/paper/appendix/{*.pdf,*.png,*.tex}.
"""
from __future__ import annotations

import glob
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import forge_results as fr  # noqa: E402
from forge_results import BLUE, GREEN, GREY, ORANGE, PURPLE, RED, TEAL, YELLOW  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = fr.ROOT
OUT = ROOT / "results/archive/forge_dec14" / "paper" / "appendix"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 3.4, 2.5  # one panel = half of \textwidth in a two-column paper
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
L = fr.L


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", name)


def series_of(line, key="points"):
    s = [getattr(r, key) for r in line.runs]
    return [x for x in s if x]


def curve(ax, line, smooth=1, key="points", label=None):
    ser = series_of(line, key)
    if not ser:
        return 0
    n = min(map(len, ser))
    x = np.array([st.median(s[i]["step"] for s in ser) for i in range(n)])
    y = np.array([[s[i]["success"] for i in range(n)] for s in ser])
    if smooth > 1:
        k = np.ones(smooth) / smooth
        y = np.array([np.convolve(r, k, mode="valid") for r in y])
        x = x[smooth - 1:]
    m = y.mean(0)
    sd = y.std(0, ddof=1) if len(ser) > 1 else np.zeros_like(m)
    ax.plot(x, m, line.style, color=line.color, lw=1.3, zorder=line.z,
            label=f"{label or line.label} ({len(ser)} seeds)")
    ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=line.color,
                    alpha=0.13, lw=0, zorder=line.z - 1)
    return len(ser)


def finish(ax, title, ylim=(-0.02, 1.02), ylabel="success rate", loc="lower right"):
    ax.set_title(title)
    ax.set_ylim(*ylim)
    ax.set_xlabel("environment steps")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(loc=loc, framealpha=0.9)


def stats(line, key="points"):
    """final (mean of last 5 evals) mean +- SD, median steps to 0.9 (reached/total)."""
    ser = series_of(line, key)
    fin = [fr._final(s) for s in ser]
    s9 = [x for x in (fr._steps(s) for s in ser) if x is not None]
    f = "--" if not fin else (f"{st.mean(fin):.2f}" if len(fin) == 1
                              else f"{st.mean(fin):.2f} $\\pm$ {st.stdev(fin):.2f}")
    t = fr.k_(int(st.median(s9))) if s9 else "--"
    return len(ser), f, f"{t} ({len(s9)}/{len(ser)})"


def tex_rows(rows):
    return "\n".join(" & ".join(map(str, r)) + r" \\" for r in rows)


tables: dict[str, str] = {}

# ------------------------------------------------ A. Box World FORGE variants (tabular, 3M)
bw = [L("strict", "FORGE: 1124 + 1084", GREEN, ["forge_dec14/runs/tab3m_forgestrict_s*/curves.json"], z=6),
      L("bfB", "Earlier Test: 1867 + 635", ORANGE, ["forge_dec14/runs/tab3m_forgebfB_s*/curves.json"], style="--"),
      L("dev", "card_free: 1615 + 635", PURPLE, ["forge_dec14/runs/tab3m_forgedev_s*/curves.json"], style=":"),
      L("ground", "Grounded", GREY, ["forge_dec14/runs/tab3m_ground_s*/curves.json"], style="-."),
      L("dfoci", "Expert-written", RED, ["forge_dec14/runs/tab3m_dfoci_s*/curves.json"])]
fig, ax = plt.subplots(figsize=(W, H))
for ln in bw:
    curve(ax, ln, smooth=5)
finish(ax, "Box World, 2 boxes, tabular", ylim=(0.4, 1.0),
       ylabel="success (running mean, 5 evals)")
save(fig, "bw_variants")
tables["bw_variants_learning"] = tex_rows([[ln.label.split(":")[0], *stats(ln)] for ln in bw])

# ------------------------------------------------ B. Taxi pickup candidates (tabular, 500k)
taxi = [L("231", "FORGE (231)", GREEN, ["forge_dec14/runs/taxi_forge_tab_s*/curves.json"], z=6),
        L("228", "nav (228)", ORANGE, ["forge_dec14/runs/taxi_forge228_tab_s*/curves.json"], style="--"),
        L("223", "quad_blk (223)", PURPLE, ["forge_dec14/runs/taxi_forge223_tab_s*/curves.json"], style=":"),
        L("214", "rel + blocked (214)", BLUE, ["forge_dec14/runs/taxi_forge214_tab_s*/curves.json"], style="-."),
        L("dfoci", "Expert-written (220)", RED, ["largo/learn/taxi/curves.json"], "reprel_dfoci")]
fig, ax = plt.subplots(figsize=(W, H))
for ln in taxi:
    curve(ax, ln)
finish(ax, "Taxi pickup, 3 passengers, tabular")
ax.set_xlim(0, 300_000)
save(fig, "taxi_candidates")


def zs(line):
    v = [r.transfer[0] for r in line.runs if r.transfer]
    return "--" if not v else f"{st.mean(v):.2f}"


tables["taxi_candidates_learning"] = tex_rows([[ln.label, *stats(ln), zs(ln)] for ln in taxi])

# ------------------------------------------------ C. size vs mean Q* deviation (proposer candidates)
# (label, states, eps raw, mean dev, run glob for 1M success, passes the current Test)
# eps / dev from results/archive/forge_dec14/proposer/batch/tradeoff/audit_*; pass flags = rescore under the
# stricter Test (Experiments thread, Dec 14 15:27Z): only 1124 and the Refine+Drop states pass.
PK = [("513", 513, 1.187, .1374, "trade_pk513_s*", False), ("805", 805, .807, .0626, "trade_pk805_s*", False),
      ("1444", 1444, .807, .0553, "trade_pk1444_s*", False), ("1464", 1464, .815, .0678, "trade_pk1464_s*", False),
      ("1615", 1615, .783, .0124, "trade_pk1615_s*", False),
      ("1867", 1867, .404, .0054, "tab3m_forgebfB_s[01]", True),
      ("1124", 1124, .404, .0072, "tab3m_forgestrict_s[01]", True)]
UL = [("314", 314, 1.406, .1339, "trade_ul314_s*", False), ("440", 440, 1.199, .0664, "trade_ul440_s*", False),
      ("635", 635, .799, .0101, "tab3m_forgebfB_s[01]", False),
      ("1084", 1084, .799, .0091, "trade_ul1084_s*", True)]


def early(globpat, budget=1_000_000):
    vals = []
    for f in sorted(glob.glob(str(ROOT / "results/archive/forge_dec14/runs" / globpat / "curves.json"))):
        pts = json.loads(Path(f).read_text())[0]["points"]
        vals.append(st.mean(p["success"] for p in pts if p["step"] <= budget))
    return (st.mean(vals), len(vals)) if vals else (float("nan"), 0)


rows_tr = []
for name, data in (("pick_key", PK), ("unlock", UL)):
    fig, ax = plt.subplots(figsize=(W, H))
    pts = [(d, *early(d[4])) for d in data]
    xs = [d[1] for d, _, _ in pts]
    ys = [d[3] for d, _, _ in pts]
    cs = [s for _, s, _ in pts]
    sc = ax.scatter(xs, ys, c=cs, cmap="viridis", vmin=.6, vmax=.82, s=40, zorder=3,
                    edgecolor="k", linewidth=[1.4 if d[5] else .4 for d, _, _ in pts],
                    marker="o")
    for (d, s, n), x, y in zip(pts, xs, ys):
        right = x > 0.75 * max(xs)
        off, ha = ((-5, 5), "right") if right else ((5, 5), "left")
        if d[0] in ("1867", "1084"):
            off, ha = (0, -11), "center"
        if d[0] == "1615":
            off, ha = (0, 6), "center"
        ax.annotate(f"{d[0]}{'' if d[5] else '*'}", (x, y), textcoords="offset points",
                    xytext=off, ha=ha, fontsize=6.5)
        rows_tr.append([name.replace("_", r"\_"), d[0], f"{d[2] / 11:.3f}", f"{d[3]:.4f}",
                        f"{s:.2f}", str(n), "yes" if d[5] else "no"])
    ax.axhline(0.02, color="k", lw=.7, ls="--")
    ax.text(0.02, 0.022, " threshold 0.02", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.5)
    ax.set_xlabel("abstract states (2 boxes)")
    ax.set_ylabel(r"mean $Q^*$ deviation")
    ax.set_title(f"Box World {name}: candidates (2 seeds each)\n* = fails the Test; bold edge = passes")
    ax.grid(alpha=.3)
    ax.margins(x=.12, y=.15)
    fig.colorbar(sc, ax=ax, label="mean success, first 1M steps", shrink=.9)
    save(fig, f"tradeoff_{name}")
tables["tradeoff"] = tex_rows(rows_tr)

# ------------------------------------------------ D. DQN learning curves
bw_dqn = [L("off", "Offsets: 1124 + 605", GREEN, ["forge_dec14/runs/haiku_dqn_s*/curves.json"], z=6),
          L("rd", "Refine+Drop: 1867 + 1084", ORANGE, ["largo/dqn4/A_boxworld_trim_*/curves.json"], style="--"),
          L("dfoci", "Expert-written", RED, ["largo/dqn4/A_boxworld_dfoci_*/curves.json"]),
          L("ground", "Grounded", YELLOW, ["largo/dqn4/A_boxworld_ground_*/curves.json"]),
          L("none", "No abstraction", PURPLE, ["largo/dqn4/A_boxworld_none_*/curves.json"], style=":")]
taxi_dqn = [L("ex", "Exists-bit (231)", GREEN, ["largo/dqn5/taxi_trim_*/curves.json"], z=6),
            L("rd", "Refine+Drop (220)", ORANGE, ["largo/dqn5/taxi_plain_*/curves.json"], style="--"),
            L("dfoci", "Expert-written", RED, ["largo/dqn5/taxi_dfoci_*/curves.json"]),
            L("ground", "Grounded", YELLOW, ["largo/dqn5/taxi_ground_*/curves.json"]),
            L("none", "No abstraction", PURPLE, ["largo/dqn5/taxi_none_*/curves.json"], style=":")]
for name, lines, title in (("dqn_bw", bw_dqn, "Box World, 2 boxes, DQN"),
                           ("dqn_taxi", taxi_dqn, "Taxi, 3 passengers, DQN")):
    fig, ax = plt.subplots(figsize=(W, H))
    for ln in lines:
        curve(ax, ln)
    finish(ax, title, loc="center right")
    save(fig, name)
    tables[name] = tex_rows([[ln.label, *stats(ln), zs(ln)] for ln in lines])

# ------------------------------------------------ E. transfer to 3 boxes, warm vs scratch
def ws(tag, label, color, warm, scratch):
    return (L(tag + "w", label + " warm", color, warm), L(tag + "s", label + " scratch", color, scratch, style="--"))


dqn_ws = [ws("off", "Offsets", GREEN, ["forge_dec14/runs/forge_dqn_warm_*/curves.json"], ["forge_dec14/runs/forge_dqn_scratch_*/curves.json"]),
          ws("rd", "Refine+Drop", ORANGE, ["largo/dqn4/B_warm_trim_*/curves.json"], ["largo/dqn4/B_scratch_trim_*/curves.json"]),
          ws("ex", "Expert-written", RED, ["largo/dqn4/B_warm_dfoci_*/curves.json"], ["largo/dqn4/B_scratch_dfoci_*/curves.json"])]
tab_ws = [ws("st", "FORGE 1124+1084", GREEN, ["forge_dec14/runs/tr3_warm_strict_s*/curves.json"], ["forge_dec14/runs/tr3_scratch_strict_s*/curves.json"]),
          ws("bf", "Earlier Test", ORANGE, ["forge_dec14/runs/tr3_warm_bfB_s*/curves.json"], ["forge_dec14/runs/tr3_scratch_bfB_s*/curves.json"]),
          ws("dv", "card_free", PURPLE, ["forge_dec14/runs/tr3_warm_dev_s*/curves.json"], ["forge_dec14/runs/tr3_scratch_dev_s*/curves.json"]),
          ws("ex", "Expert-written", RED, ["forge_dec14/runs/tr3_warm_dfoci_s*/curves.json"], ["forge_dec14/runs/tr3_scratch_dfoci_s*/curves.json"])]
for name, pairs, title, smooth in (("transfer_dqn", dqn_ws, "Box World 3 boxes, DQN", 1),
                                   ("transfer_tab", tab_ws, "Box World 3 boxes, tabular", 5)):
    fig, ax = plt.subplots(figsize=(W, H))
    drawn, rows = 0, []
    for w, s in pairs:
        drawn += curve(ax, w, key="target", smooth=smooth)
        drawn += curve(ax, s, smooth=smooth)
        nw, fw, tw = stats(w, "target")
        ns, fs_, ts = stats(s)
        first = [r.target[0]["success"] for r in w.runs if r.target]
        rows.append([w.label[:-5], f"{nw}/{ns}", "--" if not first else f"{st.mean(first):.2f}", fw, fs_, tw, ts])
    if not drawn:
        ax.text(.5, .5, "runs pending", ha="center", va="center", transform=ax.transAxes)
    finish(ax, title + ": warm (solid) vs scratch (dashed)",
           ylabel="success" + (" (running mean, 5 evals)" if smooth > 1 else ""))
    save(fig, name)
    tables[name] = tex_rows(rows)

for k, v in tables.items():
    (OUT / f"rows_{k}.tex").write_text(f"% generated by reprel/scripts/forge_appendix.py\n{v}\n")
    print(f"--- {k}\n{v}")
