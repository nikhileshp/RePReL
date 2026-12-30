"""Safety against episode reward of the LLM's candidates: results/studies/no_loops/PLAN.md,
experiment 2. Reads ``same_measures`` and ``same_no_loops judge``.

    GRID_SAMPLED=1 BOXWORLD_NEW=1 python -m reprel.rddl.plot_safety_reward OUT.png [side]
"""

from __future__ import annotations

import sys

import numpy as np

from . import same_measures as sm
from . import same_no_feedback as nf
from . import same_no_loops as nl
from . import same_validate as sv

BLUE, ORANGE, GREY = "#2a6fbb", "#c8511b", "#8a8a8a"


def load(side: str) -> list[dict]:
    """One row per working candidate."""
    out = []
    for dom in nf.OPS:
        m = sv.read(nf.HOME / "measures/feedback" / f"{dom}.json") | sv.read(
            nf.HOME / "measures" / side / f"{dom}.json")
        t = sv.read(nl.HOME / "test/feedback" / f"{dom}.json") | sv.read(
            nl.HOME / "test" / side / f"{dom}.json")
        for op in nf.OPS[dom]:
            for n in range(5):
                for h in nf.history(side, dom, op, n):
                    k = f"{n}|{op}|{sv.cid(h)}"
                    if nf.works(h):
                        out.append({"dom": dom, "op": f"{dom} {op}", "run": n, "round": h["round"],
                                    "unsafe": h["result"]["uncovered_share"],
                                    "safe": h["result"]["unsafe"] == 0, "lost": t[k]["lost"],
                                    "passes": t[k]["bad"] == 0, **{
                                        w: m[k]["validation"][w] for w in sm.WHAT}})
    return out


def ranks(x: np.ndarray) -> np.ndarray:
    _, at, n = np.unique(np.round(x, 6), return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[at]


def link(rows: list[dict], a: str, b: str) -> dict[str, float]:
    """Rank correlation within every operator (left out where one of the two never changes)."""
    out = {}
    for op in dict.fromkeys(r["op"] for r in rows):
        x, y = (ranks(np.array([r[w] for r in rows if r["op"] == op])) for w in (a, b))
        if x.std() and y.std():
            out[op] = float(np.corrcoef(x, y)[0, 1])
    return out


def by_round(rows: list[dict], what: str) -> list[float]:
    ops = dict.fromkeys(r["op"] for r in rows)
    return [float(np.mean([np.mean([r[what] for r in rows if r["op"] == o and r["round"] == k])
                           for o in ops])) for k in sorted({r["round"] for r in rows})]


def main(figure: str, side: str = "feedback") -> int:
    rows = load(side)
    print(len(rows), "candidates;", sum(r["safe"] for r in rows), "pass pi*,",
          sum(r["passes"] for r in rows), "pass no loops")
    for a in ("unsafe", "lost"):
        for b in ("reward", "reached", "loop"):
            c = link(rows, a, b)
            print(f"{a:7} with {b:8} {np.mean(list(c.values())):+.2f} over {len(c)} operators",
                  {k: round(v, 2) for k, v in c.items()} if b == "reward" else "")
    for w in ("unsafe", "lost", "loop", "reached", "reward"):
        print(f"{w:8}", " ".join(f"{x:.3f}" for x in by_round(rows, w)))

    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8), width_ratios=(1, 1.15))
    n = range(1, len(by_round(rows, "reward")) + 1)
    for w, color, word in (("unsafe", GREY, "in an unsafe abstract state (π*)"),
                           ("lost", ORANGE, "policy can get stuck in a loop or fail")):
        y = [100 * v for v in by_round(rows, w)]
        ax[0, 0].plot(n, y, "o-", color=color, lw=1.8, ms=4, label=word)
    ax[0, 0].set(ylim=(0, None), ylabel="% of training states", xticks=list(n))
    ax[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    ax[1, 0].plot(n, by_round(rows, "reward"), "o-", color=BLUE, lw=1.8, ms=4)
    ax[1, 0].set(ylabel="reward per episode,\nvalidation maps", xlabel="round", xticks=list(n))
    lo = min(by_round(rows, "reward"))
    ax[1, 0].set_ylim(np.floor(lo) - 1, 11)
    for a, w, word, color in ((ax[0, 1], "unsafe", "% of training states in an unsafe abstract "
                               "state (π*)", GREY),
                              (ax[1, 1], "lost", "% of training states where the policy can get "
                               "stuck in a loop or fail", ORANGE)):
        a.scatter([100 * r[w] for r in rows], [r["reward"] for r in rows], s=9, alpha=.35,
                  color=color, lw=0)
        c = np.mean(list(link(rows, w, "reward").values()))
        a.set(xlabel=word, ylabel="reward per episode")
        a.set_title(f"mean rank correlation within an operator: {c:+.2f}".replace("-", "−"),
                    fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(figure, dpi=250)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
