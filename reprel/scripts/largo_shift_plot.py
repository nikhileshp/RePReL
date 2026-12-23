"""Shift figure: success vs steps in the shifted variant (median over seeds, min-max shaded).

Office: office moves among 4 rooms; Box World: a key sits left or right of its lock.
States were refined on the original generator and not re-refined.

Usage:
    uv run python -m reprel.scripts.largo_shift_plot --out results/archive/largo/shift/shift_curves.png
"""

from __future__ import annotations

import argparse
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = "results/archive/largo/shift"
PANELS = {
    "Office, moving office": [
        # These three runs are identical per seed (same partition of the visited states).
        ("refined, PDDL start = D-FOCI = re-refined on shifted data",
         f"{R}/office_pddl/curves.json", "largo", "#257de0"),
        ("refined, empty start: at(agent)", f"{R}/office_empty/curves.json", "largo", "#6a4ce2"),
        ("no abstraction", f"{R}/office_pddl/curves.json", "reprel_none", "#8a8a8a"),
    ],
    "Box World, key left or right of lock": [
        ("unlock with at(L) (prior kept)", f"{R}/boxworld_prior/s*/curves.json", "largo_fixed",
         "#257de0"),
        ("D-FOCI", f"{R}/boxworld_proxy/s*/curves.json", "reprel_dfoci", "#f47230"),
        ("unlock with at(Key) (refined)", f"{R}/boxworld_proxy/s*/curves.json", "largo_fixed",
         "#6a4ce2"),
    ],
}


def runs(pattern: str, condition: str) -> list[list[dict]]:
    out = []
    for path in sorted(glob.glob(pattern)):
        out += [c["points"] for c in json.load(open(path)) if c["condition"] == condition]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=f"{R}/shift_curves.png")
    args = parser.parse_args(argv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    for ax, (title, lines) in zip(axes, PANELS.items(), strict=True):
        for label, pattern, cond, color in lines:
            rs = runs(pattern, cond)
            n = min(len(r) for r in rs)
            x = np.array([p["step"] for p in rs[0][:n]]) / 1000
            y = np.array([[p["success"] for p in r[:n]] for r in rs])
            ax.plot(x, np.median(y, 0), color=color, lw=2, label=f"{label} (n={len(rs)})")
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.12, lw=0)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("steps in the shifted env (thousands)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    axes[0].set_ylabel("success rate (median, min-max)")
    fig.tight_layout()
    fig.savefig(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
