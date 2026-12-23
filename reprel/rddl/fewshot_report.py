"""Summary table and success curves of the few-shot runs of the picked proposer candidates,
shared by Taxi and Box World.

curves: {op: {test set: {label: {"warm" | "cold": [success curve per seed]}}}}.
"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ("#2a78d6", "#1baf7a", "#eb6834", "#7b3fbf", "#eda100")
MARKS = (0, 1_000, 2_000, 5_000, 10_000, 25_000, 50_000)


def settles(x: list[int], mean: np.ndarray, level: float = 0.99) -> int | None:
    below = np.nonzero(mean < level - 1e-9)[0]
    k = 0 if len(below) == 0 else below[-1] + 1
    return x[k] if k < len(x) else None


def report(curves: dict, x: list[int], out: Path, title: str, protocol: str) -> None:
    lines = [f"# {title}", "", protocol, "", __doc__.strip().split("\n\n")[1].split("}}}}.\n")[1], "",
             "| op | test set | abstraction | start | " + " | ".join(
                 f"{m // 1000}k" for m in MARKS) + " | mean over 0-10k | settles >= 0.99 | seeds at "
             "1.00 at the end |", "|---" * (7 + len(MARKS)) + "|"]
    summary: dict = {}
    for op, sets in curves.items():
        for s, runs in sets.items():
            for name, modes in runs.items():
                for mode, per_seed in modes.items():
                    a = np.asarray(per_seed)
                    m = a.mean(0)
                    k = settles(x, m)
                    full = f"{int((a[:, -1] > 1 - 1e-9).sum())}/{len(a)}"
                    early = float(m[:x.index(10_000) + 1].mean())
                    summary.setdefault(op, {}).setdefault(s, {}).setdefault(name, {})[mode] = {
                        "at": {str(v): float(m[x.index(v)]) for v in MARKS}, "mean_0_10k": early,
                        "settles_099": k, "seeds_at_1": full, "sd_end": float(a[:, -1].std())}
                    lines.append(f"| {op} | {s} | {name} | {mode} | " + " | ".join(
                        f"{m[x.index(v)]:.3f}" for v in MARKS) + f" | {early:.3f} | "
                        f"{'-' if k is None else f'{k // 1000}k'} | {full} |")
    (out / "fewshot_picks.json").write_text(json.dumps(
        {"protocol": protocol, "checkpoints": x, "summary": summary, "curves": curves}, indent=1))
    (out / "fewshot_picks.md").write_text("\n".join(lines) + "\n")

    n = max(len(v) for v in curves.values())
    for xmax, tag in ((x[-1], ""), (10_000, "_0-10k")):
        keep = [k for k, v in enumerate(x) if v <= xmax]
        fig, axes = plt.subplots(len(curves), n, figsize=(4.6 * n, 4.1 * len(curves)), sharey=True,
                                 squeeze=False)
        for i, (op, sets) in enumerate(curves.items()):
            for j, (s, runs) in enumerate(sets.items()):
                ax = axes[i][j]
                for c, (name, modes) in zip(COLORS, runs.items()):
                    for mode, style in (("warm", {"lw": 2}), ("cold", {"lw": 1.1, "ls": "--"})):
                        ax.plot([x[k] / 1000 for k in keep], np.mean(modes[mode], 0)[keep], color=c,
                                label=f"{name}{' (cold)' if mode == 'cold' else ''}", **style)
                ax.set_ylim(0, 1.03)
                ax.grid(alpha=.25)
                ax.set_title(f"{op}: {s}", fontsize=10)
                ax.set_xlabel("environment steps on the test map (thousands)", fontsize=9)
                if j == 0:
                    ax.set_ylabel("success")
                    ax.legend(fontsize=7, loc="lower right")
        seeds = len(next(iter(next(iter(next(iter(curves.values())).values())).values()))["warm"])
        fig.suptitle(f"{title}: solid = start from training (warm), dashed = scratch (cold); "
                     f"mean of {seeds} seeds", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out / f"fewshot_picks{tag}.png", dpi=150)
        plt.close(fig)
