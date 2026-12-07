"""Replay the loop's update on prefixes of the stored round-0 logs (no training, no LLM).

Taxi with 2 and 3 passengers, conditions 1b, 1d and 1g, seeds 3000 to 3009 (the 100,000-step
runs). For each run and each prefix length N, the in-scope rows of the round-0 log with
step < N are fed to the loop's ``feed`` exactly as the loop feeds a whole log: every
starting candidate of the run (1b, 1d: the LLM's; 1g: the empty DBN), decisions on the
whole prefix repeated until nothing changes (so a newly kept variable gets its parent
check), 1d's removal inside those decisions, then the candidates ranked as the loop ranks
them. The best candidate is graded against the simulator check (``keys/taxi_p<n>.json``).
At N = 100,000 (the whole log) this reproduces the stored round-0 DBNs; the script checks it.

This measures how much data the decision rule needs on a log collected by one learner
(round 0's, which trained on the start for 100,000 steps); it is not a smaller step
budget (that is the sweep, section 3b).

Grading, per run and N, summed over the two operators (edges between variables only, as
in ``dynabs_exp1_edges.py``):

- needed: edges the check marks as needed into reward, termination or a variable the
  check's DBN keeps (the edges that shape the abstraction); present = those in the DBN,
  share = present / needed. Needed edges into a variable that is not kept are never
  compared by the loop; they are counted apart (``needed_all``, ``present_all``);
- missing among the 13 (``missing_among_needed``): needed - present, the same set as the
  share;
- missing compared (``missing_compared``): needed edges into reward, termination or a
  variable the graded DBN itself keeps that it lacks (the loop's own reading, as in
  ``dynabs_exp1_edges.py``). Its set grows with the DBN's kept set: the empty DBN keeps
  nothing, so only the 8 needed edges into reward and termination count;
- wrong: edges the update added that are not needed;
- spurious: edges of the starting DBN still there that are not needed;
- of wrong + spurious: harmful when taking the edge away changes the kept set, harmless
  otherwise;
- ties seen (a non-singleton conflict set the update waited on, or one in the final ledger, as
  in the sweep) and left open (in the final ledger).

At N = 0 the graded DBN is candidate 0, the one round 0 trains (no rows, so no ranking).

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_replay_prefix.py [--workers 8]

Writes ``<out>/replay_prefix/runs.csv`` (one row per run and N), ``summary.csv`` (mean,
min, max per setting, condition and N), ``summary.md``, and
``<out>/figs/replay_prefix.{png,pdf}``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dynabs_exp1 import problem_of, settings_of, starting  # noqa: E402
from dynabs_exp1_coverage import _table  # noqa: E402
from dynabs_exp1_starts import dbn_target, kept_of  # noqa: E402
from dynabs_plots_style import BLUE, GREEN, ORANGE  # noqa: E402

from reprel.dynabs.loop import feed  # noqa: E402
from reprel.dynabs.model import to_dict  # noqa: E402
from reprel.dynabs.score import order  # noqa: E402
from reprel.logging.runlog import note, run_log  # noqa: E402

OUT = Path("results/dynabs/exp1")
LLM = OUT / "llm/llama3.3-70b"
PREFIXES = (0, 1_000, 2_000, 5_000, 10_000, 25_000, 50_000, 100_000)
PASSENGERS = (2, 3)
CONDITIONS = {"1b": ("1b (LLM start)", BLUE), "1d": ("1d (LLM start, removal)", ORANGE),
              "1g": ("1g (empty start)", GREEN)}  # fmt: skip
SEEDS = range(3000, 3010)
# Where N = 0 is drawn on the log axis (left edge).
ZERO_AT = 400
FIELDS = ("setting", "condition", "seed", "N", "needed", "present", "share",
          "missing_among_needed", "needed_all", "present_all", "missing_compared",
          "wrong", "spurious", "harmful", "harmful_key_changing", "harmless", "ties_seen",
          "ties_open", "best", "harmful_edges")  # fmt: skip


def run_folder(condition: str) -> Path:
    return OUT if condition == "1g" else LLM


def edges_of(parents: dict[str, list[str]], variables: set[str]) -> set[tuple[str, str]]:
    return {(p, t) for t, found in parents.items() for p in found if p in variables}


def grade(start: dict[str, list[str]], end_parents: dict[str, list[str]],
          key: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """One operator's DBN against its key (see the module text)."""
    variables = set(key["variables"])
    needed = {(p, dbn_target(t)) for t, found in key["true_parents"].items() for p in found
              if p in variables}  # fmt: skip
    # The needed edges that matter for the abstraction: into reward, termination, or a
    # variable the check's own DBN keeps. The others (into a variable that is not kept)
    # are never compared, so no rule adds them; they are counted apart (``present_all``).
    relevant = {(p, t) for p, t in needed if t in ("reward", "terminated")
                or t in kept_of(needed, variables)}  # fmt: skip
    begin, end = edges_of(start, variables), edges_of(end_parents, variables)
    kept = kept_of(end, variables)
    compared = {(p, t) for p, t in needed if t in ("reward", "terminated") or t in kept}
    extra = end - needed
    # A spurious or wrong edge is harmful when taking it away changes the kept set: the
    # variables it alone brings into the kept set are listed with it, each marked "(in
    # check)" when the check's own DBN keeps it too and "(constant in scope)" when the
    # check finds it constant wherever the operator's precondition holds (it then never
    # changes the learner's key: the kept set grows, the abstraction does not).
    truth = kept_of(needed, variables)
    constant = set(key.get("constant", ()))
    harmful_edges, key_changing = [], 0
    for parent, target in sorted(extra):
        alone = sorted(kept - kept_of(end - {(parent, target)}, variables))
        if alone:
            marked = [v + (" (in check)" if v in truth else "")
                      + (" (constant in scope)" if v in constant else "")
                      for v in alone]
            harmful_edges.append(f"{parent} -> {target} [adds {', '.join(marked)}]")
            key_changing += any(v not in constant for v in alone)
    return {"needed": len(relevant), "present": len(end & relevant),
            "missing_among_needed": len(relevant - end),
            "needed_all": len(needed), "present_all": len(end & needed),
            "missing_compared": len(compared - end), "wrong": len(extra - begin),
            "spurious": len(extra & begin), "harmful": len(harmful_edges),
            "harmless": len(extra) - len(harmful_edges),
            "harmful_key_changing": key_changing,
            "harmful_edges": harmful_edges}  # fmt: skip


def one_run(job: tuple[str, int, int]) -> list[dict[str, Any]]:
    """Every prefix of one run's round-0 log."""
    condition, passengers, seed = job
    name = f"{condition}_taxi_p{passengers}_{seed}"
    record = json.loads((run_folder(condition) / "runs" / f"{name}.json").read_text())
    keys = json.loads((OUT / "keys" / f"taxi_p{passengers}.json").read_text())["operators"]
    problem = problem_of("taxi", passengers, condition)
    settings = settings_of("taxi", condition)
    starts = starting(problem, "", condition, LLM, seed)
    logs = {op: _table(run_folder(condition) / "raw" / name / f"round_0_{op}")
            for op in problem.operators}  # fmt: skip
    rows = []
    for n in PREFIXES:
        total: dict[str, Any] = {"setting": f"taxi_p{passengers}", "condition": condition,
                                 "seed": seed, "N": n}  # fmt: skip
        best = {}
        for op in problem.operators:
            table, arrays = logs[op]
            chosen = arrays["scope"] & (arrays["step"] < n)
            fed = [feed(table, arrays, chosen, dbn, settings, round_index=0)
                   for dbn in starts[op]]  # fmt: skip
            # With no rows the loop has not ranked anything: round 0 trains candidate 0.
            index = 0 if n == 0 else order([f.score for f in fed])[0].index  # type: ignore[misc]
            best[op] = index
            if n == PREFIXES[-1]:
                stored = record["rounds"][0]["candidates"][op]
                if [c["after"] for c in stored] != [to_dict(f.dbn) for f in fed] or \
                        record["rounds"][0]["best"][op] != index:  # fmt: skip
                    raise ValueError(f"{name} {op}: the whole log does not give the stored DBNs")
            start = to_dict(starts[op][index])["parents"]
            graded = grade(start, to_dict(fed[index].dbn)["parents"], keys[op])
            # As the sweep counts them: a tie the update waited on, or one in the ledger.
            graded["ties_seen"] = len({(t.target, t.candidates) for t in
                                       (*fed[index].state.ties, *fed[index].open_ties)})
            graded["ties_open"] = len(fed[index].open_ties)
            for k, v in graded.items():
                if k == "harmful_edges":
                    total.setdefault(k, []).extend(f"{op}: {e}" for e in v)
                else:
                    total[k] = total.get(k, 0) + v
        total["share"] = total["present"] / total["needed"]
        total["best"] = " ".join(f"{op}:{i}" for op, i in best.items())
        rows.append(total)
    return rows


def summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean, min and max per setting, condition and N."""
    out = []
    measures = ("share", "present", "missing_among_needed", "missing_compared", "wrong",
                "spurious", "harmful", "harmful_key_changing", "harmless", "ties_seen",
                "ties_open")  # fmt: skip
    for p in PASSENGERS:
        for cond in CONDITIONS:
            for n in PREFIXES:
                mine = [r for r in rows if r["setting"] == f"taxi_p{p}" and r["condition"] ==
                        cond and r["N"] == n]  # fmt: skip
                entry: dict[str, Any] = {"setting": f"taxi_p{p}", "condition": cond, "N": n,
                                         "runs": len(mine), "needed": mine[0]["needed"]}
                for m in measures:
                    values = [r[m] for r in mine]
                    entry[f"{m}_mean"] = round(statistics.fmean(values), 4)
                    entry[f"{m}_min"], entry[f"{m}_max"] = min(values), max(values)
                out.append(entry)
    return out


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(summary: list[dict[str, Any]]) -> str:
    lines = [
        "# Replay of the update on prefixes of the round-0 logs (Taxi, 1b / 1d / 1g)",
        "",
        "Mean over 10 seeds (min-max). Edges between variables, summed over pickup and "
        "drop. Script `scripts/dynabs_exp1_replay_prefix.py`; per run in `runs.csv`.",
        "",
        "| setting | condition | N | needed present, share | missing among the 13 | "
        "missing compared | wrong | spurious | harmful / harmless (of wrong + spurious) | "
        "ties seen / left open |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in summary:
        def f(m: str, digits: int = 1, e: dict[str, Any] = e) -> str:
            return (f"{e[m + '_mean']:.{digits}f} ({e[m + '_min']:.{digits}f}-"
                    f"{e[m + '_max']:.{digits}f})")  # fmt: skip
        lines.append(
            f"| {e['setting']} | {e['condition']} | {e['N']:,} | {f('share', 2)} of "
            f"{e['needed']} | {f('missing_among_needed')} | {f('missing_compared')} | "
            f"{f('wrong')} | {f('spurious')} | "
            f"{e['harmful_mean']:.1f} / {e['harmless_mean']:.1f} | "
            f"{e['ties_seen_mean']:.1f} / {e['ties_open_mean']:.1f} |"
        )
    lines += ["", "This measures how much data the decision rule needs on a log collected by "
              "one learner; it is not a smaller budget (that is the sweep, section 3b)."]
    return "\n".join(lines) + "\n"


def figure(summary: list[dict[str, Any]], figs: Path) -> None:
    # For slides: 12 x 6.75 in, every text element at least 14 pt at that size.
    plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "legend.fontsize": 14})  # fmt: skip
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.75), dpi=100, sharex=True)
    xs = [ZERO_AT if n == 0 else n for n in PREFIXES]
    for row, p in enumerate(PASSENGERS):
        share_ax, extra_ax = axes[row]
        for cond, (label, colour) in CONDITIONS.items():
            mine = [e for e in summary if e["setting"] == f"taxi_p{p}" and e["condition"] == cond]
            share_ax.plot(xs, [e["share_mean"] for e in mine], "-o", color=colour,
                          linewidth=2.5, markersize=6, label=label)  # fmt: skip
            share_ax.fill_between(xs, [e["share_min"] for e in mine],
                                  [e["share_max"] for e in mine], color=colour, alpha=0.15,
                                  linewidth=0)  # fmt: skip
            extra_ax.plot(xs, [e["harmful_mean"] for e in mine], "-o", color=colour,
                          linewidth=2.5, markersize=6)  # fmt: skip
            extra_ax.plot(xs, [e["harmless_mean"] for e in mine], "--", color=colour,
                          linewidth=2.5)  # fmt: skip
        share_ax.set_ylim(-0.03, 1.03)
        share_ax.set_ylabel(f"{p} passengers\nneeded edges present")
        extra_ax.set_ylabel("spurious edges")
        for ax in (share_ax, extra_ax):
            ax.set_xscale("log")
            ax.set_xticks(xs, ["0", "1k", "2k", "5k", "10k", "25k", "50k", "100k"])
            ax.minorticks_off()
            ax.grid(True, alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("steps of the learner's trajectories (replayed)")
    axes[0][0].legend(loc="upper left", fontsize=14, frameon=True)
    axes[0][1].plot([], [], "-", color="black", label="enlarges kept set")
    axes[0][1].plot([], [], "--", color="black", label="kept set unchanged")
    axes[0][1].legend(loc="center right", fontsize=14, frameon=True)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = figs / f"replay_prefix.{suffix}"
        fig.savefig(path, dpi=100)
        note(f"wrote {path}")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--figure-only", action="store_true",
                        help="redraw the figure from the stored summary.csv, no replay")
    args = parser.parse_args(argv)
    folder = OUT / "replay_prefix"
    folder.mkdir(parents=True, exist_ok=True)
    if args.figure_only:
        with (folder / "summary.csv").open() as handle:
            text = ("setting", "condition")
            stored = [{k: v if k in text else float(v) for k, v in r.items()}
                      for r in csv.DictReader(handle)]  # fmt: skip
        with run_log("dynabs_exp1_replay_prefix", folder, argv):
            figure(stored, OUT / "figs")
        return 0
    with run_log("dynabs_exp1_replay_prefix", folder, argv):
        jobs = [(c, p, s) for p in PASSENGERS for c in CONDITIONS for s in SEEDS]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [r for found in pool.map(one_run, jobs) for r in found]
        write_csv(folder / "runs.csv", [{k: "; ".join(r[k]) if k == "harmful_edges" else r[k]
                                         for k in FIELDS} for r in rows])  # fmt: skip
        summary = summarise(rows)
        write_csv(folder / "summary.csv", summary)
        (folder / "summary.md").write_text(markdown(summary))
        note(f"wrote {folder}")
        figure(summary, OUT / "figs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
