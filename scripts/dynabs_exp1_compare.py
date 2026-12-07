"""Experiment 1: 1b and 1d (one LLM's folder) against 1g (the empty start), per setting.

Reads ``<llm>/runs``, ``<llm>/edges.json`` (1b, 1d) and ``<exp1>/runs``, ``<exp1>/edges.json``
(1g); run ``dynabs_exp1_edges.py`` on both folders first. Writes ``<llm>/compare.md``:

1. per setting and condition: edges added (wrong), removed (needed), spurious at the end
   and left from the start, missing at the end, rounds, final success, and the runs whose
   kept set differs from 1b's with the same seed;
2. 1d against 1b with the same seed (success before and after removal);
3. one row per run;
4. learning speed: mean success over the seeds at each evaluation, and the steps to first
   reach 0.9 of the run's final success, for round 0 (training on the starting DBN, the
   one place where the start can matter) and for the final training (from scratch on the
   final DBN).

Usage:
    uv run python scripts/dynabs_exp1_compare.py --llm results/dynabs/exp1/llm/llama3.3-70b
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from reprel.logging.runlog import run_log

SETTINGS = ("grabber", "switches", "taxi_p1", "taxi_p2", "taxi_p3")
CONDITIONS = ("1b", "1c", "1d", "1g")
SHARE = 0.9


def steps_to_share(curve: list[dict[str, Any]], share: float = SHARE) -> int | None:
    """Steps of the first evaluation with success at least ``share`` of the final success.

    ``None`` when the final success is 0 (nothing learned to time).
    """
    final = curve[-1]["success"]
    if final <= 0:
        return None
    return next(int(p["steps"]) for p in curve if p["success"] >= share * final)


def mean_curve(
    curves: list[list[dict[str, Any]]], every: int | None = None
) -> list[tuple[int, float]]:
    """Mean success per evaluation index over runs; steps named by the first run, rounded
    to ``every`` when given (evaluations fall a few steps after each multiple)."""
    points = []
    for i in range(min(len(c) for c in curves)):
        steps = int(curves[0][i]["steps"])
        if every:
            steps = round(steps / every) * every
        points.append((steps, statistics.fmean(c[i]["success"] for c in curves)))
    return points


def _spread(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{min(values):g} / {statistics.median(values):g} / {max(values):g}"


def _count(run: dict[str, Any], name: str) -> int:
    return sum(len(o[name]) for o in run["operators"].values())


def load(llm: Path, exp1: Path) -> tuple[dict[tuple[str, str, int], Any], ...]:
    """Edges per (condition, setting, seed), and the run records."""
    edges, records = {}, {}
    for folder, conditions in ((llm, ("1b", "1c", "1d")), (exp1, ("1g",))):
        for r in json.loads((folder / "edges.json").read_text()):
            if r["condition"] in conditions and not r["superseded"]:
                key = (r["condition"], r["setting"], r["seed"])
                edges[key] = r
                records[key] = json.loads((folder / "runs" / f"{r['run']}.json").read_text())
    return edges, records


def _kept(record: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    best = record["rounds"][-1]["best"]
    return {op: tuple(record["candidates"][op][i]["kept"]) for op, i in best.items()}


def tables(edges: dict[Any, Any], records: dict[Any, Any]) -> list[str]:
    """The four parts of the module text."""
    lines = ["# 1b and 1d against 1g (empty start)", "",
             "1b and 1d start from the LLM's DBNs (best of up to three), 1g from a DBN "
             "without edges; otherwise the same settings, seeds and evaluation interval. "
             "Success as min / median / max over the seeds. ⚑: includes Switches seeds "
             "3002, 3005, 3008, which start from 2 candidates in 1b and 1d.", "",
             "## 1. Per setting", "",
             "| setting | condition | runs | edges added | added wrong | removed | removed "
             "needed | spurious at end | spurious left from the start | missing at end | "
             "rounds | final success | runs whose kept set differs from 1b's |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for setting in SETTINGS:
        for condition in CONDITIONS:
            runs = sorted((k[2], v) for k, v in edges.items() if k[:2] == (condition, setting))
            if not runs:
                continue
            flag = " ⚑" if any(r["two_candidates"] for _, r in runs) else ""
            differ = sum(
                _kept(records[(condition, setting, s)]) != _kept(records[("1b", setting, s)])
                for s, _ in runs if ("1b", setting, s) in records
            )  # fmt: skip
            total = [_count(r, "added_correct") + _count(r, "added_wrong") for _, r in runs]
            lines.append(
                f"| {setting} | {condition}{flag} | {len(runs)} | {sum(total)} | "
                f"{sum(_count(r, 'added_wrong') for _, r in runs)} | "
                f"{sum(_count(r, 'removed') for _, r in runs)} | "
                f"{sum(_count(r, 'removed_needed') for _, r in runs)} | "
                f"{sum(_count(r, 'spurious_at_end') for _, r in runs)} | "
                f"{sum(_count(r, 'spurious_left_from_start') for _, r in runs)} | "
                f"{sum(_count(r, 'missing_left') for _, r in runs)} | "
                f"{sorted({r['rounds'] for _, r in runs})} | "
                f"{_spread([r['success'] for _, r in runs])} | "
                f"{'-' if condition == '1b' else differ} |"
            )
    lines += ["", "## 2. Success before (1b) and after removal (1d), same seed", "",
              "| setting | seeds | equal | higher in 1d | lower in 1d | mean 1b | mean 1d |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for setting in SETTINGS:
        pairs = [(edges[("1b", setting, s)]["success"], r["success"])
                 for (c, st, s), r in edges.items() if c == "1d" and st == setting
                 and ("1b", setting, s) in edges]  # fmt: skip
        if pairs:
            lines.append(
                f"| {setting} | {len(pairs)} | {sum(a == b for a, b in pairs)} | "
                f"{sum(b > a for a, b in pairs)} | {sum(b < a for a, b in pairs)} | "
                f"{statistics.fmean(a for a, _ in pairs):.3f} | "
                f"{statistics.fmean(b for _, b in pairs):.3f} |"
            )
    needed = [(r["run"], op, x) for r in edges.values() for op, o in r["operators"].items()
              for x in o["removed_needed"]]  # fmt: skip
    lines += ["", "Removed edges that the simulator check calls needed: "
              + ("; ".join(f"{run} {op} {x['edge']} (parent value combinations "
                           f"{x['coverage']}, varied {x['varied']})" for run, op, x in needed)
                 or "none") + "."]  # fmt: skip
    lines += ["", "## 3. Per run", "",
              "| setting | seed | condition | edges added | removed | rounds | missing at end | "
              "spurious at end | final success | kept at the end |",
              "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (condition, setting, seed), r in sorted(edges.items(), key=lambda x: (
            SETTINGS.index(x[0][1]), x[0][2], CONDITIONS.index(x[0][0]))):  # fmt: skip
        final_kept = _kept(records[(condition, setting, seed)])
        kept = "; ".join(f"{op}: {', '.join(v) or 'nothing'}" for op, v in final_kept.items())
        lines.append(
            f"| {setting} | {seed} | {condition}{' ⚑' if r['two_candidates'] else ''} | "
            f"{_count(r, 'added_correct') + _count(r, 'added_wrong')} | "
            f"{_count(r, 'removed')} | {r['rounds']} | {_count(r, 'missing_left')} | "
            f"{_count(r, 'spurious_at_end')} | {r['success']} | {kept} |"
        )
    lines += speed(records)
    return lines


def speed(records: dict[Any, Any]) -> list[str]:
    """Part 4: learning speed in round 0 and in the final training."""
    lines = ["", "## 4. Learning speed", "",
             "Steps to first reach 0.9 of the run's final success (min / median / max; "
             "\"none\": runs whose final success is 0). Round 0 trains on the starting "
             "DBN; the final training starts from scratch on the final DBN, so runs with "
             "the same kept set give the same curve there.", "",
             "| setting | condition | round 0: steps to 0.9 of final | round 0: final success | "
             "final training: steps to 0.9 of final | final training: final success |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    curves_out = ["", "Mean success over the seeds at each evaluation (nominal steps):", ""]
    for setting in SETTINGS:
        for condition in CONDITIONS:
            found = [r for (c, st, _), r in sorted(records.items()) if (c, st) ==
                     (condition, setting)]  # fmt: skip
            if not found:
                continue
            every = found[0].get("eval_every")
            first = [r["rounds"][0]["evaluations"] for r in found]
            final = [r["final_training"]["evaluations"] for r in found]
            cells = []
            for curves in (first, final):
                steps = [steps_to_share(c) for c in curves]
                cells.append(f"{_spread([s for s in steps if s is not None])} (none: "
                             f"{sum(s is None for s in steps)})")  # fmt: skip
                cells.append(_spread([c[-1]["success"] for c in curves]))
            lines.append(f"| {setting} | {condition} | " + " | ".join(cells) + " |")
            for name, curves in (("round 0", first), ("final training", final)):
                points = ", ".join(f"{s}: {m:.2f}" for s, m in mean_curve(curves, every))
                curves_out.append(f"- {setting}, {condition}, {name}: {points}")
    return lines + curves_out


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write ``compare.md``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--llm", required=True)
    parser.add_argument("--exp1", default="results/dynabs/exp1")
    args = parser.parse_args(argv)
    llm = Path(args.llm)
    with run_log("dynabs_exp1_compare", llm, sys.argv[1:] if argv is None else argv):
        edges, records = load(llm, Path(args.exp1))
        (llm / "compare.md").write_text("\n".join(tables(edges, records)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
