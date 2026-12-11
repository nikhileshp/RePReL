# ruff: noqa: E501
"""Report of the spread-replay baseline (``scripts/dynabs_spread_replay.py``) and the scoring of its predictions.

Per setting and N: runs reaching success >= 0.9 (out of 10) and steps to the first such evaluation,
median [min–max] over the runs that reached it, for Ours (LLM start 1d, PDDL start 1p; full_state
on, ``results/dynabs/fullstate_n/analysis/updates.csv``), the spread-replay D-FOCI and full-state
baselines, and (for reference) the growing-batch D-FOCI at the same N (``replay_control_n`` at 10K-50K,
``exp1/replay_control`` at 100K). Also each spread kind's cumulative Q-updates at T and the
within-1% flag. Box World D-FOCI is the faithful spec only, labelled "D-FOCI (RePReL)"; the
agent-at-as-position variant is left out.

Predictions (``plan/2026-12-10-boxworld-paper-check.md``, Part D), scored with the rules fixed there:
1. dfoci_spread rises gradually: in each (setting, N) cell, of the seeds that reach 0.9, at least
   9/10 of them have no rise >= 0.5 between consecutive evaluations.
2. Taxi: per seed, |steps to 0.9 (spread) - steps to 0.9 (growing batch)| <= 10K over seeds where both
   reach 0.9; held in a cell if >= 8/10 of those seeds.
3. Box World: D-FOCI (RePReL) spread beats full-state spread at each N (more seeds reach 0.9, or at
   equal counts a lower median).

Writes ``results/dynabs/spread_replay/analysis/{runs.csv,report.md}``.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_spread_replay_report.py
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from dynabs_fullstate_n_updates import counts, learners_of_segments, med

ROOT = Path("results/dynabs/spread_replay")
OUT = ROOT / "analysis"
UPDATES = Path("results/dynabs/fullstate_n/analysis/updates.csv")
BURST = Path("results/dynabs/replay_control_n")
SETTINGS = ("taxi_p2", "taxi_p3", "office", "boxworld")
LABEL = {"taxi_p2": "Taxi, 2 passengers", "taxi_p3": "Taxi, 3 passengers", "office": "Office World", "boxworld": "Box World"}
NS = (10_000, 25_000, 50_000, 100_000)
SEEDS = range(3000, 3010)


def dfoci_name(setting: str) -> str:
    return "D-FOCI (RePReL)" if setting == "boxworld" else "D-FOCI"


def spread_rows() -> list[dict[str, Any]]:
    out = []
    for n in NS:
        for f in sorted((ROOT / f"steps_{n}").glob("*.json")):
            r = json.loads(f.read_text())
            if r["kind"] == "dfoci_spread" and r["setting"] == "boxworld":
                continue  # agent-at-as-position variant: not run, never reported
            ev = r["evaluations"]
            first = next((e["steps"] for e in ev if e["success"] >= 0.9), None)
            u09 = None
            if first is not None:
                pts = [(o, o + p) for o, p in r["updates_trace"] if o <= first]
                u09 = round(first * r["rate"]) if not pts else pts[-1][1] + round((first - pts[-1][0]) * r["rate"])
            jumps = max((b["success"] - a["success"] for a, b in zip(ev, ev[1:], strict=False)), default=0.0)
            out.append({"method": "spread_" + r["abstraction"], "setting": r["setting"], "N": n, "seed": r["seed"],
                        "steps_09": first, "updates_09": u09, "steps_end": r["steps"], "updates_end": r["total_updates"],
                        "ours_updates": r["ours_updates"], "within_1pct": r["updates_within_1pct"],
                        "max_rise": round(jumps, 3), "final_success": r["final_success"]})
    return out


def other_rows() -> list[dict[str, Any]]:
    out = []
    for r in csv.DictReader(UPDATES.open()):
        num = lambda k, r=r: int(r[k]) if r[k] else None  # noqa: E731
        base = {"setting": r["setting"], "seed": int(r["seed"]), "steps_09": num("steps_09"),
                "updates_09": num("updates_09"), "steps_end": num("steps_end"), "updates_end": num("updates_end")}
        if r["setting"] not in SETTINGS:
            continue
        if r["kind"] == "loop" and r["mode"] == "on" and r["start"] in ("1d", "1p"):
            out.append({"method": "ours_" + r["start"], "N": int(r["N"]), **base})
        elif r["kind"] == "replay control" and r["start"] == "dfoci":
            out.append({"method": "burst_dfoci", "N": 100_000, **base})  # Box World: stored spec = RePReL rule
    for n in NS[:3]:
        for f in sorted((BURST / f"steps_{n}").glob("dfoci_*.json")):
            r = json.loads(f.read_text())
            if r["setting"] == "boxworld":
                continue  # replay_control_n Box World D-FOCI is the agent-at-as-position spec
            c = counts(learners_of_segments(r))
            out.append({"method": "burst_dfoci", "N": n, "setting": r["setting"], "seed": r["seed"], **c})
    return out


METHODS = (("ours_1d", "Ours (LLM start)"), ("ours_1p", "Ours (PDDL start)"), ("spread_dfoci", None),
           ("spread_none", "Full state, spread replay"), ("burst_dfoci", None))


def label(method: str, setting: str) -> str:
    fixed = dict(METHODS)[method]
    if fixed:
        return fixed
    tail = "spread replay" if method == "spread_dfoci" else "growing batch (reference)"
    return f"{dfoci_name(setting)}, {tail}"


def cell(data: list[dict], method: str, setting: str, n: int) -> list[dict]:
    return [d for d in data if (d["method"], d["setting"], d["N"]) == (method, setting, n)]


def table(data: list[dict]) -> list[str]:
    lines = []
    for s in SETTINGS:
        lines += [f"## {LABEL[s]}", "", "| N | method | reached 0.9 | steps to 0.9 (K) | Q-updates at T (M) | within 1% of Ours |",
                  "|---|---|---|---|---|---|"]
        for n in NS:
            for m, _ in METHODS:
                if m == "burst_dfoci" and s == "boxworld" and n < 100_000:
                    continue
                c = cell(data, m, s, n)
                if not c:
                    continue
                hit = [d["steps_09"] for d in c if d["steps_09"] is not None]
                flag = f"{sum(d['within_1pct'] for d in c)}/{len(c)}" if m.startswith("spread") else ""
                lines.append(f"| {n // 1000}K | {label(m, s)} | {len(hit)}/{len(c)} | {med(hit, 1e-3, 1)} | "
                             f"{med([d['updates_end'] for d in c], 1e-6, 2)} | {flag} |")
        lines.append("")
    return lines


def score(data: list[dict]) -> list[str]:
    lines = ["## Predictions", ""]
    # 1
    held, total, bad = 0, 0, []
    for s in SETTINGS:
        for n in NS:
            c = [d for d in cell(data, "spread_dfoci", s, n) if d["steps_09"] is not None]
            if not c:
                continue
            total += 1
            smooth = sum(d["max_rise"] < 0.5 for d in c)
            if smooth >= 0.9 * len(c):
                held += 1
            else:
                bad.append(f"{LABEL[s]} {n // 1000}K ({smooth}/{len(c)} smooth)")
    rises = [d["max_rise"] for d in data if d["method"] == "spread_dfoci"]
    lines.append(f"1. **{'Held' if held == total else 'Failed'}**: D-FOCI spread rises gradually in {held}/{total} cells "
                 f"(cells with at least one run reaching 0.9). Largest rise between consecutive evaluations, all D-FOCI spread runs: "
                 f"median {statistics.median(rises):.2f} [{min(rises):.2f}–{max(rises):.2f}]." + (f" Failed in: {'; '.join(bad)}." if bad else ""))
    # 2
    parts, ok_cells, n_cells = [], 0, 0
    for s in ("taxi_p2", "taxi_p3"):
        for n in NS:
            sp = {d["seed"]: d["steps_09"] for d in cell(data, "spread_dfoci", s, n)}
            bu = {d["seed"]: d["steps_09"] for d in cell(data, "burst_dfoci", s, n)}
            if not sp or not bu:
                continue
            both = [k for k in sp if sp[k] is not None and bu.get(k) is not None]
            if not both:
                parts.append(f"{LABEL[s]} {n // 1000}K: no seed where both reach 0.9 (spread {sum(v is not None for v in sp.values())}, growing batch {sum(v is not None for v in bu.values())})")
                n_cells += 1
                continue
            within = sum(abs(sp[k] - bu[k]) <= 10_000 for k in both)
            diff = statistics.median(sp[k] - bu[k] for k in both)
            n_cells += 1
            ok = within >= 0.8 * len(both)
            ok_cells += ok
            parts.append(f"{LABEL[s]} {n // 1000}K: {within}/{len(both)} within 10K, median spread − growing batch {diff / 1e3:+.1f}K {'(held)' if ok else '(failed)'}")
    lines.append(f"2. **{'Held' if ok_cells == n_cells else 'Failed'}** in {ok_cells}/{n_cells} Taxi cells. " + "; ".join(parts) + ".")
    # 3
    parts, ok_n = [], 0
    for n in NS:
        f = cell(data, "spread_dfoci", "boxworld", n)
        o = cell(data, "spread_none", "boxworld", n)
        if not f or not o:
            continue
        hf = [d["steps_09"] for d in f if d["steps_09"] is not None]
        ho = [d["steps_09"] for d in o if d["steps_09"] is not None]
        win = bool(len(hf) > len(ho) or (len(hf) == len(ho) and hf and statistics.median(hf) < statistics.median(ho)))
        ok_n += win
        parts.append(f"{n // 1000}K: RePReL {len(hf)}/10, full state {len(ho)}/10 {'(held)' if win else '(failed)'}")
    lines.append(f"3. **{'Held' if ok_n == len(parts) else 'Failed'}** (held at {ok_n}/{len(parts)} N). " + "; ".join(parts) + ".")
    return lines + [""]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    spread = spread_rows()
    data = spread + other_rows()
    with (OUT / "runs.csv").open("w", newline="") as fh:
        keys = sorted({k for d in data for k in d})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(data)
    head = ["# Spread replay against Ours, per setting and N", "",
            "Spread replay: one learner, never rebuilt, Ours' online steps T; after each online update, k replay "
            "updates drawn uniformly from its own buffer, so the cumulative Q-updates at T match the matching Ours run "
            "(LLM start, full_state on). Steps to 0.9: first evaluation with success ≥ 0.9, in thousands, median "
            "[min–max] over the runs that reached it. Q-updates at T: online plus replay, in millions. "
            "Growing batch: D-FOCI with Ours' segments and 10 sweeps over all stored transitions before each segment. "
            "Box World D-FOCI is the RePReL rule (agent-at as the simulator's sensor reading); its growing-batch "
            "reference exists only at 100K.", ""]
    (OUT / "report.md").write_text("\n".join(head + score(data) + table(data)) + "\n")
    print(f"{len(spread)} spread runs -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
