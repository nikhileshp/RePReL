# ruff: noqa: E501
"""Report of the per-step replay pilot (Taxi 2p, N = 25K, seeds 3000-3002, k in {4, 16, 64}).

Ours: LLM start, ``step_replay = k``, global epsilon schedule, evaluated every 1,000 steps
(``results/dynabs/online_pilot/k<k>/ours``). D-FOCI: spread replay with fixed k, the old Ours
run's online steps (``.../k<k>/spread``). Per run: steps to the first evaluation with success
>= 0.9 (curves chained over the iterations and the final training), wall time, updates by kind;
for Ours, the steps where phi changed and the variables added or removed, and every rise of
success >= 0.3 between consecutive evaluations classified as
(a) the first evaluation of a learner whose phi differs from the previous learner's,
(b) the first evaluation of a learner with the same phi (a rebuild only),
(c) inside a learner.
Recommendation: the smallest k whose D-FOCI median steps to 0.9 is within 10% of the best k's.

Writes ``results/dynabs/online_pilot/analysis/{runs.csv,report.md}``.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_online_pilot_report.py
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

from dynabs_epsilon_replay import rebuild
from dynabs_exp1 import problem_of

ROOT = Path("results/dynabs/online_pilot")
OUT = ROOT / "analysis"
KS = (4, 16, 64)
SEEDS = (3000, 3001, 3002)
JUMP = 0.3
UPDATES = Path("results/dynabs/fullstate_n/analysis/updates.csv")


def walls() -> dict[tuple[str, int, int], int]:
    out = {}
    for line in (ROOT / "stdout.txt").read_text().splitlines():
        m = re.search(r"exit (\d+) wall (\d+)s :: (\w+) k=(\d+) seed=(\d+)", line)
        if m and m.group(1) == "0":
            out[(m.group(3), int(m.group(4)), int(m.group(5)))] = int(m.group(2))
    return out


def phi_of(nodes: dict[str, Any], dbns: dict[str, Any]) -> dict[str, frozenset[str]]:
    return {op: frozenset(rebuild(nodes[op], dbn).kept()) for op, dbn in dbns.items()}


def ours_row(k: int, seed: int, wall: int | None) -> dict[str, Any] | None:
    path = ROOT / f"k{k}" / "ours" / "runs" / f"1d_taxi_p2_{seed}.json"
    if not path.exists():
        found = list((ROOT / f"k{k}" / "ours" / "runs").glob(f"*{seed}*.json"))
        if not found:
            return None
        path = found[0]
    r = json.loads(path.read_text())
    nodes = problem_of("taxi", 2, "1d").node_sets()
    learners = [(f"iteration {i}", x["evaluations"], phi_of(nodes, x["trained_on"])) for i, x in enumerate(r["rounds"])]
    learners.append(("final", r["final_training"]["evaluations"], phi_of(nodes, {op: f["dbn"] for op, f in r["final"].items()})))
    curve: list[tuple[int, float, str]] = []  # (chained steps, success, kind of the step into it)
    changes: list[str] = []
    offset, prev_phi = 0, None
    for name, evals, phi in learners:
        changed = prev_phi is not None and phi != prev_phi
        if changed:
            diffs = []
            for op in phi:
                add, rem = sorted(phi[op] - prev_phi[op]), sorted(prev_phi[op] - phi[op])
                if add or rem:
                    diffs.append(f"{op}: " + ", ".join([f"+{v}" for v in add] + [f"−{v}" for v in rem]))
            changes.append(f"{offset / 1e3:.0f}K ({name}): " + "; ".join(diffs))
        for i, e in enumerate(evals):
            kind = "c" if i > 0 else ("a" if changed else "b")
            curve.append((offset + e["steps"], e["success"], kind if prev_phi is not None or i > 0 else "c"))
        offset += evals[-1]["steps"]
        prev_phi = phi
    jumps = {"a": 0, "b": 0, "c": 0}
    for (_, s0, _), (_, s1, kind) in zip(curve, curve[1:], strict=False):
        if s1 - s0 >= JUMP:
            jumps[kind] += 1
    first = next((st for st, s, _ in curve if s >= 0.9), None)
    tot = r["final_training"]["warm_start"]["updates_total"]
    return {"kind": "Ours (LLM start)", "k": k, "seed": seed, "steps_09": first, "steps_end": offset,
            "iterations": len(r["rounds"]), "stop": r["stop"], "online": tot["online"],
            "step_replay": tot["step_replay"], "rebuild": tot["rebuild"], "wall_s": wall,
            "jumps_a": jumps["a"], "jumps_b": jumps["b"], "jumps_c": jumps["c"],
            "phi_changes": " | ".join(changes) or "none",
            "final_phi": "; ".join(f"{op}: {', '.join(sorted(v))}" for op, v in sorted(learners[-1][2].items()))}


def spread_row(k: int, seed: int, wall: int | None) -> dict[str, Any] | None:
    path = ROOT / f"k{k}" / "spread" / "steps_25000" / f"dfoci_spread_taxi_p2_{seed}.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    ev = r["evaluations"]
    first = next((e["steps"] for e in ev if e["success"] >= 0.9), None)
    jumps = sum(b["success"] - a["success"] >= JUMP for a, b in zip(ev, ev[1:], strict=False))
    return {"kind": "D-FOCI, spread", "k": k, "seed": seed, "steps_09": first, "steps_end": r["steps"],
            "iterations": None, "stop": None, "online": r["online_updates"], "step_replay": r["replay_updates"],
            "rebuild": 0, "wall_s": wall, "jumps_a": 0, "jumps_b": 0, "jumps_c": jumps, "phi_changes": "", "final_phi": ""}


def med(v: list[float], scale: float = 1e-3, digits: int = 1) -> str:
    v = [x for x in v if x is not None]
    return f"{statistics.median(v) * scale:,.{digits}f} [{min(v) * scale:,.{digits}f}–{max(v) * scale:,.{digits}f}]" if v else "—"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    w = walls()
    rows = [x for k in KS for s in SEEDS
            for x in (ours_row(k, s, w.get(("ours", k, s))), spread_row(k, s, w.get(("dfoci", k, s)))) if x]  # fmt: skip
    with (OUT / "runs.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    old = {int(r["seed"]): r["steps_09"] for r in csv.DictReader(UPDATES.open())
           if (r["kind"], r["mode"], r["N"], r["setting"], r["start"]) == ("loop", "on", "25000", "taxi_p2", "1d")}  # fmt: skip
    lines = ["# Per-step replay pilot: Taxi 2p, N = 25K, seeds 3000–3002", "",
             "Evaluations every 1,000 steps (20 episodes). Steps to 0.9 chained over iterations and the final training, "
             "in thousands; median [min–max]. Old Ours (burst replay, LLM start, same seeds) steps to 0.9: "
             + ", ".join(f"{s}: {int(old[s]) / 1e3:.1f}K" if old.get(s) else f"{s}: —" for s in SEEDS) + ".", "",
             "| kind | k | reached | steps to 0.9 (K) | wall (s) | online (K) | per-step replay (M) | rebuild (M) | iterations | jumps ≥ 0.3 a / b / c |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for kind in ("Ours (LLM start)", "D-FOCI, spread"):
        for k in KS:
            c = [r for r in rows if (r["kind"], r["k"]) == (kind, k)]
            if not c:
                continue
            hit = [r["steps_09"] for r in c if r["steps_09"] is not None]
            its = ", ".join(str(r["iterations"]) for r in c) if kind.startswith("Ours") else "—"
            j = [sum(r[f"jumps_{x}"] for r in c) for x in "abc"]
            lines.append(f"| {kind} | {k} | {len(hit)}/{len(c)} | {med(hit)} | {med([r['wall_s'] for r in c], 1, 0)} | "
                         f"{med([r['online'] for r in c])} | {med([r['step_replay'] for r in c], 1e-6, 2)} | "
                         f"{med([r['rebuild'] for r in c], 1e-6, 2)} | {its} | {j[0]} / {j[1]} / {j[2]} |")
    lines += ["", "## Per run", "", "| kind | k | seed | steps to 0.9 (K) | wall (s) | stop | phi changes (step: operator: ±variables) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        s09 = f"{r['steps_09'] / 1e3:.1f}" if r["steps_09"] is not None else "—"
        lines.append(f"| {r['kind']} | {r['k']} | {r['seed']} | {s09} | {r['wall_s']} | {r['stop'] or ''} | {r['phi_changes']} |")
    best = {k: statistics.median(h) for k in KS
            if (h := [r["steps_09"] for r in rows if r["kind"] == "D-FOCI, spread" and r["k"] == k and r["steps_09"] is not None])}  # fmt: skip
    if best:
        top = min(best.values())
        pick = min(k for k, v in best.items() if v <= 1.1 * top)
        lines += ["", f"**Recommended k = {pick}**: the smallest k whose D-FOCI median steps to 0.9 "
                      f"({best[pick] / 1e3:.1f}K) is within 10% of the best ({top / 1e3:.1f}K). "
                      "Medians by k: " + ", ".join(f"k={k}: {v / 1e3:.1f}K" for k, v in sorted(best.items())) + "."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} runs -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
