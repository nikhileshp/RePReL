# ruff: noqa: E501
"""Q-updates and refinement iterations of the full_state on/off runs and the baselines (read only).

Q-updates. Every environment step makes one Q-update (the learner's own; ``recorded_steps_total``
grows by exactly the online steps). Before each learner after the first, the offline warm start
(``reprel/dynabs/warm.py``) runs ``warm_sweeps`` (10) sweeps over every step recorded before it,
one update per recorded step per sweep: ``offline_sweeps * offline_steps`` updates, all made
before the learner's first online step. A loop run's learners are its rounds and then its final
training; a replay-control baseline's learners are its segments; a no-replay baseline is one
learner (updates = steps). Evaluations make no update. At an evaluation of learner k after x
online steps:
    environment steps = sum of the online steps of learners 1..k-1 + x
    Q-updates         = sum of (online + replay) of learners 1..k-1 + replay of learner k + x
"First 0.9" is the first evaluation (20 episodes) with success >= 0.9, not cut at any budget.

Iterations. One refinement per round (``iteration r`` = the DBN after round r-1's refinement),
staged as in the DBN viewer (``make_graphs.stages``): in-scope edges added (added + entered
scope) and removed (removed + left scope) by refinement, and in-scope edges changed by a
candidate switch (appeared + disappeared). Stop reason: the record's ``stop``.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_fullstate_n_updates.py

Writes ``results/dynabs/fullstate_n/analysis/{updates.csv,iterations.csv,updates.md}``.
"""

from __future__ import annotations

import collections
import csv
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from dynabs_fullstate_n import NAMES, NS, OUT, SETTINGS, STARTS, file_name, folder

ROOT = Path(".").resolve()
EXP1 = Path("results/dynabs/exp1")
_spec = importlib.util.spec_from_file_location("make_graphs", "results/dynabs/start_cost/dbn_graphs/make_graphs.py")
assert _spec and _spec.loader
mg = importlib.util.module_from_spec(_spec)
sys.modules["make_graphs"] = mg
_spec.loader.exec_module(mg)


def learners_of_loop(record: dict[str, Any]) -> list[tuple[int, int, list[dict]]]:
    """(online steps, replay updates, evaluations) of each learner: rounds, then the final training."""
    final = record.get("final_training_domain_schedule") or record["final_training"]
    assert final.get("schedule", "domain") == "domain", record["run"]
    out, before = [], 0
    for part in [*record["rounds"], final]:
        ws = part.get("warm_start") or {}
        replay = ws.get("offline_sweeps", 0) * ws.get("offline_steps", 0)
        total = ws.get("recorded_steps_total")
        online = total - before if total is not None else part["evaluations"][-1]["steps"]
        out.append((online, replay, part["evaluations"]))
        before += online
    return out


def learners_of_segments(record: dict[str, Any]) -> list[tuple[int, int, list[dict]]]:
    out, before = [], 0
    for seg in record["segments"]:
        ws = seg["warm_start"]
        online = ws["recorded_steps_total"] - before
        out.append((online, ws.get("offline_sweeps", 0) * ws.get("offline_steps", 0), seg["evaluations"]))
        before += online
    return out


def counts(learners: list[tuple[int, int, list[dict]]]) -> dict[str, Any]:
    """Steps and Q-updates at the first evaluation with success >= 0.9 and at the end."""
    steps = updates = 0
    first = None
    for online, replay, evals in learners:
        for e in evals:
            if first is None and e["success"] >= 0.9:
                first = (steps + e["steps"], updates + replay + e["steps"])
        steps += online
        updates += online + replay
    return {"steps_09": first[0] if first else None, "updates_09": first[1] if first else None,
            "steps_end": steps, "updates_end": updates,
            "replay_end": sum(r for _, r, _ in learners)}  # fmt: skip


def iterations(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Per refinement iteration: in-scope edges added, removed, and changed by a switch (all operators)."""
    per: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for op in record["final"]:
        it = 0
        for st in mg.stages(record, op):
            d = st["diff"]
            if st["kind"] == "switch":
                per[it + 1]["switch"] += len(d["sw_in"]) + len(d["sw_out"]) + len(d["entered"]) + len(d["left"])
            elif st["kind"] == "refine":
                it += 1
                per[it]["added"] += len(d["added"]) + len(d["entered"])
                per[it]["removed"] += len(d["removed"]) + len(d["left"])
    return [{"iteration": i, "added": c["added"], "removed": c["removed"], "switch": c["switch"]}
            for i, c in sorted(per.items())]  # fmt: skip


def med(vals: list[float], scale: float = 1.0, digits: int = 0) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    f = lambda v: f"{v * scale:,.{digits}f}"  # noqa: E731
    return f"{f(statistics.median(vals))} [{f(min(vals))}–{f(max(vals))}]"


def main() -> int:
    rows, its, settings_seen = [], [], collections.Counter()
    for mode in ("on", "off"):
        for n in NS:
            for setting in SETTINGS:
                for start in STARTS:
                    for seed in range(3000, 3010):
                        path = folder(mode, n, setting, start) / "runs" / file_name(setting, start, seed)
                        if not path.exists():
                            continue
                        r = json.loads(path.read_text())
                        s = r["settings"]
                        settings_seen[(setting, mode, n, s["patience"], s["round_limit"], s.get("round0"))] += 1
                        key = {"kind": "loop", "mode": mode, "N": n, "setting": setting, "start": start, "seed": seed}
                        rows.append({**key, **counts(learners_of_loop(r)), "iterations": len(r["rounds"]), "stop": {"round_limit": "iteration_limit"}.get(r.get("stop"), r.get("stop"))})
                        its += [{**key, **x} for x in iterations(r)]
    for kind, sub, learners in (("replay control", "replay_control", learners_of_segments),
                                ("no replay", "matched_budget", None)):
        for p in sorted((EXP1 / sub).glob("*.json")):
            r = json.loads(p.read_text())
            if "evaluations" not in r or r["setting"] not in SETTINGS:
                continue
            ls = learners(r) if learners else [(r["evaluations"][-1]["steps"], 0, r["evaluations"])]
            rows.append({"kind": kind, "mode": "", "N": "", "setting": r["setting"], "start": r["abstraction"],
                         "seed": r["seed"], **counts(ls), "iterations": "", "stop": ""})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("updates", rows), ("iterations", its)):
        with (OUT / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (OUT / "updates.md").write_text(report(rows, its, settings_seen))
    print((OUT / "updates.md").read_text())
    return 0


BASE = {"none": "Full state", "dfoci": "D-FOCI", "llm": "LLM only"}


def report(rows: list[dict], its: list[dict], seen: collections.Counter) -> str:
    L = ["# Q-updates, steps to first 0.9 and refinement iterations (stored runs only)", "",
         "Script: `scripts/dynabs_fullstate_n_updates.py` (its docstring defines every count). Median [min–max] over seeds; "
         "steps to 0.9 and Q-updates to 0.9 over the runs that reached 0.9 (k/n).", "",
         "## Stopping rule in fullstate_n", "",
         "| setting | mode | N | patience | iteration limit | first-iteration candidate rule | runs |", "|---|---|---|---|---|---|---|"]
    for (setting, mode, n, pat, lim, r0), k in sorted(seen.items()):
        L.append(f"| {setting} | {mode} | {n:,} | {pat} | {lim} | {r0} | {k} |")
    for setting in SETTINGS:
        L += ["", f"## {setting}", "",
              "| curve | mode | N | runs | steps to 0.9 (K) | Q-updates to 0.9 (K) | Q-updates at the end (K) | of which replay (K) | env steps at the end (K) |",
              "|---|---|---|---|---|---|---|---|---|"]
        groups: dict[tuple, list[dict]] = collections.defaultdict(list)
        for r in rows:
            if r["setting"] == setting:
                groups[(r["kind"], r["start"], r["mode"], r["N"])].append(r)
        order = sorted(groups, key=lambda g: (g[0] != "loop", g[0], STARTS.index(g[1]) if g[1] in STARTS else 9,
                                              g[1], g[3] or 0, g[2]))  # fmt: skip
        for g in order:
            rs = groups[g]
            reach = [r for r in rs if r["steps_09"] is not None]
            name = NAMES.get(g[1]) if g[0] == "loop" else f"{BASE.get(g[1], g[1])}, {g[0]}"
            L.append(f"| {name} | {g[2] or '—'} | {f'{g[3]:,}' if g[3] else '—'} | {len(rs)} | "
                     f"{med([r['steps_09'] for r in reach], 1e-3)} ({len(reach)}/{len(rs)}) | {med([r['updates_09'] for r in reach], 1e-3)} | "
                     f"{med([r['updates_end'] for r in rs], 1e-3)} | {med([r['replay_end'] for r in rs], 1e-3)} | {med([r['steps_end'] for r in rs], 1e-3)} |")
    L += ["", "## Refinement iterations (fullstate_n)", "",
          "In-scope edges over both operators. Totals per run; iteration 1 and 2 = the first two refinements.", "",
          "| setting | start | N | mode | iterations | added (total) | removed (total) | changed by switch (total) | it. 1: added / removed / switch | it. 2: added / removed / switch | stop reasons |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    by_run: dict[tuple, list[dict]] = collections.defaultdict(list)
    for x in its:
        by_run[(x["setting"], x["start"], x["N"], x["mode"], x["seed"])].append(x)
    loops = [r for r in rows if r["kind"] == "loop"]
    for setting in SETTINGS:
        for start in STARTS:
            for n in NS:
                for mode in ("on", "off"):
                    rs = [r for r in loops if (r["setting"], r["start"], r["N"], r["mode"]) == (setting, start, n, mode)]
                    if not rs:
                        continue
                    runs = [by_run[(setting, start, n, mode, r["seed"])] for r in rs]
                    tot = lambda k, runs=runs: [sum(x[k] for x in xs) for xs in runs]  # noqa: E731
                    def at(i: int, runs: list = runs) -> str:
                        got = [xs[i] for xs in runs if len(xs) > i]
                        if not got:
                            return "—"
                        return " / ".join(med([x[k] for x in got]) for k in ("added", "removed", "switch")) + ("" if len(got) == len(runs) else f" ({len(got)})")
                    stops = collections.Counter(r["stop"] for r in rs)
                    L.append(f"| {setting} | {NAMES[start]} | {n:,} | {mode} | {med([r['iterations'] for r in rs])} | {med(tot('added'))} | "
                             f"{med(tot('removed'))} | {med(tot('switch'))} | {at(0)} | {at(1)} | {', '.join(f'{k} {v}' for k, v in stops.most_common())} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
