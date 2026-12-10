# ruff: noqa: E501
"""`full_state` on vs off, trained at N = 10K-100K: data collected, edges, success.

Pairs every run of ``results/dynabs/fullstate_n/off/steps_<N>[_random_office]`` with the run of
the same setting, start, N and seed trained with ``full_state`` on (``fullstate_n/on/...``, or
at N = 100K the stored Table 2 protocol runs). Plan and predictions:
``plan/2026-12-10-fullstate-off-training.md``.

Per pair, round and operator (rounds both runs reached):
- ``identical``: the two logs have the same rows (ground state, action, reward, ending) in the
  same order;
- rows, distinct ground states (by ``ground_digest``), subtask runs (trajectories), training
  episodes of the round and the exploration epsilon at its end (domain schedule);
- ``jaccard``: shared distinct ground states / all distinct ground states of the two logs;
- ``js``: Jensen-Shannon divergence (base 2, 0 to 1) of the two visit distributions over ground
  states.
Per pair and operator: in-scope edges at the end, the edges only one mode has, phi.
Per pair: final-training success and return (last evaluation) and steps to success 0.9.

Usage: ``uv run python scripts/dynabs_fullstate_n.py``. Writes
``results/dynabs/fullstate_n/analysis/{data,edges,success}.csv`` and ``summary.md``.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_fullstate_compare import kept, scope_edges, setting_of

from reprel.agents.schedules import LinearSchedule
from reprel.data_driven.stored import load_rows

DYNABS = Path("results/dynabs")
ROOT = DYNABS / "fullstate_n"
OUT = ROOT / "analysis"
NS = (10_000, 25_000, 50_000, 100_000)
STARTS = ("1g+action", "1d", "1p")
SETTINGS = ("taxi_p2", "taxi_p3", "office", "office_random", "boxworld")
NAMES = {"1g+action": "Empty + action", "1d": "Ours", "1p": "PDDL"}
# Stored full_state-on runs at N = 100K (Table 2 protocol, offline warm start throughout).
STORED_100K = {"1d": DYNABS / "exp1/warm_c", "1g+action": DYNABS / "empty_action",
               "1p": DYNABS / "pddl_start"}  # fmt: skip


def folder(mode: str, n: int, setting: str, start: str) -> Path:
    random = setting == "office_random"
    if mode == "on" and n == 100_000:
        if random:
            return DYNABS / "office_random" if start != "1p" else ROOT / "on/steps_100000_random_office"
        return STORED_100K[start]
    return ROOT / mode / (f"steps_{n}" + ("_random_office" if random else ""))


def file_name(setting: str, start: str, seed: int) -> str:
    stem = "office" if setting == "office_random" else setting
    return f"{start}_{stem}_{seed}.json"


def round_log(run_dir: Path, name: str, r: int, op: str) -> dict[str, Any] | None:
    path = run_dir / "raw" / Path(name).stem / f"round_{r}_{op}"
    if not path.with_suffix(".npz").exists():
        return None
    _, arrays, extra = load_rows(path)
    ids = np.array(extra["ground_ids"], dtype=object)[arrays["ground"]]
    return {"ids": ids, "action": arrays["action"], "reward": arrays["reward"],
            "done": arrays["done"], "trajectory": arrays["trajectory"]}  # fmt: skip


def js(a: Counter, b: Counter) -> float:
    keys = list(set(a) | set(b))
    p = np.array([a[k] for k in keys], float)
    q = np.array([b[k] for k in keys], float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(x: np.ndarray) -> float:
        nz = x > 0
        return float(np.sum(x[nz] * np.log2(x[nz] / m[nz])))

    return (kl(p) + kl(q)) / 2


def episodes_and_eps(rnd: dict[str, Any], schedule_text: str | None) -> tuple[int | None, float | None]:
    ev = rnd.get("evaluations") or []
    episodes = ev[-1]["episodes"] if ev else None
    eps = None
    if episodes is not None and schedule_text and schedule_text.startswith("LinearSchedule"):
        args = dict(kv.split("=") for kv in schedule_text[len("LinearSchedule("):-1].split(", "))
        sched = LinearSchedule(float(args["start"]), float(args["end"]), int(args["episodes"]))
        eps = round(sched.value(episodes), 4)
    return episodes, eps


def one_pair(job: tuple[int, str, str, int]) -> tuple[list[dict], list[dict], list[dict]]:
    """Data, edge and success rows of one (N, setting, start, seed) pair; empty if a run is missing."""
    n, setting, start, seed = job
    data_rows: list[dict] = []
    edge_rows: list[dict] = []
    success_rows: list[dict] = []
    name = file_name(setting, start, seed)
    paths = {m: folder(m, n, setting, start) / "runs" / name for m in ("on", "off")}
    if not all(p.exists() for p in paths.values()):
        return data_rows, edge_rows, success_rows
    recs = {m: json.loads(p.read_text()) for m, p in paths.items()}
    assert setting_of(recs["on"]) == setting == setting_of(recs["off"]), name
    assert recs["on"]["settings"]["full_state"] and not recs["off"]["settings"]["full_state"], name
    key = {"N": n, "setting": setting, "start": start, "seed": seed}
    sched = recs["on"]["final_training"].get("schedule_text")
    for m in ("on", "off"):
        ft = recs[m]["final_training"]
        last = ft["evaluations"][-1] if ft.get("evaluations") else {}
        success_rows.append({**key, "mode": m, "rounds": len(recs[m]["rounds"]),
                             "final_success": ft.get("final_success"),
                             "final_return": ft.get("final_return"),
                             "last_success": last.get("success"),
                             "steps_to_success_0.9": ft.get("steps_to_success_0.9")})  # fmt: skip
    for op in recs["on"]["final"]:
        p_on = recs["on"]["final"][op]["dbn"]["parents"]
        p_off = recs["off"]["final"][op]["dbn"]["parents"]
        e_on, e_off = scope_edges(p_on), scope_edges(p_off)
        fmt = lambda es: "; ".join(f"{a} -> {b}" for a, b in sorted(es))  # noqa: E731
        edge_rows.append({**key, "operator": op, "edges_on": len(e_on), "edges_off": len(e_off),
                          "only_off": fmt(e_off - e_on), "only_on": fmt(e_on - e_off),
                          "phi_on": ", ".join(sorted(kept(p_on))), "phi_off": ", ".join(sorted(kept(p_off)))})  # fmt: skip
    shared = min(len(recs["on"]["rounds"]), len(recs["off"]["rounds"]))
    for r in range(shared):
        rnd = {m: recs[m]["rounds"][r] for m in ("on", "off")}
        for op in recs["on"]["final"]:
            logs = {m: round_log(paths[m].parent.parent, name, r, op) for m in ("on", "off")}
            if not all(logs.values()):
                continue
            a, b = logs["on"], logs["off"]
            same = len(a["ids"]) == len(b["ids"]) and all(
                np.array_equal(a[k], b[k]) for k in ("ids", "action", "reward", "done"))
            ca, cb = Counter(a["ids"].tolist()), Counter(b["ids"].tolist())
            ep_on, eps_on = episodes_and_eps(rnd["on"], sched)
            ep_off, eps_off = episodes_and_eps(rnd["off"], sched)
            data_rows.append({
                **key, "round": r, "operator": op, "identical": same,
                "rows_on": len(a["ids"]), "rows_off": len(b["ids"]),
                "distinct_on": len(ca), "distinct_off": len(cb),
                "runs_on": len(np.unique(a["trajectory"])), "runs_off": len(np.unique(b["trajectory"])),
                "episodes_on": ep_on, "episodes_off": ep_off, "eps_end_on": eps_on, "eps_end_off": eps_off,
                "jaccard": round(len(set(ca) & set(cb)) / len(set(ca) | set(cb)), 4),
                "js": round(js(ca, cb), 4),
            })  # fmt: skip
    return data_rows, edge_rows, success_rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, setting, start, seed) for n in NS for setting in SETTINGS for start in STARTS
            for seed in range(3000, 3010)]  # fmt: skip
    data_rows, edge_rows, success_rows = [], [], []
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "12"))) as pool:
        for d, e, su in pool.map(one_pair, jobs):
            data_rows += d
            edge_rows += e
            success_rows += su
    for fname, rows in (("data", data_rows), ("edges", edge_rows), ("success", success_rows)):
        if rows:
            with (OUT / f"{fname}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (OUT / "summary.md").write_text(summary(data_rows, edge_rows, success_rows))
    print((OUT / "summary.md").read_text())
    return 0


def summary(data: list[dict], edges: list[dict], success: list[dict]) -> str:
    pairs = len({(r["N"], r["setting"], r["start"], r["seed"]) for r in success})
    lines = ["# `full_state` on vs off, trained (N = 10K-100K)", "",
             f"Pairs with both runs finished: {pairs}. Script: `scripts/dynabs_fullstate_n.py`; plan and "
             "predictions: `plan/2026-12-10-fullstate-off-training.md`.", ""]  # fmt: skip
    # P1: round 0 identical.
    r0 = [r for r in data if r["round"] == 0]
    lines += ["## Data collected", "",
              f"Round 0 logs identical between modes: {sum(r['identical'] for r in r0)} of {len(r0)} (pair, operator).", ""]  # fmt: skip
    lines += ["Per setting, N and round (means over starts, seeds and operators; rounds both runs reached):", "",
              "| setting | N | round | (pair, op) | identical | rows on / off | distinct states on / off | jaccard | JS | episodes on / off | ε at end on / off |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    groups: dict[tuple, list] = defaultdict(list)
    for r in data:
        groups[(r["setting"], r["N"], r["round"])].append(r)
    mean = lambda rs, k: np.mean([x[k] for x in rs if x[k] is not None]) if any(x[k] is not None for x in rs) else float("nan")  # noqa: E731
    for (s, n, rd), rs in sorted(groups.items()):
        lines.append(f"| {s} | {n:,} | {rd} | {len(rs)} | {sum(x['identical'] for x in rs)} | {mean(rs,'rows_on'):.0f} / {mean(rs,'rows_off'):.0f} | "
                     f"{mean(rs,'distinct_on'):.0f} / {mean(rs,'distinct_off'):.0f} | {mean(rs,'jaccard'):.3f} | {mean(rs,'js'):.3f} | "
                     f"{mean(rs,'episodes_on'):.0f} / {mean(rs,'episodes_off'):.0f} | {mean(rs,'eps_end_on'):.3f} / {mean(rs,'eps_end_off'):.3f} |")
    # Edges.
    lines += ["", "## Edges at the end (in scope, no action edges; mean per run)", "",
              "| setting | start | operator | N | runs | edges on → off | runs where off has an edge on lacks |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    eg: dict[tuple, list] = defaultdict(list)
    for r in edges:
        eg[(r["setting"], r["start"], r["operator"], r["N"])].append(r)
    for (s, st, op, n), rs in sorted(eg.items()):
        lines.append(f"| {s} | {NAMES[st]} | {op} | {n:,} | {len(rs)} | {np.mean([x['edges_on'] for x in rs]):.1f} → {np.mean([x['edges_off'] for x in rs]):.1f} | {sum(bool(x['only_off']) for x in rs)} |")
    # Success.
    lines += ["", "## Final-training success (last evaluation, 20 episodes, so steps of 0.05): median over seeds [min–max]", "",
              "| setting | start | N | runs | success on | success off | median off − on | return on | return off |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    sg: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    for r in success:
        sg[(r["setting"], r["start"], r["N"])][r["mode"]].append(r)
    for (s, st, n), by in sorted(sg.items()):
        on, off = by["on"], by["off"]
        def med(rs: list[dict], k: str, d: int) -> tuple[float, str]:
            v = [x[k] for x in rs if x[k] is not None]
            return float(np.median(v)), f"{np.median(v):.{d}f} [{min(v):.{d}f}–{max(v):.{d}f}]"
        (so, so_t), (sf, sf_t) = med(on, "final_success", 2), med(off, "final_success", 2)
        lines.append(f"| {s} | {NAMES[st]} | {n:,} | {len(on)} | {so_t} | {sf_t} | {sf - so:+.2f} | "
                     f"{med(on, 'final_return', 1)[1]} | {med(off, 'final_return', 1)[1]} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
