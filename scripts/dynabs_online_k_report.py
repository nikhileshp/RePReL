# ruff: noqa: E501
"""Report of the per-step replay main batch (plan/2026-12-10-online-replay-k.md), any part of it.

Per setting x N, over the runs on disk: runs reaching success 0.9 (out of those finished),
median [min-max] environment steps to the first evaluation >= 0.9 (Ours: iterations and final
training chained), Q-updates at the end by type (Ours: online / per-step replay / rebuild;
spread: online / replay), Ours' iterations and stop reasons, and whether Ours' final phi equals
the old burst run's (``results/dynabs/fullstate_n``, full_state on; 100K: the stored runs).
The old burst run's steps to 0.9 are shown beside Ours.

Writes ``<root>/analysis/{runs.csv,report.md}``.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_online_k_report.py [--k 64] [--n 25000 ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from dynabs_epsilon_replay import rebuild
from dynabs_exp1 import problem_of
from dynabs_fullstate_n import file_name, folder

SETTINGS = ("taxi_p2", "taxi_p3", "office", "boxworld")
LABEL = {"taxi_p2": "Taxi 2p", "taxi_p3": "Taxi 3p", "office": "Office", "boxworld": "Box World"}
SEEDS = range(3000, 3010)
# Prompt version of a stored generation folder (plan/2026-12-10-online-k64-prompts.md).
PROMPT = {"llama3.3-70b": "v1", "llama3.3-70b-rewardparent": "reward-parent", "llama3.3-70b-v2": "v2"}


def prompt_of(record: dict[str, Any]) -> str:
    return PROMPT.get(Path(record.get("starts_dir") or "").name, "?")


def chained(record: dict[str, Any]) -> list[tuple[float, float]]:
    """[steps, success] over the iterations and then the final training."""
    pts, steps = [], 0.0
    for lr in [*record["rounds"], record["final_training"]]:
        pts += [(steps + e["steps"], e["success"]) for e in lr["evaluations"]]
        steps += lr["evaluations"][-1]["steps"]
    return pts


def first9(pts: list[tuple[float, float]]) -> float | None:
    return next((s for s, v in pts if v >= 0.9), None)


def phi(record: dict[str, Any], nodes: Any) -> dict[str, list[str]]:
    return {op: sorted(rebuild(nodes[op], f["dbn"]).kept()) for op, f in record["final"].items()}


def setting_args(setting: str) -> tuple[str, int]:
    return ("taxi", int(setting[-1])) if setting.startswith("taxi") else (setting, 1)


def collect(root: Path, ns: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        dom, p = setting_args(setting)
        nodes = problem_of(dom, p, "1d").node_sets()
        for n in ns:
            for seed in SEEDS:
                for kind, sub, start in (("ours_llm", "", "1d"), ("ours_pddl", "", "1p"), ("pddl_frozen", "pddl_frozen/", "1p")):
                    path = root / f"{sub}steps_{n}" / "runs" / file_name(setting, start, seed)
                    if not path.exists():
                        continue
                    r = json.loads(path.read_text())
                    u = r["final_training"]["warm_start"]["updates_total"]
                    row = {"setting": setting, "N": n, "seed": seed, "kind": kind, "s09": first9(chained(r)),
                           "online": u["online"], "replay": u["step_replay"], "rebuild": u["rebuild"],
                           "iterations": len(r["rounds"]), "stop": r["stop"], "old_s09": None, "same_phi": None,
                           "prompt": prompt_of(r) if kind == "ours_llm" else ""}
                    old = folder("on", n, setting, start) / "runs" / file_name(setting, start, seed)
                    if kind != "pddl_frozen" and old.exists():
                        o = json.loads(old.read_text())
                        row["old_s09"] = first9(chained(o))
                        row["same_phi"] = phi(r, nodes) == phi(o, nodes)
                    rows.append(row)
                for ab in ("dfoci", "none"):
                    path = root / "spread" / f"steps_{n}" / f"{ab}_spread_{setting}_{seed}.json"
                    if not path.exists():
                        found = list((root / "spread" / f"steps_{n}").glob(f"{ab}*_{setting}_{seed}.json"))
                        if not found:
                            continue
                        path = found[0]
                    r = json.loads(path.read_text())
                    rows.append({"setting": setting, "N": n, "seed": seed, "kind": f"{ab}_spread",
                                 "s09": first9([(e["steps"], e["success"]) for e in r["evaluations"]]),
                                 "online": r["online_updates"], "replay": r["replay_updates"], "rebuild": 0,
                                 "iterations": "", "stop": "", "old_s09": None, "same_phi": None, "prompt": ""})
    return rows


def mm(v: list[float], f: Any = lambda x: f"{x / 1000:.1f}K") -> str:
    v = [x for x in v if x is not None]
    return f"{f(statistics.median(v))} [{f(min(v))}–{f(max(v))}]" if v else "—"


KINDS = (("ours_llm", "Ours, LLM start"), ("ours_pddl", "Ours (PDDL)"), ("pddl_frozen", "PDDL, refinement off"),
         ("dfoci_spread", "D-FOCI spread k=64"), ("none_spread", "Full state spread k=64"))


def report(rows: list[dict[str, Any]], k: int) -> str:
    L = [f"# Per-step replay main batch (k = {k}): runs finished so far", "",
         "Steps to 0.9: first evaluation with success >= 0.9 (Ours: iterations and final training chained), median "
         "[min–max] over the runs that reached it. Updates: totals at the end of the run, median over runs (M = million). "
         "Old burst: the same seed's growing-batch run (full_state on). Script: `scripts/dynabs_online_k_report.py`.", ""]
    for setting in SETTINGS:
        for n in sorted({r["N"] for r in rows}):
            cell = [r for r in rows if (r["setting"], r["N"]) == (setting, n)]
            if not cell:
                continue
            L += [f"## {LABEL[setting]}, N = {n // 1000}K", "",
                  "| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for kind, name in KINDS:
                c = [r for r in cell if r["kind"] == kind]
                if not c:
                    continue
                hit = [r["s09"] for r in c if r["s09"] is not None]
                old = [r["old_s09"] for r in c if r["old_s09"] is not None]
                med = lambda key, c=c: statistics.median(r[key] for r in c) / 1e6  # noqa: E731
                upd = f"{med('online'):.2f}M / {med('replay'):.1f}M / {med('rebuild'):.2f}M"
                its = mm([r["iterations"] for r in c], lambda x: f"{x:g}") if kind.startswith(("ours", "pddl")) else "—"
                stop = ", ".join(f"{s} {v}" for s, v in Counter(r["stop"] for r in c).items()) if kind.startswith(("ours", "pddl")) else "—"
                same = [r["same_phi"] for r in c if r["same_phi"] is not None]
                prompts = sorted({r["prompt"] for r in c if r["prompt"]})
                label = f"{name} ({', '.join(prompts)})" if prompts else name
                L.append(f"| {label} | {len(c)} | {len(hit)}/{len(c)} | {mm(hit)} | "
                         f"{(str(len(old)) + '/' + str(len(c)) + ' · ' + mm(old)) if kind.startswith('ours') else '—'} | {upd} | {its} | {stop} | "
                         f"{(str(sum(same)) + '/' + str(len(same))) if same else '—'} |")
            L.append("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--n", type=int, nargs="*", default=[10_000, 25_000, 50_000, 100_000])
    args = parser.parse_args(argv)
    root = Path(f"results/dynabs/online_k{args.k}")
    rows = collect(root, args.n)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "report.md").write_text(report(rows, args.k))
    print(f"{len(rows)} runs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
