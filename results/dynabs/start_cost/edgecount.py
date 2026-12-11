"""In-scope edge counts of refinement, per domain and start (stored runs only).

Run from the repository root: ``uv run python results/dynabs/start_cost/edgecount.py``.
Writes ``edgecount.md`` and ``edgecount_runs.csv`` next to this file.

Scope. For one operator's DBN, the variables in scope are R_o (``reward``), beta_o
(``terminated``) and every ancestor of R_o or beta_o in that DBN: the parents of R_o or beta_o,
then the parents of each of those, until a fixpoint (current-step parents, so a parent p of
child c means p_t -> c_t+1, and p_t+1 then has its own parents). An edge (parent -> child) is in
scope when its child is in scope. phi_o is the in-scope state variables as ``DBN.kept()``
returns them (``action`` and static variables dropped).

Steps. Each round r trains on one DBN (``trained_on``), the DBN of candidate t. Refinement then
turns every candidate's ``before`` DBN into its ``after`` DBN, and the next round trains on the
``after`` of candidate ``best``. The final DBN is the ``after`` of the last round's ``best``.
A round is split into
  switch:  trained_on[r]           -> candidates[r][best].before   (only when best != t)
  refine:  candidates[r][best].before -> candidates[r][best].after
For one step A -> B with in-scope edge sets I_A, I_B and edge sets E_A, E_B:
  (2) added        e in I_B - I_A, e not in E_A, refine step
  (3) entered      e in I_B - I_A, e in E_A (the child became an ancestor)
  (4) removed      e in I_A - I_B, e not in E_B, refine step
  (5) left scope   e in I_A - I_B, e in E_B (the child stopped being an ancestor)
  (6) switch       e in I_B - I_A with e not in E_A (+), or e in I_A - I_B with e not in E_B (-),
                   switch step
Identity per run: (1) + (2) + (3) - (4) - (5) + net (6) = (7).
"""

from __future__ import annotations

import csv
import glob
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from dynabs_start_cost import kept_of  # noqa: E402

OUT = Path(__file__).resolve().parent
SOURCES = {
    "1d": ROOT / "results/dynabs/exp1/warm_c",
    "1b": ROOT / "results/dynabs/exp1/warm_c",
    "1g": ROOT / "results/dynabs/exp1/warm_c",
    "1g+action": ROOT / "results/dynabs/empty_action",
    "1p": ROOT / "results/dynabs/pddl_start",
}
NAMES = {"1d": "Ours (LLM)", "1b": "Add-only", "1g": "Empty", "1g+action": "Empty + action",
         "1p": "PDDL"}
STARTS = ("1d", "1b", "1g", "1g+action", "1p")
SETTINGS = ("taxi_p1", "taxi_p2", "taxi_p3", "office", "boxworld")
LABELS = {"taxi_p1": "Taxi, 1 passenger", "taxi_p2": "Taxi, 2 passengers",
          "taxi_p3": "Taxi, 3 passengers", "office": "Office", "boxworld": "Box World"}
TARGETS = ("reward", "terminated")
COLS = ("start", "added", "entered", "removed", "left", "switch_in", "switch_out", "end")

Edge = tuple[str, str, str]  # (operator, child, parent)


def in_scope(op: str, parents: dict[str, list[str]]) -> set[Edge]:
    """In-scope edges of one operator's DBN."""
    scope = set(TARGETS)
    frontier = set(TARGETS)
    while frontier:
        nxt = {p for c in frontier for p in parents.get(c, [])} - scope
        scope |= nxt
        frontier = nxt
    return {(op, c, p) for c in scope for p in parents.get(c, [])}


def all_edges(op: str, parents: dict[str, list[str]]) -> set[Edge]:
    return {(op, c, p) for c, ps in parents.items() for p in ps}


def step(a: dict[str, Any], b: dict[str, Any], op: str, kind: str, n: Counter[str]) -> None:
    """Classify the in-scope changes of one operator's step a -> b into ``n``."""
    ia, ib = in_scope(op, a["parents"]), in_scope(op, b["parents"])
    ea, eb = all_edges(op, a["parents"]), all_edges(op, b["parents"])
    for e in ib - ia:
        if e in ea:
            n["entered"] += 1
        else:
            n["added" if kind == "refine" else "switch_in"] += 1
    for e in ia - ib:
        if e in eb:
            n["left"] += 1
        else:
            n["removed" if kind == "refine" else "switch_out"] += 1


def one(path: str, problems: list[str]) -> dict[str, Any]:
    r = json.load(open(path))
    name = Path(path).stem
    n: Counter[str] = Counter()
    rounds = r["rounds"]
    final = {op: v["dbn"] for op, v in r["final"].items()}
    for op in final:
        n["start"] += len(in_scope(op, rounds[0]["trained_on"][op]["parents"]))
        n["end"] += len(in_scope(op, final[op]["parents"]))
        frozen = not any(rd.get("candidates", {}).get(op) for rd in rounds)  # --refine off
        for i, rd in enumerate(rounds):
            if frozen:
                break
            trained = rd["trained_on"][op]
            cands = {c["index"]: c for c in rd["candidates"][op]}
            best = cands[rd["best"][op]]
            if best["before"] != trained:
                step(trained, best["before"], op, "switch", n)
            step(best["before"], best["after"], op, "refine", n)
            # Lineage: the next round (or the final DBN) must be this round's best after.
            nxt = rounds[i + 1]["trained_on"][op] if i + 1 < len(rounds) else final[op]
            if nxt["parents"] != best["after"]["parents"]:
                problems.append(f"{name} {op} round {i}: next DBN is not best.after")
        if not frozen and not any(c["before"] == rounds[0]["trained_on"][op] for c in rounds[0]["candidates"][op]):
            problems.append(f"{name} {op}: round 0 trained_on is no candidate's before")
    lhs = (n["start"] + n["added"] + n["entered"] - n["removed"] - n["left"]
           + n["switch_in"] - n["switch_out"])
    if lhs != n["end"]:
        problems.append(f"{name}: identity fails, {lhs} != {n['end']}")
    phi = kept_of(r, final)
    return {"run": name, "seed": r["seed"], **{c: n[c] for c in COLS},
            "phi": {op: sorted(v) for op, v in phi.items()}}


def cell(values: list[int]) -> str:
    m = st.mean(values)
    text = f"{m:.1f}".rstrip("0").rstrip(".") if m != int(m) else str(int(m))
    return text if min(values) == max(values) else f"{text} ({min(values)}–{max(values)})"


def main() -> int:
    problems: list[str] = []
    rows: list[dict[str, Any]] = []
    table: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for s in SETTINGS:
        for c in STARTS:
            files = sorted(glob.glob(str(SOURCES[c] / f"runs/{c}_{s}_*.json")))
            runs = [one(f, problems) for f in files]
            table[(s, c)] = runs
            for x in runs:
                rows.append({"setting": s, "condition": c, **{k: x[k] for k in ("seed", *COLS)},
                             "phi": "; ".join(f"{op}: {', '.join(v)}"
                                              for op, v in x["phi"].items())})
    with open(OUT / "edgecount_runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = ["# In-scope edge counts of refinement", "",
          "Stored runs only (Table 2 protocol: `results/dynabs/exp1/warm_c` for ours, "
          "add-only and empty; `results/dynabs/pddl_start` for PDDL). Sum over operators, "
          "mean over 10 seeds, min–max where seeds differ. Definitions: docstring of "
          "`edgecount.py`. Per-run values: `edgecount_runs.csv`.", "",
          "| Setting | Start | n | (1) At start | (2) Added | (3) Entered scope | (4) Removed "
          "| (5) Left scope | (6) Switch +/− | (7) At end |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SETTINGS:
        for c in STARTS:
            runs = table[(s, c)]
            v = {k: [x[k] for x in runs] for k in COLS}
            sw = ("—" if c in ("1g", "1g+action", "1p") else
                  f"+{cell(v['switch_in'])} / −{cell(v['switch_out'])}")
            md.append(f"| {LABELS[s]} | {NAMES[c]} | {len(runs)} | {cell(v['start'])} | "
                      f"{cell(v['added'])} | {cell(v['entered'])} | {cell(v['removed'])} | "
                      f"{cell(v['left'])} | {sw} | {cell(v['end'])} |")
    md += ["", "## Identity and lineage checks", ""]
    md += [f"- {p}" for p in problems] or [
        "(1) + (2) + (3) − (4) − (5) + net (6) = (7) holds in every run (250 runs). In every "
        "round, the next round's DBN (or the final DBN) equals the chosen candidate's refined "
        "DBN, and round 0 trains on one of the start candidates."]

    md += ["", "## Final φ_o: empty vs LLM (ours) vs PDDL", "",
           "Counts are runs out of 10 whose final φ_o is that set.", ""]
    for s in SETTINGS:
        ops = table[(s, "1g")][0]["phi"].keys()
        for op in ops:
            sets = {c: Counter(tuple(x["phi"][op]) for x in table[(s, c)])
                    for c in ("1g", "1d", "1p")}
            distinct = set().union(*sets.values())
            if len(distinct) == 1:
                md.append(f"- **{LABELS[s]}, {op}:** identical in all 30 runs: "
                          f"{{{', '.join(next(iter(distinct)))}}}.")
                continue
            union = set().union(*map(set, distinct))
            common = set.intersection(*map(set, distinct))
            md.append(f"- **{LABELS[s]}, {op}:** differs. Common to all: "
                      f"{{{', '.join(sorted(common))}}}. Differing variables: "
                      f"{', '.join(sorted(union - common))}.")
            for c in ("1g", "1d", "1p"):
                parts = [f"{{{', '.join(k)}}} ×{v}" for k, v in sets[c].most_common()]
                md.append(f"  - {NAMES[c]}: {'; '.join(parts)}")
    (OUT / "edgecount.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
