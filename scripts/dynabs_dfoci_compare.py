"""LARGO's final DBNs (condition 1d) against the D-FOCI statements, edge by edge, per operator.

D-FOCI (RePReL, Table 1; ``reprel/dfoci/{taxi,office_table1,boxworld_table1}.yaml``) is the
reference. Its statements are written into the DBN's vocabulary by the hand mapping
``NAMES`` below; for each operator the D-FOCI edges are

- the movement statement (no operator: every operator) and the operator's own statement,
  ``influence -> target``;
- ``reward``: the domain's step-reward parents and the operator's reward parents;
- ``terminated``: the operator's termination parents.

Only targets D-FOCI models are compared (the movement target, the operator's target,
reward, terminated). LARGO's edges into other targets are counted apart ("other targets").
A D-FOCI name that stands for several DBN nodes (Box World ``neighbor(Dir,C)``, C any
object) matches an edge from any of them. D-FOCI's reward and termination parents are
next-step variables (``in(P,taxi)'``); the DBN's are current-step: such edges are listed as
written, and the report says so.

Usage:
    uv run python scripts/dynabs_dfoci_compare.py

Writes ``results/dynabs/exp1/dfoci_compare/{edges.csv,summary.md}``.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP1 = ROOT / "results/dynabs/exp1"
OUT = EXP1 / "dfoci_compare"

RUNS = {
    "taxi": [EXP1 / "llm/llama3.3-70b/runs", "1d_taxi_p*_*.json", "taxi.yaml"],
    "office": [EXP1 / "office/runs", "1d_office_*.json", "office_table1.yaml"],
    "boxworld": [EXP1 / "boxworld/coarsest_1d/runs", "1d_boxworld_*.json",
                 "boxworld_table1.yaml"],
}  # fmt: skip

# D-FOCI name -> DBN node name(s). Location variables (L, L1, L2) are the DBN's Location;
# move(Dir) is the DBN's ``action`` node.
_TAXI = {"at(taxi,L1)": "at(taxi,Location)", "at(taxi,L2)": "at(taxi,Location)",
         "move(Dir)": "action", "wall(L1,Dir)": "wall(Location,Dir)",
         "at(P,L)": "at(P,Location)", "in(P,taxi)": "in(P,taxi)",
         "dest(P,L)": "dest(P,Location)", "delivered(P)": "delivered(P)"}  # fmt: skip
_OFFICE = {"at(agent,L1)": "at(agent,Location)", "at(agent,L2)": "at(agent,Location)",
           "move(Dir)": "action", "at(X,L)": "at(X,Location)", "with(X)": "with(X)",
           "office(L)": "office(Location)", "delivered(X)": "delivered(X)"}  # fmt: skip
NAMES: dict[str, dict[str, dict[str, Any]]] = {
    "taxi": {"pickup": _TAXI, "drop": _TAXI},
    "office": {"pickup": _OFFICE, "deliver": _OFFICE},
    "boxworld": {
        op: {"agent-at(L1)": "agent-at(Sensed)", "agent-at(L2)": "agent-at(Sensed)",
             "move(D)": "action",
             # C: any object, so every neighbor node of the operator's DBN.
             "neighbor(Dir,C)": ("neighbor(Dir,Sensed)", f"neighbor(Dir,{arg})",
                                 f"neighbor(Dir,{other})"),
             f"direction({arg},Dir2)": f"direction({arg},Dir)",
             "own(K)": "own(K)" if op == "pick_key" else None,
             "open(L)": "open(L)" if op == "unlock" else None}
        for op, arg, other in (("pick_key", "K", "Lock"), ("unlock", "L", "Key"))
    },
}  # fmt: skip
OPERATOR_HEAD = {"pickup": "pickup", "drop": "drop", "deliver": "deliver",
                 "pick_key": "pick_key", "unlock": "unlock"}  # fmt: skip


def dfoci_edges(domain: str, spec_file: str, op: str) -> set[tuple[str, str]]:
    """D-FOCI's edges for ``op`` as (D-FOCI parent name, D-FOCI target name)."""
    spec = yaml.safe_load((ROOT / "reprel/dfoci" / spec_file).read_text())
    edges: set[tuple[str, str]] = set()
    for st in spec["statements"]:
        if "operator" in st and not st["operator"].startswith(OPERATOR_HEAD[op] + "("):
            continue
        edges |= {(p, st["target"]) for p in st["influences"]}
    edges |= {(p, "reward") for p in spec.get("reward_parents", [])}
    for head, parts in spec["operators"].items():
        if head.startswith(op + "("):
            edges |= {(p, "reward") for p in parts.get("reward_parents", [])}
            edges |= {(p, "terminated") for p in parts.get("termination_parents", [])}
    return edges


def nodes(domain: str, op: str, name: str) -> tuple[str, ...]:
    """The DBN node(s) a D-FOCI name stands for (``reward``/``terminated`` as is)."""
    if name in ("reward", "terminated"):
        return (name,)
    mapped = NAMES[domain][op][name]
    if mapped is None:
        raise KeyError(f"{domain} {op}: no DBN node for {name}")
    return mapped if isinstance(mapped, tuple) else (mapped,)


def compare() -> tuple[list[dict[str, Any]], dict[tuple[str, str], int]]:
    """One row per (domain, operator, edge): in how many runs LARGO has it, and D-FOCI?"""
    rows: list[dict[str, Any]] = []
    runs_of: dict[tuple[str, str], int] = {}
    for domain, (folder, pattern, spec_file) in RUNS.items():
        records = [json.loads(p.read_text()) for p in sorted(folder.glob(pattern))]
        for op in NAMES[domain]:
            runs_of[(domain, op)] = len(records)
            reference = dfoci_edges(domain, spec_file, op)
            targets = {t for _, t in reference}
            target_nodes = {n for t in targets for n in nodes(domain, op, t)}
            have: Counter[tuple[str, str]] = Counter()
            other: Counter[tuple[str, str]] = Counter()
            matched_ref: Counter[tuple[str, str]] = Counter()
            for record in records:
                parents = record["final"][op]["dbn"]["parents"]
                learned = {(p, t) for t, ps in parents.items() for p in ps}
                for p, t in learned:
                    (have if t in target_nodes else other)[(p, t)] += 1
                for p, t in reference:
                    if any((pn, tn) in learned for pn in nodes(domain, op, p)
                           for tn in nodes(domain, op, t)):  # fmt: skip
                        matched_ref[(p, t)] += 1
            explained = {(pn, tn) for p, t in reference for pn in nodes(domain, op, p)
                         for tn in nodes(domain, op, t)}  # fmt: skip
            for p, t in sorted(reference):
                rows.append({"domain": domain, "operator": op, "kind": "D-FOCI edge",
                             "edge": f"{p} -> {t}", "runs_with_edge": matched_ref[(p, t)]})
            for (p, t), n in sorted(have.items()):
                if (p, t) not in explained:
                    rows.append({"domain": domain, "operator": op, "kind": "not in D-FOCI",
                                 "edge": f"{p} -> {t}", "runs_with_edge": n})
            for (p, t), n in sorted(other.items()):
                rows.append({"domain": domain, "operator": op,
                             "kind": "other target (D-FOCI has no statement)",
                             "edge": f"{p} -> {t}", "runs_with_edge": n})
    return rows, runs_of


def main() -> int:
    rows, runs_of = compare()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "edges.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_op: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_op[(r["domain"], r["operator"])].append(r)
    lines = ["# LARGO (1d) final DBNs against the D-FOCI statements", "",
             "Script `scripts/dynabs_dfoci_compare.py`; per edge, the runs whose final DBN "
             "has it. Mapping of names and scope: the script's docstring.", ""]  # fmt: skip
    for (domain, op), found in by_op.items():
        n = runs_of[(domain, op)]
        ref = [r for r in found if r["kind"] == "D-FOCI edge"]
        extra = [r for r in found if r["kind"] == "not in D-FOCI"]
        other = [r for r in found if r["kind"].startswith("other")]
        lines += [f"## {domain}, {op} ({n} runs)", "",
                  f"D-FOCI edges present in every run: "
                  f"{sum(r['runs_with_edge'] == n for r in ref)} of {len(ref)}; "
                  f"edges into D-FOCI's targets that D-FOCI lacks: {len(extra)} "
                  f"({sum(r['runs_with_edge'] == n for r in extra)} in every run).", "",
                  "| kind | edge | runs with it |", "|---|---|---|"]  # fmt: skip
        lines += [f"| {r['kind']} | `{r['edge']}` | {r['runs_with_edge']}/{n} |"
                  for r in ref + extra]  # fmt: skip
        lines += ["", f"Other targets: {len(other)} edges, "
                  + ", ".join(f"`{r['edge']}` {r['runs_with_edge']}/{n}" for r in other), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
