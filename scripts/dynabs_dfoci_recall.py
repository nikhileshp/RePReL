"""Edge recall of the learned final DBNs (condition 1d) against the corrected D-FOCI DBNs.

Reference: the D-FOCI statements as stored (``reprel/dfoci/{taxi,office_table1,
boxworld_table1}.yaml``), read as two-slice DBN edges per operator:

- the movement statement (no operator) and the operator's statement: ``influence -> target'``;
- ``R``: the operator's reward parents, RePReL's R_o (the domain's step reward R, whose
  parents are the movement variables, is left out: only R_o is compared);
- ``beta``: the operator's termination parents;

plus the corrections drawn in the figure (they are not in the yaml files, which the
experiments use unchanged): the action ``a`` as a parent of the operator's target, and for
Taxi ``pickup(P)`` the dynamics of ``at(P,L)'`` (parents ``at(P,L)``, ``at(taxi,L1)``, ``a``),
since ``at(P,L)`` is a parent of ``in(P,taxi)'``; and Taxi's static ``wall(L1,Dir)`` removed
(it was a parent of ``at(taxi,L2)'``).

Names. Predicates are compared by exact name. Variables are renamed only: an operator
argument (P, X, K, L) must be the same argument in the learned DBN; any other D-FOCI variable
(L1, L2, Dir, Dir2, C) matches any argument, so D-FOCI's ``neighbor(Dir,C)`` (C any object)
matches each learned ``neighbor(Dir,*)`` node and ``agent-at(L1)`` matches ``agent-at(Sensed)``.
``move(Dir)``/``move(D)`` and the learned ``action`` are ``a``; ``reward`` (the operator's
reward) is ``R`` (R_o) and
``terminated`` is ``beta``. ``agent-at`` is not identified with ``at(agent,L)``: they are
different predicates (``results/dynabs/exp1/dfoci_recall/semantics.md``). D-FOCI's operator
reward/termination parents are next-step variables; the learned DBN's are current-step: an
``X -> R`` edge matches whatever the slice.

Recall = |D-FOCI edges recovered| / |D-FOCI edges|. A learned edge is *extra* if it matches no
D-FOCI edge (all targets; also counted for D-FOCI's targets only). Both with and without the
edges into R and beta.

Rules (``--rule``). ``name`` (default): the matching above. ``function`` (provisional,
2026-12-09, chosen after the by-name results were seen): as ``name``, and in addition a D-FOCI
edge ``X -> R`` (R_o only; beta keeps the by-name rule) counts as recovered when the learned
parents of R include every learned parent of ``X'`` (matched by name; ``X'`` must be a target
of the learned DBN with at least one parent): the learned reward then sees everything the
learned DBN uses to predict ``X'``. Extra edges are counted by name under both rules.
``function`` writes to ``dfoci_recall/function_R/``.

``--agent-position`` (provisional, 2026-12-09): D-FOCI's ``agent-at(L)`` is the agent's
location (its arguments are locations and the movement statement moves it), which the
simulator stores as ``at(agent,L)``; the simulator's own ``agent-at(what)`` sensor names the
object under the agent and reads ``cell`` in every stored row (``semantics.md``). With the
flag, D-FOCI's ``agent-at(X)`` is renamed ``at(agent,X)`` before matching; the output folder
gets the suffix ``_agent_position``.

Usage:
    uv run python scripts/dynabs_dfoci_recall.py [--rule name|function] [--agent-position]
        [--runs <folder> --condition 1p --out <folder>]
Writes ``results/dynabs/exp1/dfoci_recall/{recall_runs.csv,recall_edges.csv,recall.md,
representative.json}``. Reads stored runs only.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP1 = ROOT / "results/dynabs/exp1"
OUT = EXP1 / "dfoci_recall"

SPECS = {"taxi": "taxi", "office": "office_table1", "boxworld": "boxworld_table1"}
RUNS = {
    "taxi": (EXP1 / "llm/llama3.3-70b/runs", "1d_taxi_p*_*.json"),
    "office": (EXP1 / "office/runs", "1d_office_*.json"),
    "boxworld": (EXP1 / "boxworld/coarsest_1d/runs", "1d_boxworld_*.json"),
}  # fmt: skip
# operator -> (its argument, its target as written in the D-FOCI file)
OPS = {
    "taxi": {"pickup": ("P", "in(P,taxi)"), "drop": ("P", "delivered(P)")},
    "office": {"pickup": ("X", "with(X)"), "deliver": ("X", "delivered(X)")},
    "boxworld": {"pick_key": ("K", "own(K)"), "unlock": ("L", "open(L)")},
}  # fmt: skip
FIGURE_OPS = {"taxi": "pickup", "office": "pickup", "boxworld": "pick_key"}
# Seeds drawn in figs/dbn/dbn_three.tex (chosen before the step reward R was dropped).
FIGURE_SEEDS = {"taxi": 3001, "office": 3002, "boxworld": 3002}
ACTION = {"move(Dir)", "move(D)", "action", "a"}
SPECIAL = {"reward": "R", "terminated": "beta"}
_ATOM = re.compile(r"^([\w-]+)\((.*)\)$")


def canon(name: str) -> str:
    """``a``, ``R`` and ``beta`` for the action, reward and termination; other names as is."""
    return "a" if name in ACTION else SPECIAL.get(name, name)


def parse(name: str) -> tuple[str, tuple[str, ...]]:
    m = _ATOM.match(name)
    if m is None:
        return name, ()
    return m.group(1), tuple(x.strip() for x in m.group(2).split(","))


def match(ref: str, ours: str, role: str) -> bool:
    """Does the D-FOCI node ``ref`` stand for the learned node ``ours`` (see the docstring)?"""
    ref, ours = canon(ref), canon(ours)
    if ref in ("a", "R", "beta") or ours in ("a", "R", "beta"):
        return ref == ours
    (rp, ra), (op_, oa) = parse(ref), parse(ours)
    if rp != op_ or len(ra) != len(oa):
        return False
    for r, o in zip(ra, oa, strict=True):
        if r == role or not r[0].isupper():  # operator argument or constant: must be equal
            if r != o:
                return False
    return True


def dfoci_edges(domain: str, op: str, corrected: bool = True) -> dict[tuple[str, str], str]:
    """D-FOCI edges of ``op`` (D-FOCI names, canonical a/R/beta) -> where each comes from."""
    spec = yaml.safe_load((ROOT / "reprel/dfoci" / f"{SPECS[domain]}.yaml").read_text())
    role, target = OPS[domain][op]
    edges: dict[tuple[str, str], str] = {}

    def add(parent: str, tgt: str, source: str) -> None:
        edges.setdefault((canon(parent), canon(tgt)), source)

    for st in spec["statements"]:
        head = st.get("operator")
        if head is not None and not head.startswith(op + "("):
            continue
        source = "movement statement" if head is None else "operator statement"
        for p in st["influences"]:
            add(p, st["target"], source)
    if not corrected:
        for p in spec.get("reward_parents", []):
            add(p, "reward", "step reward")
    for head, parts in spec["operators"].items():
        if head.startswith(op + "("):
            for p in parts.get("reward_parents", []):
                add(p, "reward", "operator reward R_o")
            for p in parts.get("termination_parents", []):
                add(p, "terminated", "operator termination")
    if corrected:
        add("a", target, "added: action -> target")
        if (domain, op) == ("taxi", "pickup"):
            for p in ("at(P,L)", "at(taxi,L1)", "a"):
                add(p, "at(P,L)", "added: at(P,L)' dynamics")
        edges = {e: src for e, src in edges.items() if parse(e[0])[0] != "wall"}
    return edges


def agent_position(edges: dict[tuple[str, str], str]) -> dict[tuple[str, str], str]:
    """D-FOCI's ``agent-at(X)`` renamed ``at(agent,X)`` (the ``--agent-position`` option)."""

    def rename(name: str) -> str:
        pred, args = parse(name)
        return f"at(agent,{args[0]})" if pred == "agent-at" and len(args) == 1 else name

    out: dict[tuple[str, str], str] = {}
    for (p, t), src in edges.items():
        out.setdefault((rename(p), rename(t)), src)
    return out


def learned_edges(record: dict[str, Any], op: str) -> set[tuple[str, str]]:
    parents = record["final"][op]["dbn"]["parents"]
    return {(canon(p), canon(t)) for t, ps in parents.items() for p in ps}


def learned_parents(record: dict[str, Any], op: str) -> dict[str, set[str]]:
    """Learned target (canonical) -> its parents (canonical)."""
    parents = record["final"][op]["dbn"]["parents"]
    return {canon(t): {canon(p) for p in ps} for t, ps in parents.items()}


def reward_by_function(ref: tuple[str, str], parents: dict[str, set[str]], role: str) -> bool:
    """``function`` rule: D-FOCI ``X -> R`` is recovered when the learned parents of R include
    every learned parent of ``X'`` (X matched by name to a learned target)."""
    x, target = ref
    if target != "R" or "R" not in parents:
        return False
    for t, ps in parents.items():
        if t in ("R", "beta") or not ps or not match(x, t, role):
            continue
        if all(any(match(q, r, role) for r in parents["R"]) for q in ps):
            return True
    return False


def edge_match(ref: tuple[str, str], ours: tuple[str, str], role: str) -> bool:
    return match(ref[0], ours[0], role) and match(ref[1], ours[1], role)


def score(ref: set[tuple[str, str]], ours: set[tuple[str, str]], role: str,
          with_rb: bool, parents: dict[str, set[str]] | None = None) -> dict[str, Any]:  # fmt: skip
    """Recall of ``ref`` in ``ours`` and the extra learned edges."""
    if not with_rb:
        ref = {e for e in ref if e[1] not in ("R", "beta")}
        ours = {e for e in ours if e[1] not in ("R", "beta")}
    found = {e for e in ref if any(edge_match(e, o, role) for o in ours)}
    if parents is not None:  # the ``function`` rule, for edges into R only
        found |= {e for e in ref if reward_by_function(e, parents, role)}
    extra = {o for o in ours if not any(edge_match(e, o, role) for e in ref)}
    targets = {t for _, t in ref}
    extra_t = {o for o in extra if any(match(t, o[1], role) for t in targets)}
    return {"n_dfoci": len(ref), "n_recovered": len(found), "recall": len(found) / len(ref),
            "n_ours": len(ours), "n_extra": len(extra), "n_extra_into_dfoci_targets": len(extra_t),
            "missing": sorted(ref - found), "found": found, "extra": sorted(extra)}  # fmt: skip


def runs(domain: str) -> list[dict[str, Any]]:
    folder, pattern = RUNS[domain]
    return [json.loads(p.read_text()) for p in sorted(folder.glob(pattern))]


def group_of(domain: str, record: dict[str, Any]) -> str:
    return f"p{record['passengers']}" if domain == "taxi" else "-"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rule", choices=("name", "function"), default="name")
    ap.add_argument("--agent-position", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--runs", type=Path, default=None,
                    help="read <runs>/runs/<condition>_<domain>_*.json in place of the stored "
                         "1d runs (e.g. the PDDL-start runs); needs --out")
    ap.add_argument("--condition", default="1d", help="condition of the runs read with --runs")
    args = ap.parse_args(argv)
    if args.runs is not None:
        if args.out is None:
            ap.error("--runs needs --out")
        for domain in RUNS:
            RUNS[domain] = (args.runs / "runs", f"{args.condition}_{domain}_*.json")
    function = args.rule == "function"
    default = OUT / "function_R" if function else OUT
    if args.agent_position:
        default = default.with_name(default.name + "_agent_position")
    out = args.out or default
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    by_cell: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for domain in OPS:
        records = runs(domain)
        for op, (role, _) in OPS[domain].items():
            ref_src = dfoci_edges(domain, op)
            if args.agent_position:
                ref_src = agent_position(ref_src)
            ref = set(ref_src)
            hits: dict[tuple[str, str, str], int] = {}
            for rec in records:
                ours = learned_edges(rec, op)
                for with_rb in (True, False):
                    s = score(ref, ours, role, with_rb,
                              learned_parents(rec, op) if function else None)
                    row = {"domain": domain, "passengers": group_of(domain, rec),
                           "seed": rec["seed"], "operator": op,
                           "edges": "with R/beta" if with_rb else "without R/beta",
                           **{k: s[k] for k in ("n_dfoci", "n_recovered", "n_ours", "n_extra",
                                                "n_extra_into_dfoci_targets")},
                           "recall": round(s["recall"], 4),
                           "missing": "; ".join(f"{p} -> {t}"
                                                for p, t in s["missing"])}  # fmt: skip
                    rows.append(row)
                    key = (domain, row["passengers"], op, row["edges"])
                    by_cell.setdefault(key, []).append(row)
                    if with_rb:
                        for e in s["found"]:
                            k = (row["passengers"], *e)
                            hits[k] = hits.get(k, 0) + 1
            groups = sorted({group_of(domain, r) for r in records})
            for g in groups:
                n = sum(group_of(domain, r) == g for r in records)
                for (p, t), src in sorted(ref_src.items()):
                    edge_rows.append({"domain": domain, "passengers": g, "operator": op,
                                      "edge": f"{p} -> {t}", "source": src,
                                      "runs_with_edge": hits.get((g, p, t), 0),
                                      "runs": n})  # fmt: skip
    write_csv(out / "recall_runs.csv", rows)
    write_csv(out / "recall_edges.csv", edge_rows)
    rep = representative(by_cell)
    (out / "representative.json").write_text(json.dumps(rep, indent=2) + "\n")
    text = report(by_cell, edge_rows, rep)
    if args.agent_position:
        text = text.replace("\n", "\n\nOption `--agent-position` (provisional): D-FOCI's "
                            "`agent-at(X)` is read as `at(agent,X)`.\n", 1)
    if function:
        text = text.replace("\n", "\n\nRule `function` (provisional): D-FOCI `X -> R` (R_o) also "
                            "counts as recovered when the learned parents of R include every "
                            "learned parent of X' (see the script's docstring).\n", 1)
    (out / "recall.md").write_text(text)
    print(text)
    return 0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def representative(by_cell: dict[tuple[str, str, str, str], list[dict[str, Any]]]) -> dict:
    """Per figure operator: a run at the lower-median recall (with R/beta), the most typical one.

    Among the runs whose recall equals the lower median, the one whose edge set and kept set
    differ least from the majority (edges / kept predicates in at least half the runs); then
    the lowest seed. Taxi: the one-passenger runs.
    """
    out: dict[str, Any] = {}
    for domain, op in FIGURE_OPS.items():
        group = "p1" if domain == "taxi" else "-"
        cell = by_cell[(domain, group, op, "with R/beta")]
        lower = sorted(r["recall"] for r in cell)[(len(cell) - 1) // 2]
        records = {r["seed"]: r for r in runs(domain) if group_of(domain, r) == group}
        sets = {s: (learned_edges(rec, op), set(rec["final"][op]["kept"]))
                for s, rec in records.items()}  # fmt: skip
        n = len(sets)
        count_e: dict[tuple[str, str], int] = {}
        count_k: dict[str, int] = {}
        for edges, kept in sets.values():
            for e in edges:
                count_e[e] = count_e.get(e, 0) + 1
            for k in kept:
                count_k[k] = count_k.get(k, 0) + 1
        major_e = {e for e, c in count_e.items() if 2 * c >= n}
        major_k = {k for k, c in count_k.items() if 2 * c >= n}

        distance = {s: len(e ^ major_e) + len(k ^ major_k) for s, (e, k) in sets.items()}
        candidates = sorted((distance[r["seed"]], r["seed"]) for r in cell if r["recall"] == lower)
        dist, seed = candidates[0]
        pick = next(r for r in cell if r["seed"] == seed)
        final = records[seed]["final"][op]
        out[domain] = {"operator": op, "passengers": group, "seed": seed,
                       "recall": pick["recall"], "n_extra": pick["n_extra"],
                       "median_recall": statistics.median(r["recall"] for r in cell),
                       "lower_median_recall": lower,
                       "seeds_at_lower_median": sorted(s for _, s in candidates),
                       "distance_to_majority": dist,
                       "kept": final["kept"], "parents": final["dbn"]["parents"]}  # fmt: skip
    return out


def report(by_cell: dict, edge_rows: list[dict[str, Any]], rep: dict) -> str:
    lines = ["# Edge recall of the learned final DBNs (1d) against the corrected D-FOCI", "",
             "Script `scripts/dynabs_dfoci_recall.py` (definitions in its docstring). Taxi: 10 "
             "seeds (3000-3009) per passenger count; Office and Box World: 10 seeds.", "",
             "## Median over seeds", "",
             "| domain | pass. | operator | edges | D-FOCI edges | recall median [min, max] "
             "| extra median [min, max] | extra into D-FOCI targets median |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (domain, g, op, kind), cell in by_cell.items():
        rec = [r["recall"] for r in cell]
        ext = [r["n_extra"] for r in cell]
        ext_t = [r["n_extra_into_dfoci_targets"] for r in cell]
        lines.append(f"| {domain} | {g} | {op} | {kind} | {cell[0]['n_dfoci']} | "
                     f"{statistics.median(rec):.3f} [{min(rec):.3f}, {max(rec):.3f}] | "
                     f"{statistics.median(ext):g} [{min(ext)}, {max(ext)}] | "
                     f"{statistics.median(ext_t):g} |")  # fmt: skip
    lines += [
        "",
        "## Per run",
        "",
        "| domain | pass. | operator | seed | recall (R/beta) | extra | recall (no R/beta) "
        "| extra | missing D-FOCI edges (with R/beta) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (domain, g, op, kind), cell in by_cell.items():
        if kind != "with R/beta":
            continue
        other = {r["seed"]: r for r in by_cell[(domain, g, op, "without R/beta")]}
        for r in cell:
            o = other[r["seed"]]
            lines.append(f"| {domain} | {g} | {op} | {r['seed']} | {r['n_recovered']}/"
                         f"{r['n_dfoci']} = {r['recall']:.3f} | {r['n_extra']} | "
                         f"{o['n_recovered']}/{o['n_dfoci']} = {o['recall']:.3f} | "
                         f"{o['n_extra']} | {r['missing']} |")  # fmt: skip
    lines += [
        "",
        "## Per D-FOCI edge: runs that recover it",
        "",
        "| domain | pass. | operator | edge | source | runs |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {e['domain']} | {e['passengers']} | {e['operator']} | `{e['edge']}` | "
        f"{e['source']} | {e['runs_with_edge']}/{e['runs']} |"
        for e in edge_rows
    ]
    lines += [
        "",
        "## Representative run per figure panel",
        "",
        "Runs at the lower-median recall (with R/beta); of those, the one closest to the "
        "majority edge and kept sets (symmetric difference), then the lowest seed.",
        "",
    ]
    for domain, r in rep.items():
        lines.append(f"- {domain} {r['operator']} ({r['passengers']}): seed {r['seed']}, recall "
                     f"{r['recall']:.3f} (median {r['median_recall']:.3f}, lower median "
                     f"{r['lower_median_recall']:.3f}, runs at it {r['seeds_at_lower_median']}), "
                     f"distance to majority {r['distance_to_majority']}, extra {r['n_extra']}; "
                     f"kept {r['kept']}")  # fmt: skip
        drawn = FIGURE_SEEDS[domain]
        lines.append(f"  - figure draws seed {drawn}: at the lower median "
                     f"{drawn in r['seeds_at_lower_median']}")  # fmt: skip
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
