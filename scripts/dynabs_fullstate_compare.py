# ruff: noqa: E501
"""Final DBNs with ``full_state`` off (replay) against the stored runs (``full_state`` on).

Reads ``results/dynabs/fullstate_replay/{on,off}/<folder>/<run>.json`` (written by
``dynabs_fullstate_replay.py``) and the stored run records. Per run and operator:

- in-scope edges (child R, beta or one of their ancestors; edges from ``action`` left out)
  of the stored final DBN and of the replayed one: added and removed by turning the rule off;
- the kept set phi;
- D-FOCI edge recall and extra edges (``dynabs_dfoci_recall.score``, by name, with R and
  beta), the D-FOCI DBN of the operator as reference;
- against the answer key (``results/dynabs/exp1/keys``, Taxi and fixed Office only):
  missing needed edges into R, beta or a kept variable, and edges the key marks as not needed.

Also round 0 alone, whose log does not depend on the rule (the exact counterfactual).

Usage:
    uv run python scripts/dynabs_fullstate_compare.py

Writes ``results/dynabs/fullstate_replay/{per_run.csv,summary.md}``.
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dynabs_dfoci_recall import OPS, dfoci_edges, learned_edges, score
from dynabs_exp1_starts import dbn_target

DYNABS = Path("results/dynabs")
OUT = DYNABS / "fullstate_replay"
KEYS = DYNABS / "exp1/keys"
TARGETS = ("reward", "terminated")
FOLDER_NAMES = {"exp1/warm_c": "Table 2", "pddl_start": "PDDL start",
                "empty_action": "Empty + action", "office_random": "Office, random items"}
COND = {"1g": "Empty", "1g+action": "Empty + action", "1b": "Add-only", "1d": "Ours", "1p": "PDDL"}


def scope_edges(parents: dict[str, list[str]]) -> set[tuple[str, str]]:
    """(parent, child) in scope, without edges from the action."""
    scope, frontier = set(TARGETS), set(TARGETS)
    while frontier:
        nxt = {p for c in frontier for p in parents.get(c, [])} - scope - {"action"}
        scope |= nxt
        frontier = nxt
    return {(p, c) for c in scope for p in parents.get(c, []) if p != "action"}


def kept(parents: dict[str, list[str]]) -> set[str]:
    return {p for p, _ in scope_edges(parents)}


def setting_of(rec: dict[str, Any]) -> str:
    if rec["domain"] == "taxi":
        return f"taxi_p{rec['passengers']}"
    if rec["domain"] == "office" and (rec.get("domain_config") or {}).get("random_items"):
        return "office_random"
    return rec["domain"]


def key_check(setting: str, op: str, parents: dict[str, list[str]]) -> dict[str, Any] | None:
    """Missing needed edges and not-needed edges against the answer key, if there is one."""
    path = KEYS / f"{setting}.json"
    if setting == "office_random" or not path.exists():
        return None
    key = json.loads(path.read_text())["operators"][op]
    if not key.get("true_parents"):
        return None
    variables = set(key["variables"])
    needed = {(p, dbn_target(t)) for t, ps in key["true_parents"].items() for p in ps
              if p in variables}  # fmt: skip
    end = {(p, c) for c, ps in parents.items() for p in ps if p in variables}
    keep = kept(parents)
    compared = {(p, t) for p, t in needed if t in TARGETS or t in keep}
    return {"missing": sorted(compared - end), "not_needed": sorted(end - needed)}


def recall(domain: str, op: str, rec: dict[str, Any]) -> tuple[float, int]:
    role = OPS[domain][op][0]
    got = score(set(dfoci_edges(domain, op)), learned_edges(rec, op), role, with_rb=True)
    return got["recall"], got["n_extra"]


def round0(rec: dict[str, Any], op: str) -> dict[str, list[str]]:
    rnd = rec["rounds"][0]
    return next(c for c in rnd["candidates"][op] if c["index"] == rnd["best"][op])["after"]["parents"]


def main() -> int:
    rows: list[dict[str, Any]] = []
    for path in sorted((OUT / "off").glob("**/*.json")):
        off = json.loads(path.read_text())
        stored = json.loads(Path(off["stored_from"]).read_text())
        setting = setting_of(stored)
        domain = "office" if setting == "office_random" else stored["domain"]
        for op in off["final"]:
            on_p = stored["final"][op]["dbn"]["parents"]
            off_p = off["final"][op]["dbn"]["parents"]
            e_on, e_off = scope_edges(on_p), scope_edges(off_p)
            r_on, x_on = recall(domain, op, stored)
            r_off, x_off = recall(domain, op, off)
            k_on, k_off = key_check(setting, op, on_p), key_check(setting, op, off_p)
            stored_r0 = next(c for c in stored["rounds"][0]["candidates"][op]
                             if c["index"] == stored["rounds"][0]["best"][op])["after"]["parents"]  # fmt: skip
            r0_on, r0_off = scope_edges(stored_r0), scope_edges(round0(off, op))
            fmt = lambda es: "; ".join(f"{p} -> {c}" for p, c in sorted(es))  # noqa: E731
            rows.append({
                "folder": off["folder"], "setting": setting, "condition": stored["condition"],
                "seed": stored["seed"], "operator": op, "rounds": len(off["rounds"]),
                "edges_on": len(e_on), "edges_off": len(e_off),
                "added": fmt(e_off - e_on), "removed": fmt(e_on - e_off),
                "n_added": len(e_off - e_on), "n_removed": len(e_on - e_off),
                "phi_on": ", ".join(sorted(kept(on_p))), "phi_off": ", ".join(sorted(kept(off_p))),
                "phi_differs": kept(on_p) != kept(off_p),
                "round0_added": fmt(r0_off - r0_on), "round0_removed": fmt(r0_on - r0_off),
                "recall_on": round(r_on, 3), "recall_off": round(r_off, 3),
                "extra_on": x_on, "extra_off": x_off,
                "missing_on": len(k_on["missing"]) if k_on else "", "missing_off": len(k_off["missing"]) if k_off else "",
                "not_needed_on": len(k_on["not_needed"]) if k_on else "",
                "not_needed_off": len(k_off["not_needed"]) if k_off else "",
                "not_needed_off_edges": fmt(set(map(tuple, k_off["not_needed"])) - set(map(tuple, k_on["not_needed"]))) if k_on and k_off else "",
            })  # fmt: skip
    with (OUT / "per_run.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.md").write_text(summary(rows))
    print((OUT / "summary.md").read_text())
    return 0


def summary(rows: list[dict[str, Any]]) -> str:
    check = list(csv.DictReader((OUT / "check.csv").open()))
    on = [r for r in check if r["mode"] == "on"]
    faithful = sum(r["same"] == r["decisions"] and not r["first_difference"] for r in on)
    lines = ["# `full_state` off, replayed on the stored logs of the current-protocol runs", "",
             "Scripts: `scripts/dynabs_fullstate_replay.py` (replay), `scripts/dynabs_fullstate_compare.py` "
             "(this file). No training: round 0 is the exact counterfactual (its log does not depend on "
             "the rule); later rounds reuse the stored logs, best candidates and round counts.", "",
             f"Replay check: with `full_state` on, {faithful} of {len(on)} runs reproduce every stored "
             "DBN decision.", "",
             "Per setting, start and operator (runs = seeds). Edges in scope, without action edges. "
             "Recall: D-FOCI edges recovered (by name, with R and beta), mean over runs. "
             "Key: answer-key missing / not-needed edges, totals over runs (Taxi, fixed Office).", "",
             "| experiment | setting | start | operator | runs | φ differs | in-scope edges on → off (mean) "
             "| recall on → off | extra on → off (mean) | key missing on → off | key not-needed on → off |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["folder"], r["setting"], r["condition"], r["operator"])].append(r)
    mean = lambda xs: st.mean(xs) if xs else 0  # noqa: E731
    for (folder, setting, cond, op), rs in sorted(groups.items()):
        km = [r for r in rs if r["missing_on"] != ""]
        key = (f"{sum(r['missing_on'] for r in km)} → {sum(r['missing_off'] for r in km)}"
               if km else "—")  # fmt: skip
        kn = (f"{sum(r['not_needed_on'] for r in km)} → {sum(r['not_needed_off'] for r in km)}"
              if km else "—")  # fmt: skip
        lines.append(
            f"| {FOLDER_NAMES.get(folder, folder)} | {setting} | {COND.get(cond, cond)} | {op} | {len(rs)} "
            f"| {sum(r['phi_differs'] for r in rs)} | {mean([r['edges_on'] for r in rs]):.1f} → "
            f"{mean([r['edges_off'] for r in rs]):.1f} | {mean([r['recall_on'] for r in rs]):.2f} → "
            f"{mean([r['recall_off'] for r in rs]):.2f} | {mean([r['extra_on'] for r in rs]):.1f} → "
            f"{mean([r['extra_off'] for r in rs]):.1f} | {key} | {kn} |"
        )
    lines += ["", "## Edges added or removed by turning the rule off (runs in which each occurs)", ""]
    for (folder, setting, cond, op), rs in sorted(groups.items()):
        added = Counter(e for r in rs for e in r["added"].split("; ") if e)
        removed = Counter(e for r in rs for e in r["removed"].split("; ") if e)
        if not added and not removed:
            continue
        lines.append(f"- **{FOLDER_NAMES.get(folder, folder)}, {setting}, {COND.get(cond, cond)}, "
                     f"{op}** ({len(rs)} runs): "
                     + "; ".join([f"+ {e} ({n})" for e, n in added.most_common()]
                                 + [f"− {e} ({n})" for e, n in removed.most_common()]))  # fmt: skip
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
