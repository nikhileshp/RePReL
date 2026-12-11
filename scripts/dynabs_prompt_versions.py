# ruff: noqa: E501
"""Start graphs of the three prompt versions scored against D-FOCI, per operator. Read-only.

Prompt versions and their stored Llama 3.3 70B generations (``results/dynabs/exp1/llm``):
v1 (``Generate/prompts/exp1``) -> ``llama3.3-70b`` (Taxi only); reward-parent
(``Generate/prompts/exp1_rewardparent``) -> ``llama3.3-70b-rewardparent`` (Taxi, Office, Box
World); v2 (``Generate/prompts/exp1_v2``) -> ``llama3.3-70b-v2`` (Taxi, Office; Box World g1 and
any candidates of failed generations, marked).

Every candidate's edges against D-FOCI by name (``dynabs_dfoci_recall``: ``dfoci_edges``,
``score``; Box World: the RePReL spec), all targets including reward (R) and terminated (beta):
recall = D-FOCI edges matched / D-FOCI edges; precision = candidate edges matching a D-FOCI edge
/ candidate edges. Per generation: the mean over its candidates; then median [min-max] over
generations.

Writes ``results/dynabs/prompt_audit/versions.md`` and ``versions_candidates.csv``.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_prompt_versions.py
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from dynabs_dfoci_recall import OPS, canon, dfoci_edges, score

LLM = Path("results/dynabs/exp1/llm")
OUT = Path("results/dynabs/prompt_audit")
VERSIONS = (("v1", "llama3.3-70b"), ("reward-parent", "llama3.3-70b-rewardparent"), ("v2", "llama3.3-70b-v2"))
RB = ("R", "beta")


def complete(folder: str, domain: str, g: int) -> bool:
    return (LLM / folder / "starts" / domain / f"g{g}" / "generation.json").exists()


def rows() -> list[dict[str, Any]]:
    out = []
    for domain in OPS:
        for op, (role, _) in OPS[domain].items():
            ref = set(dfoci_edges(domain, op))
            for version, folder in VERSIONS:
                for g in range(3):
                    for path in sorted((LLM / folder / "starts" / domain / f"g{g}" / op).glob("candidate_*.json")):
                        parents = json.loads(path.read_text())["parents"]
                        ours = {(canon(p), canon(t)) for t, ps in parents.items() for p in ps}
                        s = score(ref, ours, role, with_rb=True)
                        rb_ref = {e for e in ref if e[1] in RB}
                        rb = score(rb_ref, {e for e in ours if e[1] in RB}, role, with_rb=True) if rb_ref else None
                        out.append({"domain": domain, "operator": op, "version": version, "generation": g,
                                    "generation_complete": complete(folder, domain, g), "candidate": path.stem,
                                    "n_edges": s["n_ours"], "n_dfoci": s["n_dfoci"],
                                    "recall": s["recall"],
                                    "precision": (s["n_ours"] - s["n_extra"]) / s["n_ours"] if s["n_ours"] else 0.0,
                                    "rb_recall": rb["recall"] if rb else None, "file": str(path)})  # fmt: skip
    return out


def mm(v: list[float]) -> str:
    return f"{statistics.median(v):.2f} [{min(v):.2f}–{max(v):.2f}]" if v else "—"


def table(found: list[dict[str, Any]]) -> list[str]:
    L = ["| domain | operator | prompt | generations | candidates | precision | recall | R/β recall | edges per candidate |",
         "|---|---|---|---|---|---|---|---|---|"]
    for domain in OPS:
        for op in OPS[domain]:
            for version, _ in VERSIONS:
                sel = [r for r in found if (r["domain"], r["operator"], r["version"]) == (domain, op, version)]
                if not sel:
                    L.append(f"| {domain} | {op} | {version} | none | — | — | — | — | — |")
                    continue
                gens = sorted({r["generation"] for r in sel})
                per = {k: [statistics.mean(r[k] for r in sel if r["generation"] == g) for g in gens]
                       for k in ("precision", "recall", "n_edges")}
                rbv = [statistics.mean(x) for g in gens if (x := [r["rb_recall"] for r in sel if r["generation"] == g and r["rb_recall"] is not None])]
                part = [f"g{g}" + ("" if any(r["generation_complete"] for r in sel if r["generation"] == g) else "*") for g in gens]
                L.append(f"| {domain} | {op} | {version} | {' '.join(part)} | {len(sel)} | {mm(per['precision'])} | "
                         f"{mm(per['recall'])} | {mm(rbv)} | {statistics.median(per['n_edges']):.1f} |")
    return L


def main() -> int:
    found = rows()
    with (OUT / "versions_candidates.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(found[0]))
        w.writeheader()
        w.writerows(found)
    text = ["# Start graphs of the three prompt versions against D-FOCI", "",
            "Per candidate, D-FOCI by name (Box World: RePReL spec), every target including R and β; "
            "per generation the mean over its candidates; median [min–max] over generations. "
            "`*`: a generation that failed (its candidates are those written before the failure). "
            "Script: `scripts/dynabs_prompt_versions.py`.", "", *table(found)]
    (OUT / "versions.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
