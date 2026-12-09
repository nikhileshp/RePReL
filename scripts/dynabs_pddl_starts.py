"""Print and store the PDDL-start DBNs (condition 1p) of every operator, before any run.

For each operator of Taxi, Office and Box World: how each precondition and effect atom of
the planner's definition was matched to the operator's nodes, and the resulting DBN (each
effect atom at t+1 <- every precondition atom and the action; R_o and beta_o <- the effect
atoms at t+1, written as their current-step parents; ``reprel/dynabs/pddl_start.py``).
No LLM call, no training.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_pddl_starts.py [--out results/dynabs/pddl_start]
Writes ``<out>/starts.md`` and ``<out>/starts.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dynabs_problems import make_problem

from reprel.abstraction.nodes import REWARD, TERMINATED
from reprel.dynabs.model import to_dict
from reprel.dynabs.pddl_start import pddl_starts

DOMAINS = ("taxi", "office", "boxworld")
OUT = Path(__file__).resolve().parents[1] / "results/dynabs/pddl_start"


def names(found: object) -> str:
    """Node names as inline code, comma-separated."""
    return ", ".join(f"`{n}`" for n in found)  # type: ignore[attr-defined]


def describe(domain: str) -> tuple[list[str], dict[str, object]]:
    """Markdown lines and plain data of one domain's PDDL starts."""
    lines: list[str] = []
    data: dict[str, object] = {}
    for op, start in pddl_starts(make_problem(domain)).items():
        dbn = start.dbn
        lines += [f"### {domain} `{op}`", "", "Precondition atoms (parents):", ""]
        lines += [f"- `{k}` -> {names(v) or 'no node'}" for k, v in start.preconditions.items()]
        lines += ["", "Effect atoms (targets at t+1; + add, - delete):", ""]
        lines += [f"- `{k}` -> {names(v) or 'no node'}" for k, v in start.effects.items()]
        if start.unmatched:
            lines += ["", f"Matched no node in scope: {names(start.unmatched)}"]
        lines += ["", "DBN (target <- parents; every other target has no parents):", ""]
        order = sorted(t for t in dbn.parents if t not in (REWARD, TERMINATED) and dbn.parents[t])
        for target in order:
            lines.append(f"- `{target}'` <- {names(sorted(dbn.parents[target]))}")
        for target, label in ((REWARD, "R_o"), (TERMINATED, "beta_o")):
            lines.append(f"- {label} <- {names(sorted(dbn.parents[target]))}")
        lines += ["", f"Kept (unrolled from R_o, beta_o): {names(sorted(dbn.kept()))}", ""]
        data[op] = {"dbn": to_dict(dbn), "kept": sorted(dbn.kept()),
                    "preconditions": {k: list(v) for k, v in start.preconditions.items()},
                    "effects": {k: list(v) for k, v in start.effects.items()},
                    "unmatched": list(start.unmatched)}  # fmt: skip
    return lines, data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    lines = ["# PDDL-start DBNs (condition 1p), printed before any run", "",
             "Source: the planner's operator definitions (`reprel/domains/*_planning.py`); "
             "builder `reprel/dynabs/pddl_start.py`. R_o and beta_o depend on the effect atoms "
             "at t+1; the DBNs here have current-step parents only, so they are given the "
             "effect atoms' parents. Office: the default layout (fixed items). Box World: the "
             "default variant (fixed6).", ""]  # fmt: skip
    data: dict[str, object] = {}
    for domain in DOMAINS:
        found, data[domain] = describe(domain)
        lines += found
    text = "\n".join(lines)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "starts.md").write_text(text)
    (args.out / "starts.json").write_text(json.dumps(data, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
