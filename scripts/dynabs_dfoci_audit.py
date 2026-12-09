"""Audit of the expert D-FOCI DBNs: action edges, dynamics of moving predicates, semantics.

1. The D-FOCI statements as stored, the edges they imply per operator (from the action,
   into R and beta), and, for every predicate that changes on the stored rows of the
   operator (condition 1d, final rows), whether D-FOCI gives it dynamics and an action edge.
2. Abstraction check: adding the action to every operator statement (and, for Taxi pickup,
   the dynamics of at(P,L)') leaves every operator's projection patterns unchanged except
   for ``move`` patterns, which match no state atom, so the abstractions are the same.
3. Semantics on the stored rows: Box World ``agent-at`` against ``at(agent,L)``, the objects
   ``neighbor(Dir,C)`` senses, how often ``direction(K,Dir)`` changes; Taxi pickup with
   another waiting passenger at the taxi's cell.

Usage:
    uv run python scripts/dynabs_dfoci_audit.py
Writes ``results/dynabs/exp1/dfoci_recall/{audit.md,abstraction_check.md,semantics.md}``.
Reads stored runs only.
"""

from __future__ import annotations

import pickle
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dynabs_dfoci_recall import OPS, OUT, ROOT, SPECS, dfoci_edges, match  # noqa: E402

from reprel.abstraction.dfoci import DFOCIAbstraction, DFOCISpec  # noqa: E402

EXP1 = ROOT / "results/dynabs/exp1"
RAW = {"taxi": EXP1 / "llm/llama3.3-70b/raw", "office": EXP1 / "office/raw",
       "boxworld": EXP1 / "boxworld/coarsest_1d/raw"}  # fmt: skip
RAW_GLOB = {"taxi": "1d_taxi_p*_*", "office": "1d_office_*", "boxworld": "1d_boxworld_*"}
MOVE = {"taxi": "move(Dir)", "office": "move(Dir)", "boxworld": "move(D)"}


def load_rows(domain: str, op: str) -> list[tuple[dict[str, Any], dict[str, np.ndarray]]]:
    out = []
    for folder in sorted(RAW[domain].glob(RAW_GLOB[domain])):
        pkl = folder / f"final_{op}.pkl"
        with pkl.open("rb") as fh:
            meta = pickle.load(fh)
        arrays = dict(np.load(pkl.with_suffix(".npz")))
        out.append((meta, arrays))
    return out


def changes(domain: str, op: str) -> dict[str, tuple[int, int]]:
    """Column -> (rows where its value changes, rows), over all runs' final in-scope rows."""
    total: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    for meta, arr in load_rows(domain, op):
        values = meta["values"]
        rows = np.flatnonzero(arr["scope"])
        for c, col in enumerate(meta["columns"]):
            diff = sum(values[arr["now"][i]][c] != values[arr["next"][i]][c] for i in rows)
            changed[col] += int(diff)
            total[col] += len(rows)
    return {c: (changed[c], total[c]) for c in total}


def audit() -> str:
    lines = ["# D-FOCI as stored: statements, implied edges, action edges", "",
             "Script `scripts/dynabs_dfoci_audit.py`. Files: `reprel/dfoci/{taxi,office_table1,"
             "boxworld_table1}.yaml` (the ones the reference runs load; `office.yaml` and "
             "`boxworld.yaml` are older copies, checked in `abstraction_check.md`).",
             ""]  # fmt: skip
    for domain, spec_name in SPECS.items():
        spec = yaml.safe_load((ROOT / "reprel/dfoci" / f"{spec_name}.yaml").read_text())
        lines += [f"## {domain} (`{spec_name}.yaml`)", "", "Statements exactly as stored:", "",
                  "```yaml", yaml.safe_dump({k: spec[k] for k in
                                             ("reward_parents", "statements", "operators")},
                                            sort_keys=False).rstrip(), "```", ""]  # fmt: skip
        for op, (role, target) in OPS[domain].items():
            stored = dfoci_edges(domain, op, corrected=False)
            lines += [f"### {op}: edges implied by the stored statements ({len(stored)})", "",
                      "| edge | from |", "|---|---|"]  # fmt: skip
            lines += [f"| `{p} -> {t}` | {s} |" for (p, t), s in sorted(stored.items())]
            lines += ["", f"Action edges: `a -> {target}'` (operator target) "
                      f"{'present' if ('a', target) in stored else '**missing**'}; "
                      f"action edges present: "
                      f"{', '.join(f'`a -> {t}`' for p, t in sorted(stored) if p == 'a')}.", "",
                      "Predicates that change on the stored rows of this operator (1d, final "
                      "rows of all runs, in scope) and their D-FOCI dynamics:", "",
                      "| predicate (DBN column) | rows where it changes | D-FOCI statement "
                      "for it | a among its parents |", "|---|---|---|---|"]  # fmt: skip
            for col, (n_changed, n) in sorted(changes(domain, op).items()):
                if not n_changed:
                    continue
                stmt = [t for _, t in stored if t not in ("R", "beta") and match(t, col, role)]
                has_a = any(p == "a" and match(t, col, role) for p, t in stored)
                lines.append(f"| `{col}` | {n_changed}/{n} | "
                             f"{'`' + stmt[0] + chr(39) + '`' if stmt else '**none**'} | "
                             f"{'yes' if has_a else '**no**'} |")  # fmt: skip
            lines.append("")
    return "\n".join(lines) + "\n"


def augmented(spec_name: str) -> tuple[DFOCISpec, DFOCISpec]:
    data = yaml.safe_load((ROOT / "reprel/dfoci" / f"{spec_name}.yaml").read_text())
    domain = data["domain"]
    move = MOVE[domain]
    new = yaml.safe_load(yaml.safe_dump(data))
    for st in new["statements"]:
        if "operator" in st and move not in st["influences"]:
            st["influences"].append(move)
    if domain == "taxi":
        new["statements"].append({"operator": "pickup(P)",
                                  "influences": ["at(P,L)", "at(taxi,L1)", move],
                                  "target": "at(P,L)"})  # fmt: skip
    return DFOCISpec.from_dict(data), DFOCISpec.from_dict(new)


def abstraction_check() -> str:
    lines = ["# Do the action edges change any D-FOCI abstraction?", "",
             "Each spec is changed as the figure is: the action (`move(Dir)` / `move(D)`) added "
             "to every operator statement, and for Taxi `pickup(P)` a statement "
             "`{at(P,L), at(taxi,L1), move(Dir)} -> at(P,L)`. `DFOCIAbstraction` projects a "
             "state onto its deduplicated patterns; `move` atoms never occur in a state, so "
             "equal non-`move` pattern sets give identical abstractions.", "",
             "| spec | operator | patterns before | after | equal apart from move | "
             "predicates kept (before = after) |", "|---|---|---|---|---|---|"]  # fmt: skip
    for spec_name in ("taxi", "office_table1", "boxworld_table1", "office", "boxworld"):
        before, after = augmented(spec_name)
        for op, parents in before.operators.items():
            fake = SimpleNamespace(name=op, spec=SimpleNamespace(roles=parents.args))
            pats = [{(p.atom, p.var_types) for p in DFOCIAbstraction(s).patterns(fake)}
                    for s in (before, after)]  # fmt: skip
            core = [{p for p in ps if p[0].pred != "move"} for ps in pats]
            preds = [sorted({p[0].pred for p in c}) for c in core]
            lines.append(
                f"| {spec_name} | {op} | {len(pats[0])} | {len(pats[1])} | "
                f"{'yes' if core[0] == core[1] else '**NO**'} | "
                f"{', '.join(preds[0])}{'' if preds[0] == preds[1] else ' **differs**'} |"
            )
    return "\n".join(lines) + "\n"


def column_values(domain: str, op: str, col: str, which: str = "now") -> Counter[Any]:
    out: Counter[Any] = Counter()
    for meta, arr in load_rows(domain, op):
        c = meta["columns"].index(col)
        for i in np.flatnonzero(arr["scope"]):
            out[meta["values"][arr[which][i]][c]] += 1
    return out


def joint_change(domain: str, op: str, a: str, b: str) -> Counter[tuple[bool, bool]]:
    out: Counter[tuple[bool, bool]] = Counter()
    for meta, arr in load_rows(domain, op):
        ca, cb = meta["columns"].index(a), meta["columns"].index(b)
        v = meta["values"]
        for i in np.flatnonzero(arr["scope"]):
            now, nxt = v[arr["now"][i]], v[arr["next"][i]]
            out[(now[ca] != nxt[ca], now[cb] != nxt[cb])] += 1
    return out


def taxi_pickup_others() -> Counter[tuple[str, bool]]:
    """Pickup actions at P's cell with P waiting: is another waiting passenger there, and is P
    picked up? Over the example transitions stored in the 2- and 3-passenger final rows."""
    out: Counter[tuple[str, bool]] = Counter()
    for folder in sorted(RAW["taxi"].glob("1d_taxi_p[23]_*")):
        with (folder / "final_pickup.pkl").open("rb") as fh:
            meta = pickle.load(fh)
        for ex in meta["examples"].values():
            if ex.action != "pickup":
                continue
            p = ex.args[0]
            at = {a.args[0]: a.args[1] for a in ex.state.atoms if a.pred == "at"}
            carried = [a.args[0] for a in ex.state.atoms if a.pred == "in"]
            done = {a.args[0] for a in ex.state.atoms if a.pred == "delivered"}
            if at.get(p) != at["taxi"] or carried:
                continue
            others = [q for q, loc in at.items() if q not in ("taxi", p) and loc == at["taxi"]
                      and q not in done]  # fmt: skip
            key = "none" if not others else (
                "lower-numbered" if any(int(q[1:]) < int(p[1:]) for q in others)
                else "higher-numbered only")  # fmt: skip
            picked = any(a.pred == "in" and a.args[0] == p for a in ex.next_state.atoms)
            out[(key, picked)] += 1
    return out


def semantics() -> str:
    lines = ["# Semantics checks on the stored rows (1d, final rows, all runs)", ""]
    agent_at = column_values("boxworld", "pick_key", "agent-at(Sensed)")
    agent_at += column_values("boxworld", "unlock", "agent-at(Sensed)")
    lines += [
        "## Box World `agent-at(X)` against `at(agent,L)`",
        "",
        "Values of `agent-at` in the rows' current states (both operators): "
        + ", ".join(f"`{k}` {v}" for k, v in agent_at.most_common()),
        "",
    ]
    for op in ("pick_key", "unlock"):
        j = joint_change("boxworld", op, "at(agent,Location)", "agent-at(Sensed)")
        lines.append(
            f"- {op}: (at(agent,L) changes, agent-at changes) -> "
            + ", ".join(f"{k}: {v}" for k, v in sorted(j.items()))
        )
    sensed = column_values("boxworld", "pick_key", "neighbor(Dir,Sensed)")
    c_vals: Counter[str] = Counter()
    for v, n in sensed.items():
        for x in v:
            c_vals[x[1]] += n
    lines += [
        "",
        "## Box World `neighbor(Dir,C)`: values of C in `neighbor(Dir,Sensed)` "
        "(pick_key rows; keys and locks appear in the `neighbor(Dir,K)` / "
        "`neighbor(Dir,Lock)` columns)",
        "",
        ", ".join(f"`{k}` {v}" for k, v in c_vals.most_common()),
        "",
    ]
    for op, col in (("pick_key", "direction(K,Dir)"), ("unlock", "direction(L,Dir)")):
        j = joint_change("boxworld", op, "at(agent,Location)", col)
        moved = j[(True, True)] + j[(True, False)]
        lines.append(
            f"- {op}: `{col}` changes in {j[(True, True)] + j[(False, True)]} of "
            f"{sum(j.values())} rows; in {j[(True, True)]} of the {moved} rows where "
            f"the agent moves; never without a move: {j[(False, True)] == 0}"
        )
    out = taxi_pickup_others()
    lines += [
        "",
        "## Taxi `pickup(P)`: another waiting passenger at the taxi's cell",
        "",
        "Pickup actions with the taxi empty at P's cell (2-3 passengers, stored example "
        "transitions of the final rows). The runs use `TaxiSetup()` defaults "
        "(`distinct_pickups=True`): no two passengers wait at one depot, so the "
        "environment's lowest-numbered rule is never reached.",
        "",
        "| other waiting passenger at the cell | P picked up | count |",
        "|---|---|---|",
    ]
    lines += [f"| {k} | {picked} | {n} |" for (k, picked), n in sorted(out.items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in (("audit.md", audit()), ("abstraction_check.md", abstraction_check()),
                       ("semantics.md", semantics())):  # fmt: skip
        (OUT / name).write_text(text)
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
