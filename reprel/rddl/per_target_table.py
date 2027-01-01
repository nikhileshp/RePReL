"""results/studies/per_target/TABLE.md from the saved comparisons (``per_target``)."""

from __future__ import annotations

import json

from .per_target import HOME, OPS


def names(cols) -> str:  # noqa: ANN001
    return ", ".join(f"`{c}`" for c in cols) or "none"


def side(cur: dict, new: dict) -> str:
    extra = [c for c in new["phi"] + new["psi"] if c not in cur["phi"] + cur["psi"]]
    gone = [c for c in cur["phi"] + cur["psi"] if c not in new["phi"] + new["psi"]]
    out = [*(["+ " + names(extra)] if extra else []), *(["- " + names(gone)] if gone else [])]
    return "; ".join(out) or "the same predicates"


def table() -> None:
    found = {o: json.loads((HOME / f"{o[0]}_{o[1]}.json").read_text()) for o in OPS
             if (HOME / f"{o[0]}_{o[1]}.json").exists()}
    lines = ["| operator | equals the prompt | states, current | per target, with applicable "
             "actions | states, unsafe | merges | per target, reward and outcome only | states, "
             "unsafe |", "|" + "---|" * 8]
    for (d, o), r in found.items():
        c, a, b = (r[k] for k in ("current", "per_target_applicable", "per_target"))
        lines.append(f"| {d}/{o} | {'yes' if c['equals_prompt'] else 'NO'} | {c['states']} | "
                     f"{side(c, a)} | {a['states']}, {a['unsafe']} | "
                     f"{a['merges']['states and actions']} | {side(c, b)} | "
                     f"{b['states']}, {b['unsafe']} |")
    lines += ["", "## Where the prompt's state predicates come from", "",
              "| operator | found by the whole-set test | added by the last step across maps | "
              "per target with pairs across maps, instead of the last step | states | merges |",
              "|" + "---|" * 6]
    for (d, o), r in found.items():
        c, f = r["current"], HOME / "across" / f"{d}_{o}.json"
        last = [x for x in c["phi"] if x not in c["refined_phi"]]
        row = [names(c["refined_phi"]), names(last), "as above", "", ""]
        if f.exists():
            a = json.loads(f.read_text())
            row[2:] = [side(c, a), str(a["states"]), a["merges"]["states"]]
        lines.append(f"| {d}/{o} | " + " | ".join(row) + " |")
    lines += ["", "## Edges of the per-target test, with applicable actions", ""]
    for (d, o), r in found.items():
        lines += [f"**{d}/{o}**", ""]
        for t, e in r["per_target_applicable"]["edges"].items():
            left = f" ({e['unexplained_rows']} transitions unexplained)" * bool(
                e["unexplained_rows"])
            lines.append(f"- {t}: {names(e['parents'])}{left}")
        lines.append("")
    (HOME / "TABLE.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    table()
