"""Table of the 5 Haiku runs per operator (results/rddl_planning/haiku), with the Hanoi flags.

Selected = the proposer loop's own order (planning_propose.history): 0 unsafe with the fewest
abstract states, else the smallest share of training states in unsafe abstract states.

Hanoi flags (kept, not dropped), read off the feature code:
  solver    walks the smaller disks from large to small and switches the target rod after each
            misplaced disk: the recursion of the standard solution
  +disk     and psi also marks the disk that recursion would move next
  layout    lists the rod of each smaller disk (no recursion; grows with the disks)

    python -m reprel.rddl.planning_haiku_table
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .planning_propose import history

OUT = Path("results/rddl_planning")
OPS = {"put_on": "blocksworld", "move_disk": "hanoi", "clear": "blocksworld", "load": "logistics",
       "deliver": "logistics"}
SWITCH = re.compile(r"^\s*(target|T|goal|tgt|cur_target|want|t)\s*=\s*(?!P\[)", re.M)


def recursion(code: str) -> bool:
    """A loop that reassigns its target rod while it walks the disks."""
    loops = re.findall(r"^( *)(?:while|for)\b.*\n((?:\1 +.*\n?|\s*\n)+)", code + "\n", re.M)
    return any(SWITCH.search(body) and "!=" in body and "size" in code for _i, body in loops)


def flag(cand: dict) -> str:
    phi = any(recursion(f["code"]) for f in cand.get("phi", []))
    psi = any(recursion(f["code"]) for f in cand.get("psi", []))
    if phi or psi:
        return "solver+disk" if psi else "solver"
    names = " ".join(f["name"] for f in cand.get("phi", []))
    return "layout" if re.search(r"roles\d|layout|positions|vector", names) else ""


def main() -> int:
    lines, res = ["# Haiku runs: 5 per operator, 3 rounds x 4 candidates", "",
                  *__doc__.strip().split("\n\n")[1].split("\n"), ""], {}
    for op, dom in OPS.items():
        rules = json.loads((OUT / f"{dom}_{op}.json").read_text())["methods"]["rules"]
        rows, flags = [], {}
        for n in range(5):
            run = OUT / "haiku" / f"run{n}"
            h = history(run, op)
            rep = {r["candidate"]: r for r in json.loads((run / f"report_{op}.json").read_text())}
            s, r = h[0], h[0]["result"]
            name = f"r{s['round']}c{s['index']}"
            rows.append({"run": n, "selected": name, "states": r["abstract_states"],
                         "unsafe": r["unsafe"], "safe_candidates": sum(
                             x["result"].get("unsafe") == 0 for x in h),
                         "test": {t: {k: v[k] for k in ("success", "optimal", "unseen")}
                                  for t, v in rep[name]["test"].items()}})
            if op == "move_disk":
                rows[-1]["flag"] = flag(s["cand"])
                for x in h:
                    flags[f"run{n} r{x['round']}c{x['index']}"] = (
                        flag(x["cand"]), x["result"].get("abstract_states"), x["result"].get("unsafe"))
        sets = list(rows[0]["test"])
        mean = {t: [float(np.mean([r["test"][t][k] for r in rows])) for k in
                    ("success", "optimal", "unseen")] for t in sets}
        res[op] = {"rows": rows, "mean": mean, "flags": flags,
                   "rules": {"states": rules["abstract_states"], "unsafe": rules["unsafe"],
                             "test": {t: [rules["test"][t][k] for k in ("success", "optimal", "unseen")]
                                      for t in sets}}}
        fmt = lambda v: f"{v[0]:.2f} / {v[1]:.2f} ({v[2]:.2f})"  # noqa: E731
        lines += [f"## {op} ({dom}): {sum(r['unsafe'] == 0 for r in rows)}/5 runs reach 0 unsafe", "",
                  "| run | selected | states | unsafe | safe candidates | "
                  + " | ".join(f"{t} success / optimal length (unseen)" for t in sets) + " | flag |",
                  "|---" * (6 + len(sets)) + "|"]
        for r in rows:
            lines.append(f"| {r['run']} | {r['selected']} | {r['states']} | {r['unsafe']} | "
                         f"{r['safe_candidates']}/12 | " + " | ".join(
                             fmt([r["test"][t][k] for k in ("success", "optimal", "unseen")])
                             for t in sets) + f" | {r.get('flag', '')} |")
        lines += ["| mean | | | | | " + " | ".join(fmt(mean[t]) for t in sets) + " | |",
                  f"| no LLM (rules) | | {rules['abstract_states']} | {rules['unsafe']} | | "
                  + " | ".join(fmt(res[op]["rules"]["test"][t]) for t in sets) + " | |", ""]
        if flags:
            lines += ["Flagged candidates (states, unsafe): " + "; ".join(
                f"{k} {v[0]} ({v[1]}, {v[2]})" for k, v in flags.items() if v[0]), ""]
    (OUT / "haiku" / "table.json").write_text(json.dumps(res, indent=1))
    (OUT / "haiku" / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
