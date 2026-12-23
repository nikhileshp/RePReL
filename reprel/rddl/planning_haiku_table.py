"""Per-run tables of the Haiku proposer runs (results/<domain>/proposals): named runs run0-4 and,
for put_on and move_disk, the control runs with neutral names (control/c0-4, control/c5-9).

Nick, Dec 22: "features should not solve problem". EXCLUDED lists the candidates whose code works
out the solution step by step, decided by reading the code: they walk the smaller disks from large
to small and switch the target rod after each misplaced disk (the recursion of the standard Hanoi
solution), two levels or more. Files are kept; selection skips them. Allowed: following a relation
(blocks above X), counts, and ONE_STEP, a single fixed step (where the largest misplaced smaller
disk is, and whether the disks below it in size are off its way). GROWS: the abstract state is not
of fixed size, it gets more values with more disks.

Selection per run, among the allowed candidates (planning_propose.history): 0 unsafe with the
fewest abstract states, else the smallest share of training states in unsafe abstract states.

    python -m reprel.rddl.planning_haiku_table
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .paths import PROPOSALS, RESULTS, ZERO_SHOT
from .planning_propose import history

OUT = RESULTS / "studies/planning/haiku"
OPS = {"put_on": "blocksworld", "move_disk": "hanoi", "clear": "blocksworld", "load": "logistics",
       "deliver": "logistics"}
WALK = "walks the smaller disks, switching the target rod after each misplaced one"
NEXT = WALK + "; the action feature marks the disk that walk would move"
EXCLUDED = {  # move_disk only; (run, candidate) -> reason
    **{("run2", c): WALK for c in ("r2c0", "r2c1", "r2c2")},
    **{("run2", c): NEXT for c in ("r3c0", "r3c1", "r3c2", "r3c3")},
    **{("run3", c): WALK for c in ("r2c0", "r2c1", "r2c2", "r3c0", "r3c1", "r3c2")}}
ONE_STEP = {("run2", "r2c3"), ("run3", "r2c3"), ("run3", "r3c3"),
            *((("c6", f"r3c{k}")) for k in range(4)), *((("c7", f"r3c{k}")) for k in (0, 2))}
GROWS = {("run0", "r1c0"), *(("run1", c) for c in ("r2c0", "r2c1", "r3c0", "r3c1", "r3c2")),
         ("c9", "r1c3")}
KEYS = ("success", "optimal", "unseen")


def runs(op: str) -> dict[str, list[Path]]:
    base = RESULTS / OPS[op] / PROPOSALS
    out = {"named": [base / f"run{n}" for n in range(5)]}
    if op in ("put_on", "move_disk"):
        first = 0 if op == "put_on" else 5
        out["disguised"] = [base / "control" / f"c{n}" for n in range(first, first + 5)]
    return out


def name(h: dict) -> str:
    return f"r{h['round']}c{h['index']}"


def allowed_first(run: Path, op: str, banned: set) -> tuple[list[dict], list[dict]]:
    """The run's candidates, and the allowed ones, best first (the first is selected)."""
    hist = [h for h in history(run, op) if "error" not in h["result"]]
    return hist, [h for h in hist if op != "move_disk" or (run.name, name(h)) not in banned]


def pick(run: Path, op: str, banned: set) -> dict:
    rep = {r["candidate"]: r for r in json.loads((run / f"report_{op}.json").read_text())}
    hist, allowed = allowed_first(run, op, banned)
    h = allowed[0]
    key = (run.name, name(h))
    flags = [] if op != "move_disk" else [
        t for t, s in (("not fixed-size", GROWS), ("one-step check", ONE_STEP)) if key in s]
    return {"run": run.name, "selected": name(h), "states": h["result"]["abstract_states"],
            "unsafe": h["result"]["unsafe"], "excluded": len(hist) - len(allowed),
            "safe_allowed": sum(x["result"]["unsafe"] == 0 for x in allowed),
            "allowed": len(allowed), "flags": flags,
            "test": {t: {k: v[k] for k in KEYS} for t, v in rep[name(h)]["test"].items()}}


def main() -> int:
    fmt = lambda v: f"{v[0]:.2f} / {v[1]:.2f} ({v[2]:.2f})"  # noqa: E731
    lines = ["# Haiku runs: 5 per operator and condition, 3 rounds x 4 candidates", "",
             *__doc__.strip().split("\n\n    python")[0].split("\n")[3:], ""]
    res: dict = {}
    for op, dom in OPS.items():
        rules = json.loads((RESULTS / dom / ZERO_SHOT / f"{dom}_{op}.json").read_text())["methods"]["rules"]
        for cond, dirs in runs(op).items():
            versions = {"": set(EXCLUDED)}
            if op == "move_disk":
                versions |= {" before the exclusion": set()} if cond == "named" else {}
                versions |= {
                             " with one-step checks excluded too": set(EXCLUDED) | ONE_STEP}
            for tag, banned in versions.items():
                rows = [pick(d, op, banned) for d in dirs]
                sets = list(rows[0]["test"])
                mean = {t: [float(np.mean([r["test"][t][k] for r in rows])) for k in KEYS]
                        for t in sets}
                res[f"{op}/{cond}{tag}"] = {"rows": rows, "mean": mean}
                lines += [f"## {op} ({dom}), {cond}{tag}: "
                          f"{sum(r['unsafe'] == 0 for r in rows)}/5 runs with 0 unsafe", "",
                          "| run | selected | states | unsafe | safe / allowed / excluded | "
                          + " | ".join(f"{t} success / optimal length (unseen)" for t in sets)
                          + " | flags |", "|---" * (6 + len(sets)) + "|"]
                for r in rows:
                    lines.append(f"| {r['run']} | {r['selected']} | {r['states']} | {r['unsafe']} | "
                                 f"{r['safe_allowed']} / {r['allowed']} / {r['excluded']} | "
                                 + " | ".join(fmt([r["test"][t][k] for k in KEYS]) for t in sets)
                                 + f" | {', '.join(r['flags'])} |")
                lines.append("| mean | | | | | " + " | ".join(fmt(mean[t]) for t in sets) + " | |")
                lines += [f"| no LLM (rules) | | {rules['abstract_states']} | {rules['unsafe']} | | "
                          + " | ".join(fmt([rules["test"][t][k] for k in KEYS]) for t in sets)
                          + " | |", ""]
    lines += ["## Excluded candidates (move_disk)", "",
              "| run | candidate | states (unsafe) | disks6 / disks7 success | feature | why |",
              "|---|---|---|---|---|---|"]
    for (run, c), why in EXCLUDED.items():
        d = RESULTS / "hanoi" / PROPOSALS / run
        h = next(h for h in history(d, "move_disk") if name(h) == c)
        r = next(r for r in json.loads((d / "report_move_disk.json").read_text())
                 if r["candidate"] == c)
        t = r["test"]
        lines.append(f"| {run} | {c} | {r['abstract_states']} ({r['unsafe']}) | "
                     f"{t['disks6']['success']:.2f} / {t['disks7']['success']:.2f} | "
                     f"{', '.join(f['name'] for f in h['cand']['phi'])} | {why} |")
    lines += ["", "Fed back: in run2 and run3 the excluded round-2 candidates were in the round-3 prompt "
              "(feature names, sizes and unsafe counts, never their code; in run3 also the failure "
              "examples of chain3), so round 3 may have been influenced. No other run had an "
              "excluded candidate.", ""]
    (OUT / "table.json").write_text(json.dumps(res, indent=1))
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
