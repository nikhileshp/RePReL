# ruff: noqa: E501
"""Prompt v2 against the stored prompts (plan/2026-12-10-prompt-v2.md), from stored files only.

Part A, generations. Every candidate (3 generations x 3) of every operator of Taxi, Office and
Box World, old (the generations the runs use: Taxi ``llama3.3-70b``, Office and Box World
``llama3.3-70b-rewardparent``; Taxi ``llama3.3-70b-rewardparent`` as an extra row) and new
(``llama3.3-70b-v2``), scored separately for R/beta (targets ``reward``, ``terminated``) and
for transitions (every other target):
- answer key (Taxi: ``keys/taxi_p1.json``, the same true parents as p2 and p3; Office):
  correct / missing / extra parent edges per candidate, the action left out (the key has no
  action parent); ``terminated`` is scored against the key's ``done``;
- D-FOCI by name (``scripts/dynabs_dfoci_recall.py``: ``dfoci_edges``, ``score``): recall and
  extra edges per candidate;
- reward parents: candidates with both positional parents, and with the operator's own effect
  (the plan's lists).

Part B, LLM only (no refinement) under the replay control: final success, steps to the first
success >= 0.9 and area under the success curve (``scripts/dynabs_replay_compare.py``), old
(``exp1/replay_control/llm_*``) against new (``exp1/replay_control_llm_v2``; Office with
random items in ``.../office_random``), median [min-max] over seeds 3000-3009.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_prompt_compare.py

Writes ``results/dynabs/prompt_audit/stage3.md`` and ``stage3_candidates.csv``.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from dynabs_dfoci_recall import OPS, canon, dfoci_edges, score
from dynabs_matched_budget import BUDGETS
from dynabs_replay_compare import area, first_reach

LLM = Path("results/dynabs/exp1/llm")
OUT = Path("results/dynabs/prompt_audit")
NEW = "llama3.3-70b-v2"
SETS = {"taxi": [("old (exp1, used by runs)", "llama3.3-70b"),
                 ("old (rewardparent)", "llama3.3-70b-rewardparent"), ("new (v2)", NEW)],
        "office": [("old (rewardparent, used by runs)", "llama3.3-70b-rewardparent"),
                   ("new (v2)", NEW)],
        "boxworld": [("old (rewardparent, used by runs)", "llama3.3-70b-rewardparent"),
                     ("new (v2)", NEW)]}  # fmt: skip
KEYS = {"taxi": "taxi_p1", "office": "office"}
POSITIONAL = {("taxi", "pickup"): ("at(P,Location)", "at(taxi,Location)"),
              ("taxi", "drop"): ("at(taxi,Location)", "dest(P,Location)"),
              ("office", "pickup"): ("at(X,Location)", "at(agent,Location)"),
              ("office", "deliver"): ("at(agent,Location)", "at(X,Location)"),
              ("boxworld", "pick_key"): ("at(K,Location)", "at(agent,Location)"),
              ("boxworld", "unlock"): ("at(L,Location)", "at(agent,Location)")}  # fmt: skip
OWN_EFFECT = {("taxi", "pickup"): "in(P,taxi)", ("taxi", "drop"): "delivered(P)",
              ("office", "pickup"): "with(X)", ("office", "deliver"): "delivered(X)",
              ("boxworld", "pick_key"): "own(K)", ("boxworld", "unlock"): "open(L)"}  # fmt: skip
RB = ("reward", "terminated")
SETTINGS = ("taxi_p1", "taxi_p2", "taxi_p3", "office", "office_random", "boxworld")


def candidates(folder: str, domain: str, op: str) -> list[tuple[str, dict[str, list[str]]]]:
    """(name, parents) of every stored candidate; empty when the folder has none."""
    found = []
    for g in range(3):
        for path in sorted((LLM / folder / "starts" / domain / f"g{g}" / op).glob("candidate_*.json")):
            found.append((f"g{g}/{path.stem}", json.loads(path.read_text())["parents"]))
    return found


def key_edges(domain: str, op: str) -> set[tuple[str, str]] | None:
    if domain not in KEYS:
        return None
    parents = json.loads(Path(f"results/dynabs/exp1/keys/{KEYS[domain]}.json").read_text())["operators"][op]["true_parents"]
    edges = set()
    for target, ps in parents.items():
        name = {"reward": "reward", "done": "terminated"}.get(target, target.removeprefix("next:"))
        edges |= {(p, name) for p in ps}
    return edges


def versus(ref: set[tuple[str, str]], ours: set[tuple[str, str]]) -> dict[str, int]:
    return {"correct": len(ref & ours), "missing": len(ref - ours), "extra": len(ours - ref)}


def part_a() -> tuple[list[str], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for domain, sets in SETS.items():
        for op in OPS[domain]:
            key = key_edges(domain, op)
            ref = set(dfoci_edges(domain, op))
            role = OPS[domain][op][0]
            pos, own = POSITIONAL[(domain, op)], OWN_EFFECT[(domain, op)]
            for label, folder in sets:
                for name, parents in candidates(folder, domain, op):
                    edges = {(p, t) for t, ps in parents.items() for p in ps}
                    row: dict[str, Any] = {"domain": domain, "operator": op, "set": label,
                                           "folder": folder, "candidate": name}  # fmt: skip
                    for part, keep in (("rb", lambda t: t in RB), ("tr", lambda t: t not in RB)):
                        mine = {e for e in edges if keep(e[1]) and e[0] != "action"}
                        if key is not None:
                            for k, v in versus({e for e in key if keep(e[1])}, mine).items():
                                row[f"key_{part}_{k}"] = v
                        canon_edges = {(canon(p), canon(t)) for p, t in edges if keep(t)}
                        canon_ref = {e for e in ref if (e[1] in ("R", "beta")) == (part == "rb")}
                        s = score(canon_ref, canon_edges, role, with_rb=True)
                        row[f"dfoci_{part}_recall"] = round(s["recall"], 3) if canon_ref else None
                        row[f"dfoci_{part}_extra"] = s["n_extra"]
                    reward = set(parents.get("reward", []))
                    row["reward_parents"] = " ".join(sorted(reward))
                    row["reward_has_positional"] = all(p in reward for p in pos)
                    row["reward_has_own_effect"] = own in reward
                    row["reward_action_only"] = reward <= {"action"}
                    rows.append(row)
    lines = ["## Part A. Generations, per operator (9 candidates per set)", "",
             "Means per candidate. Key: parent edges, action left out; `terminated` against the key's `done`. "
             "D-FOCI: by name (D-FOCI's R_o/beta parents are next-step effect variables). Box World has no key.", ""]
    head = ("| domain | operator | set | n | key R/β correct / missing / extra | key transitions correct / missing / extra "
            "| D-FOCI R/β recall / extra | D-FOCI transitions recall / extra | reward ⊇ both positional | own effect in reward | reward = action only |")
    lines += [head, "|" + "---|" * 11]
    for domain, sets in SETS.items():
        for op in OPS[domain]:
            for label, _ in sets:
                sel = [r for r in rows if r["domain"] == domain and r["operator"] == op and r["set"] == label]
                if not sel:
                    lines.append(f"| {domain} | {op} | {label} | 0 | not generated yet | | | | | | |")
                    continue
                m = lambda k, sel=sel: (f"{statistics.mean(r[k] for r in sel):.2f}"  # noqa: E731
                                        if sel[0].get(k) is not None else "—")
                key = lambda part, m=m, sel=sel: (f"{m(f'key_{part}_correct')} / {m(f'key_{part}_missing')} / {m(f'key_{part}_extra')}"  # noqa: E731
                                         if f"key_{part}_correct" in sel[0] else "—")
                c = lambda k, sel=sel: f"{sum(r[k] for r in sel)}/{len(sel)}"  # noqa: E731
                lines.append(f"| {domain} | {op} | {label} | {len(sel)} | {key('rb')} | {key('tr')} | "
                             f"{m('dfoci_rb_recall')} / {m('dfoci_rb_extra')} | {m('dfoci_tr_recall')} / {m('dfoci_tr_extra')} | "
                             f"{c('reward_has_positional')} | {c('reward_has_own_effect')} | {c('reward_action_only')} |")
    return lines, rows


def llm_only(folder: Path, setting: str) -> list[dict[str, Any]]:
    name = "office" if setting == "office_random" else setting
    if setting == "office_random":
        folder = folder / "office_random"
    found = []
    for seed in range(3000, 3010):
        path = folder / f"llm_{name}_{seed}.json"
        if path.exists():
            r = json.loads(path.read_text())
            curve = [(e["steps"], e["success"]) for e in r["evaluations"]]
            found.append({"final": curve[-1][1], "reach": first_reach(curve),
                          "area": area(curve, BUDGETS[name])})  # fmt: skip
    return found


def fmt(vals: list[float], d: int = 2, scale: float = 1.0) -> str:
    if not vals:
        return "—"
    v = [x / scale for x in vals]
    return f"{statistics.median(v):.{d}f} [{min(v):.{d}f}–{max(v):.{d}f}]"


def part_b() -> list[str]:
    lines = ["", "## Part B. LLM only (candidate 0 of g<seed mod 3>, no refinement) under the replay control", "",
             "| setting | prompt | runs | final success | reached 0.9 | steps to 0.9 (K) | area |", "|---|---|---|---|---|---|---|"]
    for setting in SETTINGS:
        for label, folder in (("old", Path("results/dynabs/exp1/replay_control")),
                              ("new (v2)", Path("results/dynabs/exp1/replay_control_llm_v2"))):
            runs = llm_only(folder, setting)
            got = [r["reach"] for r in runs if r["reach"] is not None]
            lines.append(f"| {setting} | {label} | {len(runs)} | {fmt([r['final'] for r in runs])} | "
                         f"{len(got)}/{len(runs)} | {fmt(got, 0, 1000)} | {fmt([r['area'] for r in runs])} |")
    return lines


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines_a, rows = part_a()
    text = ["# Prompt audit, stage 3: old against new generations, and LLM only", "",
            "Script: `scripts/dynabs_prompt_compare.py`; plan and predictions: `plan/2026-12-10-prompt-v2.md`.", "",
            *lines_a, *part_b()]
    (OUT / "stage3.md").write_text("\n".join(text) + "\n")
    with (OUT / "stage3_candidates.csv").open("w", newline="") as f:
        fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
