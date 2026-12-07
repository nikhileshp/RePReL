"""Tables of the sweep follow-ups (README 3c), from the stored records. No run, no LLM call.

- patience3 next to the sweep's rule: missing edges, rounds, the last round's log (rows,
  distinct (ground state, action) pairs);
- round0_largest (a) and rewardparent (a)+(b), 1b, per run against 1g of the sweep (the
  same seed and budget): missing edges;
- 1c: ties seen and left open (as in the sweep), LLM picks of the final candidates graded
  against the simulator check (right: the chosen variable is a true parent of the
  target), their status (confirmed / replaced / unconfirmed), tie-break calls, rounds;
- the reference rows retrained with the fitted schedule.

Per-run numbers come from ``dynabs_exp1_sweep.of_run``. Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_followups.py
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from dynabs_exp1_edges import setting_of
from dynabs_exp1_starts import dbn_target
from dynabs_exp1_sweep import KEYS, med, of_run

EXP = Path("results/dynabs/exp1")
SWEEP = EXP / "sweep"
FOLLOW = EXP / "followups"
BUDGETS = (10_000, 25_000)
SETTINGS = ("taxi_p2", "taxi_p3")


def runs_of(folder: Path) -> list[dict[str, Any]]:
    return [of_run(json.loads(p.read_text()), folder)
            for p in sorted((folder / "runs").glob("*.json"))]  # fmt: skip


def picks_of(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The LLM picks of the final candidates, graded against the simulator check."""
    key = json.loads((KEYS / f"{setting_of(record)}.json").read_text())["operators"]
    found = []
    for op, index in record["rounds"][-1]["best"].items():
        truth = {dbn_target(t): set(p) for t, p in key[op]["true_parents"].items()}
        for pick in record["candidates"][op][index]["picks"]:
            found.append({"operator": op, "target": pick["target"], "chosen": pick["chosen"],
                          "candidates": pick["candidates"], "status": pick["status"],
                          "right": pick["chosen"] in truth.get(pick["target"], set())})  # fmt: skip
    return found


def patience_table(sweep: dict[int, list[dict]], follow: dict[int, list[dict]]) -> list[str]:
    lines = ["## 1. patience3 next to the sweep's rule", "",
             "| setting | steps per round | cond. | rule | missing at end (total; runs with "
             "any) | rounds (median; range) | last log: rows, median | last log: (ground "
             "state, action) pairs, median | success, fitted, median |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for setting in SETTINGS:
        for budget in BUDGETS:
            for condition in ("1b", "1g"):
                for rule, data in (("stop at the first quiet round", sweep),
                                   ("patience 3, cap 10", follow)):  # fmt: skip
                    rs = [r for r in data[budget]
                          if r["setting"] == setting and r["condition"] == condition]  # fmt: skip
                    rounds = [r["rounds"] for r in rs]
                    lines.append(
                        f"| {setting} | {budget:,} | {condition} | {rule} | "
                        f"{sum(r['missing'] for r in rs)}; {sum(r['missing'] > 0 for r in rs)} "
                        f"| {med(rounds)}; {min(rounds)}-{max(rounds)} | "
                        f"{med([r['last_rows'] for r in rs])} | "
                        f"{med([r['last_pairs'] for r in rs])} | "
                        f"{med([r['success_fitted'] for r in rs])} |"
                    )
    return lines


def start_table(sweep: dict[int, list[dict]], variants: dict[str, dict[int, list[dict]]]
                ) -> list[str]:  # fmt: skip
    names = list(variants)
    lines = ["## 2. Round-0 choice (a) and the prompt variant (a)+(b), per run", "",
             "Missing edges at the end. 1b and 1g: the sweep's runs (stop at the first quiet "
             "round); the variants use the same rule.", "",
             "| setting | steps per round | seed | generation | 1g | 1b | "
             + " | ".join(names) + " |", "|---" * (6 + len(names)) + "|"]  # fmt: skip
    for setting in SETTINGS:
        for budget in BUDGETS:
            for seed in range(3000, 3005):
                def one(rs: list[dict], condition: str, setting: str = setting,
                        seed: int = seed) -> str:  # fmt: skip
                    hit = [r for r in rs if r["setting"] == setting and r["seed"] == seed
                           and r["condition"] == condition]  # fmt: skip
                    return str(hit[0]["missing"]) if hit else "-"

                cells = [one(variants[n].get(budget, []), "1b") for n in names]
                lines.append(f"| {setting} | {budget:,} | {seed} | {seed % 3} | "
                             f"{one(sweep[budget], '1g')} | {one(sweep[budget], '1b')} | "
                             + " | ".join(cells) + " |")  # fmt: skip
    return lines


def tiebreak_table(folder: Path) -> list[str]:
    lines = ["## 3. 1c (LLM tie-break)", "",
             "Ties are non-singleton conflict sets.", "",
             "| setting | steps per round | runs | non-singleton conflict sets seen / left "
             "open | LLM picks: right / wrong | confirmed / replaced / unconfirmed | "
             "tie-break calls (unreadable) | rounds (median; range) | missing at end | 1b at "
             "the same budget: non-singleton conflict sets seen / left open, missing |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    detail = ["", "Picks (final candidates):", ""]
    for budget in BUDGETS:
        sub = folder / f"steps_{budget}"
        if not (sub / "runs").exists():
            continue
        records = [json.loads(p.read_text()) for p in sorted((sub / "runs").glob("*.json"))]
        numbers = {r["run"]: of_run(r, sub) for r in records}
        base = {(r["setting"], r["seed"]): r for r in runs_of(SWEEP / f"steps_{budget}")
                if r["condition"] == "1b"}  # fmt: skip
        for setting in SETTINGS:
            these = [r for r in records if setting_of(r) == setting]
            if not these:
                continue
            ns = [numbers[r["run"]] for r in these]
            picks = [p for r in these for p in picks_of(r)]
            status = Counter(p["status"] for p in picks)
            calls = sum((r["tie_breaker"] or {}).get("calls", 0) for r in these)
            unreadable = sum(len((r["tie_breaker"] or {}).get("unreadable", [])) for r in these)
            rounds = [n["rounds"] for n in ns]
            b = [base[(setting, n["seed"])] for n in ns]
            lines.append(
                f"| {setting} | {budget:,} | {len(these)} | "
                f"{sum(n['ties_seen'] for n in ns)} / {sum(n['ties_open'] for n in ns)} | "
                f"{sum(p['right'] for p in picks)} / {sum(not p['right'] for p in picks)} | "
                f"{status['confirmed']} / {status['replaced']} / {status['unconfirmed']} | "
                f"{calls} ({unreadable}) | {med(rounds)}; {min(rounds)}-{max(rounds)} | "
                f"{sum(n['missing'] for n in ns)} | {sum(x['ties_seen'] for x in b)} / "
                f"{sum(x['ties_open'] for x in b)}, {sum(x['missing'] for x in b)} |"
            )
            for r in these:
                for p in picks_of(r):
                    detail.append(f"- {r['run']} {p['operator']}: {p['target']} <- "
                                  f"{p['chosen']} of {p['candidates']}: "
                                  f"{'right' if p['right'] else 'wrong'}, {p['status']}")
    return lines + detail


def reference_table() -> list[str]:
    lines = ["## 4. Reference rows, fitted schedule", "",
             "| abstraction | passengers | runs | success with the domain's schedule (min / "
             "median / max) | with the fitted schedule (min / median / max) |",
             "|---|---|---|---|---|"]  # fmt: skip
    for name, label in (("dfoci", "hand-written D-FOCI"), ("none", "full ground state")):
        for n in (1, 2, 3):
            files = sorted((EXP / "reference_fitted").glob(f"{name}_taxi_p{n}_*.json"))
            if not files:
                continue
            rs = [json.loads(f.read_text()) for f in files]
            dom = [r["domain_schedule_success"] for r in rs]
            fit = [r["final_success"] for r in rs]
            lines.append(f"| {label} | {n} | {len(rs)} | {min(dom)} / "
                         f"{statistics.median(dom)} / {max(dom)} | {min(fit)} / "
                         f"{statistics.median(fit)} / {max(fit)} |")  # fmt: skip
    return lines


def main() -> int:
    sweep = {b: runs_of(SWEEP / f"steps_{b}") for b in BUDGETS}
    lines = ["# Sweep follow-ups (README 3c)", "",
             "Taxi 2 and 3 passengers, seeds 3000-3004. Definitions in "
             "`scripts/dynabs_exp1_followups.py` and `scripts/dynabs_exp1_sweep.py`.", ""]
    patience = FOLLOW / "patience3"
    if patience.exists():
        lines += patience_table(sweep, {b: runs_of(patience / f"steps_{b}") for b in BUDGETS})
        lines.append("")
    variants = {}
    for name, label in (("round0_largest", "(a) round 0: largest kept set"),
                        ("rewardparent", "(a)+(b) prompt variant")):  # fmt: skip
        folder = FOLLOW / name
        if folder.exists():
            variants[label] = {b: runs_of(folder / f"steps_{b}") for b in BUDGETS
                               if (folder / f"steps_{b}" / "runs").exists()}  # fmt: skip
    if variants:
        lines += start_table(sweep, variants) + [""]
    if (FOLLOW / "1c").exists():
        lines += tiebreak_table(FOLLOW / "1c") + [""]
    if (EXP / "reference_fitted").exists():
        lines += reference_table() + [""]
    (FOLLOW / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
