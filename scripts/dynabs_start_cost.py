"""Cost of each start, PDDL-start summary, and Office with random items (stored runs only).

Reads the run records of the Table 2 protocol (warm start C, rounds and final training of
100,000 steps, domain schedule):

- empty start (1g) and LLM start (1d): ``results/dynabs/exp1/warm_c/runs``;
- PDDL start (1p): ``results/dynabs/pddl_start/runs``;
- Office with random items (1g, 1d): ``results/dynabs/office_random/runs``.

Per run:

- the abstraction A_r of round r: the kept set (``DBN.kept``) of the DBN each operator trains on
  (``trained_on``); A_n: the final kept sets. m = the first round with A_m = ... = A_n; *steps
  to the final abstraction* = environment steps of rounds 0..m-1 (0 if the start is final);
- *rounds*: rounds the loop ran (the last one changed nothing);
- *steps to 0.9*: environment steps, every round and the final training in order, at the first
  evaluation with success >= 0.9 (``None`` if never);
- *final success*: the last evaluation of the final training;
- Office: in which round's update ``at(X,Location) -> with(X)'`` (pickup) was first present in
  the DBN after the update (-1: in the starting DBN), and whether the final DBN has it.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_start_cost.py [--out results/dynabs/start_cost]
Writes ``<out>/runs.csv``, ``<out>/summary.md``. Office with random items: the domain's
configuration is read from each record (``domain_config.random_items``) and checked.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from dynabs_problems import make_problem

from reprel.abstraction.dbn import make_dbn

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    ("1g", False): ROOT / "results/dynabs/exp1/warm_c/runs",
    ("1d", False): ROOT / "results/dynabs/exp1/warm_c/runs",
    ("1p", False): ROOT / "results/dynabs/pddl_start/runs",
    ("1g", True): ROOT / "results/dynabs/office_random/runs",
    ("1d", True): ROOT / "results/dynabs/office_random/runs",
}
START = {"1g": "empty", "1d": "LLM", "1p": "PDDL"}
SETTINGS = ("taxi_p1", "taxi_p2", "taxi_p3", "office", "boxworld")
EDGE = ("pickup", "at(X,Location)", "with(X)")
OUT = ROOT / "results/dynabs/start_cost"

_NODES: dict[tuple[str, int], Any] = {}


def node_sets(domain: str, passengers: int) -> Any:
    key = (domain, passengers)
    if key not in _NODES:
        _NODES[key] = make_problem(domain, passengers).node_sets()
    return _NODES[key]


def kept_of(
    record: dict[str, Any], parents: dict[str, dict[str, Any]]
) -> dict[str, frozenset[str]]:
    """Operator -> kept set of the DBNs ``parents`` (operator -> stored DBN)."""
    nodes = node_sets(record["domain"], record["passengers"] or 1)
    return {op: make_dbn(nodes[op], dbn["parents"]).kept() for op, dbn in parents.items()}


def setting(record: dict[str, Any]) -> str:
    return f"taxi_p{record['passengers']}" if record["domain"] == "taxi" else record["domain"]


def first_success(record: dict[str, Any], level: float = 0.9) -> int | None:
    offset = 0
    for rnd in record["rounds"]:
        for e in rnd["evaluations"]:
            if e["success"] >= level:
                return int(offset + e["steps"])
        offset += rnd["steps"]
    for e in record["final_training"]["evaluations"]:
        if e["success"] >= level:
            return int(offset + e["steps"])
    return None


def edge_round(record: dict[str, Any]) -> tuple[int | None, bool]:
    """(round whose update first gave pickup the edge, -1 = in the start; final has it)."""
    op, parent, target = EDGE
    first = record["rounds"][0]["trained_on"][op]["parents"]
    if parent in first.get(target, []):
        found: int | None = -1
    else:
        found = None
        for rnd in record["rounds"]:
            after = rnd["candidates"][op][rnd["best"][op]]["after"]["parents"]
            if parent in after.get(target, []):
                found = rnd["round"]
                break
    final = parent in record["final"][op]["dbn"]["parents"].get(target, [])
    return found, final


def one(record: dict[str, Any]) -> dict[str, Any]:
    rounds = record["rounds"]
    trained = [kept_of(record, {op: d for op, d in r["trained_on"].items()}) for r in rounds]
    final = kept_of(record, {op: f["dbn"] for op, f in record["final"].items()})
    seq = [*trained, final]
    m = len(seq) - 1
    while m > 0 and seq[m - 1] == final:
        m -= 1
    final_train = record["final_training"]
    row = {
        "setting": setting(record), "start": START[record["condition"]],
        "random_items": bool(record.get("domain_config", {}).get("random_items", False)),
        "seed": record["seed"], "rounds": len(rounds),
        "last_change_round": m - 1,
        "steps_to_final_abstraction": sum(r["steps"] for r in rounds[:m]),
        "round_steps": sum(r["steps"] for r in rounds),
        "total_steps": sum(r["steps"] for r in rounds) + final_train["evaluations"][-1]["steps"],
        "steps_to_0.9": first_success(record),
        "final_success": final_train["evaluations"][-1]["success"],
        "final_schedule": final_train.get("schedule"),
        "warm_start": (record["settings"] or {}).get("warm_start"),
        "kept": "; ".join(f"{op}: {', '.join(sorted(k))}" for op, k in sorted(final.items())),
    }  # fmt: skip
    if record["domain"] == "office":
        row["edge_round"], row["edge_final"] = edge_round(record)
    return row


def records(condition: str, random_items: bool) -> Iterable[dict[str, Any]]:
    folder = SOURCES[(condition, random_items)]
    for path in sorted(folder.glob(f"{condition}_*.json")):
        rec = json.loads(path.read_text())
        if random_items and rec["domain"] != "office":
            continue
        got = bool(rec.get("domain_config", {}).get("random_items", False))
        if got != random_items:
            raise ValueError(f"{path}: random_items is {got}, expected {random_items}")
        yield rec


def spread(values: list[Any]) -> str:
    """Median (min to max) of numbers; ``None`` entries are counted as not reached."""
    got = [v for v in values if v is not None]
    if not values:
        return "-"
    miss = len(values) - len(got)
    if not got:
        return f"not reached ({miss}/{len(values)})"
    text = f"{statistics.median(got):,.0f}" if max(got) > 1 else f"{statistics.median(got):.2f}"
    lo, hi = min(got), max(got)
    rng = f"{lo:,.0f} to {hi:,.0f}" if max(got) > 1 else f"{lo:.2f} to {hi:.2f}"
    text += f" ({rng})"
    if miss:
        text += f"; not reached in {miss}/{len(values)}"
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    rows = [one(r) for (c, rnd) in SOURCES for r in records(c, rnd)]
    for r in rows:
        if r["warm_start"] != "offline" or r["final_schedule"] != "domain":
            raise ValueError(f"{r['setting']} {r['start']} {r['seed']}: not the Table 2 protocol")
    args.out.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k)
                    if k in rows[-1] else 99)  # fmt: skip
    with (args.out / "runs.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Cost of each start (Table 2 protocol; median (min to max) over seeds)", "",
             "Steps are environment steps, every round and the final training counted in order. "
             "*To final abstraction*: steps of the rounds before the abstraction last changed. "
             "*To 0.9*: first evaluation with success >= 0.9. Script "
             "`scripts/dynabs_start_cost.py`; per run `runs.csv`.", "",
             "| Setting | Start | Runs | Rounds | To final abstraction | To 0.9 | Final success |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for rnd in (False, True):
        for s in SETTINGS:
            for start in ("empty", "LLM", "PDDL"):
                cell = [r for r in rows if r["setting"] == s and r["start"] == start
                        and r["random_items"] == rnd]  # fmt: skip
                if not cell:
                    continue
                name = s + (" (random items)" if rnd else "")
                lines.append(
                    f"| {name} | {start} | {len(cell)} | {spread([r['rounds'] for r in cell])} | "
                    f"{spread([r['steps_to_final_abstraction'] for r in cell])} | "
                    f"{spread([r['steps_to_0.9'] for r in cell])} | "
                    f"{spread([r['final_success'] for r in cell])} |")  # fmt: skip
    office = [r for r in rows if r["setting"] == "office"]
    if office:
        lines += ["", "## Office: `at(X,Location) -> with(X)'` in pickup", "",
                  "Round: the update after which the edge is first in the DBN (-1: in the start).",
                  "",
                  "| Items | Start | Runs | In the start | Added (round: runs) | In final DBN |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for rnd in (False, True):
            for start in ("empty", "LLM", "PDDL"):
                cell = [r for r in office if r["start"] == start and r["random_items"] == rnd]
                if not cell:
                    continue
                added: dict[int, int] = {}
                for r in cell:
                    if r["edge_round"] is not None and r["edge_round"] >= 0:
                        added[r["edge_round"]] = added.get(r["edge_round"], 0) + 1
                lines.append(
                    f"| {'random' if rnd else 'fixed'} | {start} | {len(cell)} | "
                    f"{sum(r['edge_round'] == -1 for r in cell)} | "
                    f"{', '.join(f'round {k}: {v}' for k, v in sorted(added.items())) or 'none'} | "
                    f"{sum(bool(r['edge_final']) for r in cell)} |")  # fmt: skip
    text = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
