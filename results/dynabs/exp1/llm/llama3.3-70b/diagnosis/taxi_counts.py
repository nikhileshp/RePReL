"""Taxi counts per setting (1, 2, 3 passengers) for 1b and 1g, and why 1d left spurious edges.

Part 1, 1b and 1g, medians over seeds (round 0, both operators summed, unless said):

- distinct (ground state, action) of round 0's log (``G`` of the score);
- mismatch pairs by kind (one suspect, several suspects, mixed, other-object), counted
  inside the abstract states of a DBN: once under the DBN round 0 started from (captured by
  replaying the update on the stored rows) and once under the DBN after round 0 (stored);
- abstract-state-action pairs needing an other-object variable: groups of round 0's final
  abstraction that hold an other-object pair (status ``unfixable in scope``);
- edges added (all rounds, both operators), rounds, final success.

The counts follow the final candidate of each operator (the one the run ends with).

Part 2, 1d: every spurious edge left from the start (in the starting and the final DBN,
between DBN variables, not needed by the simulator check) gets one reason, from a replay of
every round with the removal step watched:

- test failed: the edge check named it unsupported, the removal was tried, and the model
  test without it failed, so it stayed;
- counted as supported: its target was checked by the edge check, which did not name it
  unsupported (without it, the target is not a function of the other parents);
- not tried: its target was never checked (the edge check looks at the reward, the ending
  and the compared kept variables only).

Run from the repository root (reads the stored rows, calls no LLM, about 15 minutes):
    PYTHONHASHSEED=0 uv run python results/dynabs/exp1/llm/llama3.3-70b/diagnosis/taxi_counts.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "scripts")
import dynabs_dbn_story as story  # noqa: E402
from dynabs_exp1_edges import of_run  # noqa: E402

from reprel.dynabs import evaluate, loop, update  # noqa: E402
from reprel.dynabs.ledger import UNSUPPORTED  # noqa: E402

EXP = Path("results/dynabs/exp1")
LLM = EXP / "llm" / "llama3.3-70b"
HERE = LLM / "diagnosis"
KINDS = {"proven": "one suspect", "tie": "several suspects", "hidden": "mixed",
         "unexplained": "other-object"}  # fmt: skip
SETTINGS = ("taxi_p1", "taxi_p2", "taxi_p3")


class Watch:
    """Patches the loop and the update while one run is replayed, and records what they see."""

    def __init__(self) -> None:
        self.first: dict[tuple[int, str], Any] = {}
        self.where: tuple[int, str] | None = None
        self.checked: set[str] = set()
        self.unsupported: set[tuple[str, str]] = set()
        self.tried: set[tuple[str, str]] = set()
        self.saved: dict[tuple[Any, str], Any] = {}

    def __enter__(self) -> Watch:
        def feed(*a: Any, **k: Any) -> Any:
            self.where = (k["round_index"], self.op)
            return self.saved[(loop, "feed")](*a, **k)

        def model_test(view: Any, dbn: Any, *a: Any, **k: Any) -> Any:
            found = self.saved[(loop, "model_test")](view, dbn, *a, **k)
            if self.where is not None and self.where not in self.first:
                self.first[self.where] = found
            return found

        def edge_check(view: Any, dbn: Any, *a: Any, **k: Any) -> Any:
            report = self.saved[(evaluate, "edge_check")](view, dbn, *a, **k)
            _, compared, _ = evaluate._kept(view, dbn)
            self.checked |= {"reward", "terminated", *compared}
            self.unsupported |= {(e.variable, e.target) for e in report.of_kind(UNSUPPORTED)}
            return report

        def without_edge(dbn: Any, parent: str, target: str) -> Any:
            self.tried.add((parent, target))
            return self.saved[(update, "without_edge")](dbn, parent, target)

        for module, name, new in ((loop, "feed", feed), (loop, "model_test", model_test),
                                  (loop, "edge_check", edge_check),
                                  (update, "edge_check", edge_check),
                                  (update, "without_edge", without_edge)):  # fmt: skip
            self.saved[(module, name)] = getattr(module, name)
            setattr(module, name, new)
        self.saved[(evaluate, "edge_check")] = evaluate.edge_check
        return self

    def __exit__(self, *_: Any) -> None:
        for (module, name), old in self.saved.items():
            if module is not evaluate:
                setattr(module, name, old)

    op = ""


def replay(record: dict[str, Any], folder: Path) -> dict[str, Watch]:
    """One watch per operator: replay each operator on its own so the records do not mix."""
    found = {}
    for op in record["rounds"][-1]["best"]:
        one = {**record,
               "rounds": [{**rd, "best": {op: rd["best"][op]}} for rd in record["rounds"]]}
        with Watch() as watch:
            watch.op = op
            story.replay(one, folder)
        found[op] = watch
    return found


def counts(record: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Part 1 for one run."""
    watches = replay(record, folder)
    rd = record["rounds"][0]
    best = record["rounds"][-1]["best"]
    out: dict[str, Any] = {"run": record["run"], "seed": record["seed"],
                           "rounds": len(record["rounds"]),
                           "success": record["final_training"]["final_success"]}  # fmt: skip
    distinct = start = end = 0
    start_kinds, end_kinds = Counter(), Counter()
    added = 0
    for op, index in best.items():
        stored = next(c for c in rd["candidates"][op] if c["index"] == index)
        distinct += stored["ranked"]["score"]["pairs"]
        end_kinds.update(stored["ledger"]["pairs"])
        end += stored["ledger"]["groups_by_status"]["unfixable in scope"]
        first = watches[op].first[(0, op)]
        start_kinds.update(first.pair_counts(record["settings"]["min_support"]))
        start += sum(1 for c in first.supported(record["settings"]["min_support"])
                     if c.status == "unfixable in scope")  # fmt: skip
        added += sum(1 for c in record["candidates"][op][index]["changes"]
                     if c["action"] in ("add", "replace"))  # fmt: skip
    out.update({"distinct": distinct, "added": added, "needs_other_object": end,
                "needs_other_object_at_start": start,
                "start": {KINDS[k]: start_kinds[k] for k in KINDS},
                "end": {KINDS[k]: end_kinds[k] for k in KINDS}})  # fmt: skip
    return out


def reasons(record: dict[str, Any], folder: Path) -> list[dict[str, Any]]:
    """Part 2 for one 1d run: one reason per spurious edge left from the start."""
    edges = of_run(record, LLM, LLM / "keys")["operators"]
    watches = replay(record, folder)
    found = []
    for op, entry in edges.items():
        watch = watches[op]
        for name in entry["spurious_left_from_start"]:
            parent, target = name.split(" -> ")
            if (parent, target) in watch.tried:
                why = "test failed"
            elif target in watch.checked:
                why = "counted as supported"
            else:
                why = "not tried"
            found.append({"run": record["run"], "operator": op, "edge": name, "reason": why,
                          "named_unsupported": (parent, target) in watch.unsupported})  # fmt: skip
    return found


def runs(folder: Path, condition: str) -> list[dict[str, Any]]:
    paths = sorted((folder / "runs").glob(f"{condition}_taxi_*.json"))
    return [json.loads(p.read_text()) for p in paths]


def median(values: list[float]) -> str:
    m = statistics.median(values)
    return f"{m:,.0f}" if m >= 10 or m == int(m) else f"{m:.2f}"


def main() -> int:
    lines = ["# Taxi counts per setting (1b, 1g) and why 1d left spurious edges", "",
             "Medians over seeds; round 0, both operators summed, unless said. See the "
             "script's docstring for every definition.", ""]  # fmt: skip
    data: dict[str, Any] = {}
    for condition, folder in (("1b", LLM), ("1g", EXP)):
        rows = [counts(r, folder) for r in runs(folder, condition)]
        data[condition] = rows
        lines += [f"## {condition}", "",
                  "| setting | runs | distinct (ground state, action) | mismatch pairs at the "
                  "start of round 0: one suspect / several / mixed / other-object | the same "
                  "after round 0 | abstract-state-action pairs needing an other-object "
                  "variable (after round 0; at the start) | edges added | rounds | success |",
                  "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for s in SETTINGS:
            these = [x for x in rows if x["run"].split("_", 1)[1].rsplit("_", 1)[0] == s]
            def kinds(when: str, these: list[dict[str, Any]] = these) -> str:
                return " / ".join(median([x[when][k] for x in these]) for k in KINDS.values())

            lines.append(
                f"| {s} | {len(these)} | {median([x['distinct'] for x in these])} | "
                f"{kinds('start')} | {kinds('end')} | "
                f"{median([x['needs_other_object'] for x in these])}; "
                f"{median([x['needs_other_object_at_start'] for x in these])} | "
                f"{median([x['added'] for x in these])} | "
                f"{median([x['rounds'] for x in these])} | "
                f"{median([x['success'] for x in these])} |"
            )
        lines.append("")
    found = [e for r in runs(LLM, "1d") for e in reasons(r, LLM)]
    data["1d"] = found
    lines += ["## 1d: why each spurious edge left from the start stayed (totals)", "",
              "| setting | spurious edges | not tried | counted as supported | test failed |",
              "|---|---|---|---|---|"]  # fmt: skip
    for s in SETTINGS:
        these = [e for e in found if e["run"].split("_", 1)[1].rsplit("_", 1)[0] == s]
        n = Counter(e["reason"] for e in these)
        lines.append(f"| {s} | {len(these)} | {n['not tried']} | {n['counted as supported']} | "
                     f"{n['test failed']} |")
    lines += ["", "Edges, by operator and reason (all settings):", ""]
    for (op, edge, why), n in sorted(Counter((e["operator"], e["edge"], e["reason"])
                                             for e in found).items()):  # fmt: skip
        lines.append(f"- {op}: {edge}: {why} ({n})")
    (HERE / "taxi_counts.md").write_text("\n".join(lines) + "\n")
    (HERE / "taxi_counts.json").write_text(json.dumps(data, indent=1, default=str))
    print("\n".join(lines))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
