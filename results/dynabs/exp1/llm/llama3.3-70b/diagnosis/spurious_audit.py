"""Spurious-edge audit of 1d, Grabber and Taxi: what is left, where it points, why it stayed.

For every 1d run, every spurious edge left from the start (in the starting and the final
DBN of the candidate the run ends with, between DBN variables, not needed by the simulator
check):

- whether its target is a variable the abstraction never keeps: not among the kept
  variables of that candidate after any round (``ledger.kept`` of the stored rounds). The
  reward and the ending are targets, not variables, and count as kept;
- why the removal step left it, from a replay of every round on the stored rows with the
  edge check and the removal watched (``taxi_counts.reasons``): not tried (its target was
  never checked), counted as supported (checked, never named unsupported), test failed
  (named unsupported, the removal was tried, the model test without it failed).

Also the most common edges. Run from the repository root (no LLM call, a few minutes):
    PYTHONHASHSEED=0 uv run python results/dynabs/exp1/llm/llama3.3-70b/diagnosis/spurious_audit.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "scripts")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxi_counts import LLM, reasons  # noqa: E402

HERE = Path(__file__).resolve().parent
REASONS = ("not tried", "counted as supported", "test failed")


def kept_ever(record: dict[str, Any], op: str) -> set[str]:
    """Variables the final candidate of ``op`` kept after any round."""
    index = record["rounds"][-1]["best"][op]
    found = {"reward", "terminated"}
    for rd in record["rounds"]:
        stored = next(c for c in rd["candidates"][op] if c["index"] == index)
        found |= set(stored["ledger"]["kept"])
    return found


def audit(domain: str) -> list[dict[str, Any]]:
    edges = []
    for path in sorted((LLM / "runs").glob(f"1d_{domain}_*.json")):
        record = json.loads(path.read_text())
        for e in reasons(record, LLM):
            target = e["edge"].split(" -> ")[1]
            setting = record["run"].split("_", 1)[1].rsplit("_", 1)[0]
            edges.append({**e, "setting": setting, "generation": record["generation"],
                          "never_kept": target not in kept_ever(record, e["operator"])})
    return edges


def main() -> int:
    lines = ["# 1d spurious-edge audit (Grabber, Taxi)", "",
             "Totals over the 10 seeds of each setting. See the docstring for definitions.",
             "", "| setting | spurious edges left | into a variable never kept | not tried | "
             "counted as supported | test failed |", "|---|---|---|---|---|---|"]  # fmt: skip
    data = {d: audit(d) for d in ("grabber", "taxi")}
    for found in data.values():
        for s in sorted({e["setting"] for e in found}):
            these = [e for e in found if e["setting"] == s]
            n = Counter(e["reason"] for e in these)
            lines.append(f"| {s} | {len(these)} | {sum(e['never_kept'] for e in these)} | "
                         + " | ".join(str(n[r]) for r in REASONS) + " |")
    for domain, found in data.items():
        lines += ["", f"Most common edges, {domain} (operator: edge: reason, target never "
                      "kept?, runs):", ""]  # fmt: skip
        common = Counter((e["operator"], e["edge"], e["reason"], e["never_kept"]) for e in found)
        for (op, edge, why, never), n in common.most_common():
            lines.append(f"- {op}: {edge}: {why}, {'never kept' if never else 'kept'} ({n})")
    (HERE / "spurious_audit.md").write_text("\n".join(lines) + "\n")
    (HERE / "spurious_audit.json").write_text(json.dumps(data, indent=1))
    print("\n".join(lines))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
