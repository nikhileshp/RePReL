"""Taxi naming check: Llama's raw edges vs the parsed starting DBNs vs the simulator check.

Per generation and operator: the edge lines of every call ("Now X -> Next Y"), the names
that are not nodes of the operator (dropped by the parser), the raw edges into reward and
the ending, and the parents the simulator check gives reward and the ending.

Run from the repository root:
    uv run python results/dynabs/exp1/llm/llama3.3-70b/diagnosis/taxi_naming.py
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from dynabs_problems import make_problem  # noqa: E402

from reprel.dynabs.model import restrict  # noqa: E402

LLM = Path("results/dynabs/exp1/llm/llama3.3-70b")
EDGE = re.compile(r"Now\s+([A-Za-z_]+(?:\([^)]*\))?)\s*->\s*Next\s+([A-Za-z_]+(?:\([^)]*\))?)")
nodes = {op: restrict(n) for op, n in make_problem("taxi").node_sets().items()}
key = json.loads((LLM / "keys" / "taxi_p1.json").read_text())["operators"]
for op in ("pickup", "drop"):
    names = {n.name for n in nodes[op].now} | {n.name for n in nodes[op].next}
    truth = key[op]["true_parents"]
    print(f"== {op}: simulator check, reward <- {truth.get('reward')}, "
          f"ending <- {truth.get('done', truth.get('terminated'))}")
    for g in range(3):
        calls = sorted((LLM / "transcripts" / f"generate_taxi_g{g}" / op).glob("call_*"))
        unknown: collections.Counter[str] = collections.Counter()
        special, edges = 0, 0
        for call in calls:
            for line in (call / "response.txt").read_text().splitlines():
                m = EDGE.search(line.strip())
                if not m:
                    continue
                edges += 1
                parent, target = (s.replace(" ", "") for s in m.groups())
                for name in (parent, target):
                    if name not in names:
                        unknown[f"{parent} -> {target}"] += 1
                        break
                if target in ("reward", "terminated") and parent != "action":
                    special += 1
        starts = sorted((LLM / "starts" / "taxi" / f"g{g}" / op).glob("candidate_*.json"))
        parsed = [json.loads(p.read_text())["parents"] for p in starts]
        print(f"g{g}: calls {len(calls)}, edge lines {edges}, variable -> reward/ending lines "
              f"{special}, not nodes (dropped) {dict(unknown) or 'none'}; parsed candidates: "
              + "; ".join(f"reward <- {c.get('reward')}, ending <- {c.get('terminated')}"
                          for c in parsed))
