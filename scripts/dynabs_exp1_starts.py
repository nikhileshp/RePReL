"""Experiment 1, LLM conditions: stored starting DBNs and their calls vs the simulator check.

Reads one model's output folder (``--out``, e.g. ``results/dynabs/exp1/llm/gpt-oss-120b``):
the ``generation.json`` and ``candidate_<i>.json`` files that ``dynabs_exp1_generate.py``
wrote, and the simulator check's needed edges from the stored key files
(``--keys``, default ``results/dynabs/exp1/keys``; the needed edges come from the simulator
alone and do not depend on any run). No LLM is called.

For every starting DBN it reports:

- **needed edges missing (compared)**: edges the simulator check marks as needed into a
  target the loop compares: reward, terminated, or the next value of a variable the DBN
  keeps;
- **needed edges missing (all)**: the same over every target, including the identity
  edges of variables the DBN does not keep (``dest(P) -> dest(P)``);
- **spurious edges**: edges of the DBN between variables that the simulator check does
  not mark as needed.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_starts.py \
        --out results/dynabs/exp1/llm/gpt-oss-120b [--passengers 1]

Writes ``<out>/starts.md`` and ``<out>/starts.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from reprel.logging.runlog import run_log

# The key's names of the targets (see dynabs_exp1_key.key_target).
REWARD, DONE, NEXT = "reward", "done", "next:"
KEY_FILE = {"switches": "switches.json", "grabber": "grabber.json"}


def key_target(target: str) -> str:
    """The key's name of a DBN target."""
    if target == "reward":
        return REWARD
    return DONE if target == "terminated" else NEXT + target


def dbn_target(name: str) -> str:
    """The DBN's name of a key target."""
    if name == REWARD:
        return "reward"
    return "terminated" if name == DONE else name.removeprefix(NEXT)


def kept_of(edges: set[tuple[str, str]], variables: set[str]) -> set[str]:
    """The variables the DBN keeps: parents of reward and terminated, then theirs (unroll)."""
    kept = {p for p, t in edges if t in ("reward", "terminated")}
    while True:
        more = {p for p, t in edges if t in kept} - kept
        if not more:
            return kept & variables
        kept |= more


def compare(parents: dict[str, list[str]], key: dict[str, Any]) -> dict[str, Any]:
    """One starting DBN (target -> parents, as stored) against one operator's key."""
    variables = set(key["variables"])
    edges = {
        (parent, target)
        for target, found in parents.items()
        for parent in found
        if parent in variables
    }
    needed = {
        (parent, dbn_target(name))
        for name, found in key["true_parents"].items()
        for parent in found
        if parent in variables
    }
    kept = kept_of(edges, variables)
    compared = {
        (p, t) for p, t in needed if t in ("reward", "terminated") or t in kept
    }
    return {
        "edges": len(edges),
        "kept": sorted(kept),
        "missing_compared": sorted(compared - edges),
        "missing_all": sorted(needed - edges),
        "spurious": sorted(edges - needed),
    }


def calls_of(record: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per answer received, over every operator of a generation."""
    rows = []
    for operator, found in record["operators"].items():
        for attempt in found.get("attempts", []):
            rows.append(
                {"domain": record["domain"], "generation": record["generation"], **attempt,
                 "operator": operator}
            )  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--keys", default="results/dynabs/exp1/keys")
    parser.add_argument("--passengers", type=int, default=1, help="Taxi key to compare with")
    args = parser.parse_args(argv)
    out, keys = Path(args.out), Path(args.keys)
    with run_log("dynabs_exp1_starts", out, sys.argv[1:] if argv is None else argv):
        result: dict[str, Any] = {"out": str(out), "calls": [], "generations": [], "starts": []}
        for path in sorted((out / "starts").glob("*/g*/generation.json")):
            record = json.loads(path.read_text())
            domain = record["domain"]
            name = KEY_FILE.get(domain, f"taxi_p{args.passengers}.json")
            key = json.loads((keys / name).read_text())["operators"]
            result["calls"] += calls_of(record)
            for operator, found in record["operators"].items():
                result["generations"].append(
                    {"domain": domain, "generation": record["generation"],
                     "operator": operator, "distinct": found["distinct"],
                     "calls": found["calls"], "retries": found.get("retries", 0),
                     "failures": len(found.get("failures", [])),
                     "duplicates": len(found["duplicates"])}
                )  # fmt: skip
                for candidate in sorted((path.parent / operator).glob("candidate_*.json")):
                    parents = json.loads(candidate.read_text())["parents"]
                    result["starts"].append(
                        {"domain": domain, "generation": record["generation"],
                         "operator": operator, "candidate": candidate.stem,
                         **compare(parents, key[operator])}
                    )  # fmt: skip
        (out / "starts.json").write_text(json.dumps(result, indent=1))
        (out / "starts.md").write_text("\n".join(tables(result)) + "\n")
    return 0


def tables(result: dict[str, Any]) -> list[str]:
    """The three tables of ``starts.md``."""
    lines = [f"# Starting DBNs of {result['out']}", "", "## Calls (one row per answer)", "",
             "| domain/gen | operator | call | attempt | seed | readable | error | seconds | tokens"
             " | reasoning (est.) | answer (est.) | finish |",
             "|" + "---|" * 12]  # fmt: skip
    for c in result["calls"]:
        error = (c.get("error") or "")[:60].replace("|", "/")
        lines.append(
            f"| {c['domain']} g{c['generation']} | {c['operator']} | {c['call']} | "
            f"{c['attempt']} | "
            f"{c.get('seed', '-')} | {'yes' if c['readable'] else 'no'} | {error} | "
            f"{c.get('elapsed_s', '-')} | {c.get('completion_tokens', '-')} | "
            f"{c.get('reasoning_tokens', '-')} | {c.get('answer_tokens', '-')} | "
            f"{c.get('finish_reason', '-')} |"
        )
    lines += ["", "## Distinct DBNs per operator and generation", "",
              "| domain | generation | operator | distinct | calls | retries | failures"
              " | duplicates |",
              "|" + "---|" * 8]  # fmt: skip
    for g in result["generations"]:
        lines.append(
            f"| {g['domain']} | {g['generation']} | {g['operator']} | {g['distinct']} | "
            f"{g['calls']} | {g['retries']} | {g['failures']} | {g['duplicates']} |"
        )
    lines += ["", "## Starting DBNs against the simulator check", "",
              "| domain | generation | operator | candidate | edges | needed missing (compared)"
              " | needed missing (all) | spurious |",
              "|" + "---|" * 8]  # fmt: skip

    def show(edges: list[list[str]]) -> str:
        return ", ".join(f"{p}->{t}" for p, t in edges) or "none"

    for s in result["starts"]:
        lines.append(
            f"| {s['domain']} | {s['generation']} | {s['operator']} | {s['candidate']} | "
            f"{s['edges']} | {len(s['missing_compared'])}: {show(s['missing_compared'])} | "
            f"{len(s['missing_all'])} | {len(s['spurious'])}: {show(s['spurious'])} |"
        )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
