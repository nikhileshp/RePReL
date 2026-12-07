"""Experiment 1: the measures of every run, set against the answer key, and the tables.

Reads ``<out>/runs/*.json`` (the runs), ``<out>/keys/*.json`` (the answer keys; a setting
without one is marked "no answer key"), ``<out>/reference/*.json`` and, for the reach of
a run, its stored rows. The answer key is used here only: no run saw it.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_analyse.py [--out results/dynabs/exp1]

Writes ``<out>/summary.json`` (one record per run) and ``<out>/tables.md``.
"""

# The table headers and rows below are single long strings; breaking them would make
# the tables harder to read against their output.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1_key import key_target
from dynabs_problems import make_problem

from reprel.data_driven.stored import load_rows
from reprel.dynabs.rows import view_of
from reprel.logging.runlog import _git_hash, note, run_log, traced

UNFIXABLE, OPEN_TIE, OPEN_HIDDEN, RESOLVED = (
    "unfixable in scope", "open (tie)", "open (hidden)", "resolved",
)  # fmt: skip
NO_KEY = "no simulator check"
OTHER_SET = "partial simulator check: other kept set"
NOT_KEYED = (NO_KEY, OTHER_SET)
# The words shown in tables for the names the code and the records use.
SHOWN: dict[str | None, str] = {
    "proven": "one-suspect mismatch",
    "edge_check_missing": "one-suspect mismatch on a target's own parents",
    "tie_llm": "LLM pick among several suspects",
    "tie_data": "several suspects, later settled by data",
    "removal": "removal",
    None: "not restored",
}
GLOSSARY = [
    "## Words used",
    "",
    "- **ground state**: the full state (all ground atoms).",
    "- **abstract-state-action pair**: an abstract state x together with one action a.",
    "- **result of a in s**: (reward, ended, abstract next state).",
    "- **ground state mismatch**: two ground states s1, s2 with the same abstract state x whose results for action a differ.",
    "- **simulator check**: the ground truth computed by setting every reachable ground state in the simulator. It is never used in a decision.",
    "- **violating pair**: an abstract-state-action pair for which the simulator check finds a ground state mismatch among all reachable ground states.",
    "- **detected pair**: an abstract-state-action pair for which the learner's log contains a ground state mismatch. Detected pairs are a subset of the violating pairs (deterministic domains).",
    "- **reach**: detected pairs / violating pairs. **Visited**: share of violating pairs whose abstract state and action appear in the log at all.",
    "- **Skolem-constant variable**: a variable whose arguments are the operator's Skolem constants or fixed objects (at(P,L), at(taxi,L) for pickup(P)). **Other-object variable**: a variable about any other object (at(Q,L)).",
    "- Kinds of ground state mismatch, by the variables that differ between s1 and s2 (D_in: Skolem-constant variables, D_out: other-object variables): **one-suspect** (D_out empty, one variable in D_in: it is needed); **several-suspects** (D_out empty, two or more in D_in: at least one is needed); **mixed** (both non-empty: no conclusion); **other-object** (D_in empty: no Skolem-constant variable can fix the pair).",
    "- Status of an abstract-state-action pair at the end: **fixed** (the added variables separate every mismatch); **undecided (several suspects)**; **undecided (mixed)**; **needs an other-object variable**.",
    "- **abstraction share**: the share of G (the distinct (ground state, action) of the round's shared log, the same for every candidate) that lies in an abstract-state-action pair of the candidate holding a several-suspects, mixed or other-object mismatch. Lower is better.",
    "- **DBN share**: per kept target, G is grouped by (the target's parents in the candidate, action); a group is open if it holds such a mismatch on the target. The share is the union over targets of the pairs of G in open groups, over |G|. Lower is better.",
    "- Candidates are ranked by abstraction share, then DBN share, then fewest kept variables, then fewest unsupported edges, then fewest edges. Runs recorded before this ranking are marked **old scoring**.",
    "",
]
# How the edge taken away in condition 1e was exposed in round 0.
BY_PROVEN, BY_TIE, NEVER = (
    "one-suspect mismatch", "several-suspects mismatches only", "never exposed",
)  # fmt: skip


def setting_of(record: dict[str, Any]) -> str:
    """The setting name of a run."""
    if record["domain"] == "taxi":
        return f"taxi_p{record['passengers']}"
    return str(record["domain"])


def groups_in_log(out: Path, run: str, label: str, operator: str, kept: list[str]) -> set[str]:
    """Every (abstract state, action) of ``kept`` among the in-scope rows of a stored log."""
    path = out / "raw" / run / f"{label}_{operator}"
    if not path.with_suffix(".npz").exists():
        return set()
    table, arrays, _ = load_rows(path)
    view = view_of(table, arrays, arrays["scope"], list(table.columns))
    codes, keys = view.project(kept)
    pairs = np.unique(np.stack([codes[view.now], view.action]), axis=1).T.tolist()
    return {repr((keys[k], table.actions[a])) for k, a in pairs}


def with_parents(key: dict[str, Any] | None) -> dict[str, Any] | None:
    """The key when it knows the true parents, else None.

    A partial key (3-passenger Taxi) holds violating groups of one kept set only; edges,
    picks and removals cannot be marked against it.
    """
    return key if key is not None and key.get("true_parents") is not None else None


def edge_marks(changes: list[dict[str, Any]], key: dict[str, Any] | None) -> dict[str, Any]:
    """Edge changes per action and basis, each marked against the key's true parents."""
    listed = []
    for change in changes:
        needed = None
        if key is not None:
            needed = change["parent"] in key["true_parents"].get(key_target(change["target"]), [])
        # An added or replacing edge is correct when the key needs it; a removal when not.
        correct = (
            None if needed is None else (needed if change["action"] != "remove" else not needed)
        )
        if key is not None and change["action"] == "replace" and change["replaced"]:
            # A replacement is only right when the parent it took away was not needed either.
            parents = key["true_parents"].get(key_target(change["target"]), [])
            correct = bool(correct) and change["replaced"] not in parents
        listed.append(
            {"action": change["action"], "parent": change["parent"], "target": change["target"],
             "basis": change["basis"], "round": change["round"], "replaced": change["replaced"],
             "needed_by_key": needed, "correct": correct}
        )  # fmt: skip
    return {
        "edges": listed,
        "added": sum(e["action"] == "add" for e in listed),
        "removed": sum(e["action"] == "remove" for e in listed),
        "replaced": sum(e["action"] == "replace" for e in listed),
        "correct": None if key is None else sum(bool(e["correct"]) for e in listed),
        "wrong": None if key is None else sum(e["correct"] is False for e in listed),
        "harmful_removals": None if key is None else sum(
            e["action"] == "remove" and e["needed_by_key"] for e in listed
        ),
    }  # fmt: skip


def operator_measures(
    out: Path, record: dict[str, Any], operator: str, key: dict[str, Any] | None
) -> dict[str, Any]:
    """The measures of one operator of one run (its best candidate)."""
    # The last round that evaluated this operator (a round whose log had two outcomes for
    # one ground state and action evaluates nothing).
    evaluated = [r for r in record["rounds"] if operator in r["candidates"]]
    if not evaluated:
        return {"evaluated": False}
    last = evaluated[-1]
    best = last["best"][operator]
    candidate = last["candidates"][operator][best]
    ledger = candidate["ledger"]
    final = record["candidates"][operator][best]
    kept = [v for v in (key["variables"] if key else ledger["kept"]) if v in final["kept"]]
    unfixable = {g["key"] for g in ledger["groups"] if g["status"] == UNFIXABLE}
    found: dict[str, Any] = {
        "evaluated": True,
        "kept": final["kept"],
        "kept_variables": len(final["kept"]),
        "edges_final": final["edges"],
        "counts_per_basis": final["counts_per_basis"],
        "unconfirmed_picks": len(final["unconfirmed_picks"]),
        "picks": final["picks"],
        "open_ties": [f"at least one of {t['candidates']} is needed for {t['target']}"
                      for t in candidate["open_ties"]],
        "groups_by_status": ledger["groups_by_status"],
        "groups": [{k: g[k] for k in ("key", "status", "pairs")} for g in ledger["groups"]],
        "pairs": ledger["pairs"],
        "no_parents_found": sorted(
            {t for rnd in record["rounds"] for c in rnd["candidates"].get(operator, [])
             for t in (c["edge_report"] or {}).get("no_parents", [])}
        ),
        # Cost of the model test per log (round), for this candidate.
        "pairs_compared_per_log": [
            rnd["candidates"][operator][best]["ledger"]["pairs_compared"]
            for rnd in record["rounds"] if operator in rnd["candidates"]
        ],
        "model_test_seconds_per_log": [
            rnd["candidates"][operator][best]["ledger"]["seconds"]
            for rnd in record["rounds"] if operator in rnd["candidates"]
        ],
        "not_compared": ledger["not_compared"],
        **edge_marks(final["changes"], with_parents(key)),
    }  # fmt: skip
    entry = None
    if key is not None:
        entry = next((s for s in key["kept_sets"] if s["kept"] == kept), None)
    if entry is None:
        # No key at all, or a partial key that does not hold this kept set.
        found["answer_key"] = NO_KEY if key is None or not key.get("partial") else OTHER_SET
        return found
    wanted = set(entry["violating_groups"])
    seen = groups_in_log(out, record["run"], f"round_{last['round']}", operator, kept)
    # Groups in which the log holds two rows with different outcomes, whatever their status.
    detected = wanted & {g["key"] for g in ledger["groups"]}
    found["answer_key"] = {
        "groups": entry["groups"],
        "violating_groups": entry["violating"],
        "share_of_ground_states_in_violating": entry["share_of_ground_states"],
        "unfixable_equals_violating": unfixable == wanted,
        "only_in_log": sorted(unfixable - wanted),
        "only_in_key": sorted(wanted - unfixable),
        # Reach: the key's violating groups in which the log holds at least one pair of
        # rows with different outcomes (a conflict that could be detected).
        "violating_groups_detected": len(detected),
        "reach": round(len(detected) / len(wanted), 4) if wanted else None,
        # Visited: the log has any row of the group (needs the stored rows).
        "violating_groups_visited": len(wanted & seen) if seen else None,
        "visited": round(len(wanted & seen) / len(wanted), 4) if seen and wanted else None,
    }
    return found


# ------------------------------------------------------------------ condition 1e
def drop_exposure(record: dict[str, Any], kept_targets: set[str]) -> dict[str, Any]:
    """How round 0 exposed the edge that condition 1e took away.

    - proven pair: the edge was added in round 0 on evidence of one variable alone (with
      support one every proven pair is acted on at once);
    - tie pairs only: not added, and round 0 stores an open tie or a missing-edge entry of
      status tie that names the parent for this target;
    - never exposed: neither.

    The stored round holds the ledger and edge report after the repair, not the first
    ones. So "tie pairs only" and "never exposed" are uncertain when round 0 made another
    change into the same target (an earlier tie may have gone with it). ``compared`` says
    whether the target is compared at all: the next value of a variable that is not kept
    is never a target.
    """
    operator, parent, target = record["dropped_edge"].split("|")
    changes = [c for c in record["candidates"][operator][0]["changes"] if c["round"] == 0]
    compared = target in ("reward", "terminated") or target in kept_targets
    back = [c for c in changes if c["action"] in ("add", "replace")
            and (c["parent"], c["target"]) == (parent, target)]  # fmt: skip
    if back:
        return {"class": BY_PROVEN, "uncertain": False, "compared": compared,
                "basis": back[0]["basis"], "support": back[0]["support"]}  # fmt: skip
    first = record["rounds"][0]["candidates"].get(operator, [])
    ties = list(first[0]["open_ties"]) if first else []
    report = (first[0]["edge_report"] or {}) if first else {}
    # Later records also hold the report before the repair and every tie seen: with
    # them nothing is uncertain.
    before = first[0].get("first_edge_report") if first else None
    seen = record["candidates"][operator][0].get("ties_seen")
    complete = before is not None and seen is not None
    if before is not None and seen is not None:
        report = {"missing": report.get("missing", []) + before.get("missing", [])}
        ties += seen
    ties += [m for m in report.get("missing", []) if m["status"] == "tie"]
    tied = any(t["target"] == target and parent in t["candidates"] for t in ties)
    # Any edge added in round 0 may have ended a tie: into the same target directly, or
    # by a new kept variable that splits the abstract states.
    others = any(c["action"] in ("add", "replace") for c in changes)
    return {"class": BY_TIE if tied else NEVER,
            "uncertain": compared and others and not tied and not complete,
            "compared": compared, "basis": None, "support": None}  # fmt: skip


# ------------------------------------------------------------------ LLM conditions
def pick_marks(picks: list[dict[str, Any]], key: dict[str, Any] | None) -> dict[str, Any]:
    """LLM tie-break picks of one candidate, each marked against the key's true parents.

    A pick is correct when the chosen variable is a true parent of the target. A tie none
    of whose variables is a true parent cannot be picked correctly; it is counted apart.
    """
    marked = []
    for pick in picks:
        correct = no_parent = None
        if key is not None:
            parents = key["true_parents"].get(key_target(pick["target"]), [])
            correct = pick["chosen"] in parents
            no_parent = not any(c in parents for c in pick["candidates"])
        marked.append({**pick, "correct": correct, "no_true_parent_among_candidates": no_parent})
    return {
        "picks": marked,
        "correct": None if key is None else sum(bool(m["correct"]) for m in marked),
        "wrong": None if key is None else sum(m["correct"] is False for m in marked),
        "unconfirmed": sum(m["status"] == "unconfirmed" for m in marked),
        "no_true_parent_among_candidates": None if key is None else sum(
            bool(m["no_true_parent_among_candidates"]) for m in marked
        ),
    }  # fmt: skip


def rounds_until_no_open_tie(record: dict[str, Any], operator: str) -> int | None:
    """Rounds collected until the best candidate has no open tie (None if never).

    A tie is recomputed on each round's own log, so it can also go because the log
    changed. Rounds that evaluated nothing (a log with two outcomes) are passed over.
    """
    for rnd in record["rounds"]:
        found = rnd["candidates"].get(operator)
        if found and not found[rnd["best"][operator]]["open_ties"]:
            return int(rnd["round"]) + 1
    return None


# The scoring of a run whose record names none: it was ranked by the open groups.
OLD_SCORING = "old scoring"


def scoring_of(record: dict[str, Any]) -> str:
    """How the run ranked its candidates (``shares``, ``groups``, or the old scoring)."""
    return str(record.get("settings", {}).get("scoring", OLD_SCORING))


def score_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per round, operator and candidate with the candidate's recorded score."""
    rows = []
    for r in record["rounds"]:
        for operator, candidates in r["candidates"].items():
            for i, c in enumerate(candidates):
                found = c.get("ranked", {}).get("score")
                if found:
                    rows.append({"run": record["run"], "operator": operator,
                                 "round": r["round"], "candidate": i, "rank": c["rank"],
                                 **found})  # fmt: skip
    return rows


def score_table(runs: list[dict[str, Any]]) -> list[str]:
    """The scores of every candidate in every round (empty when no run recorded scores)."""
    rows = [s for run in runs if run.get("llm") for s in run["llm"].get("scores", [])]
    if not rows:
        return []
    columns = ("run", "operator", "round", "candidate", "place", "abstraction share",
               "DBN share", "kept variables", "unsupported edges", "edges",
               "abstraction share (rows)", "DBN share (rows)", "unresolved groups (earlier rule)",
               "groups resolved only through a mixed pair", "distinct (ground state, action)")  # fmt: skip
    lines = ["", "## Scores of the candidates, per round", "",
             "Ranked by the first five numbers in order; the rest are for comparison only.", "",
             "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]  # fmt: skip
    for s in rows:
        cells = (s["run"], s["operator"], s["round"], s["candidate"], s["rank"],
                 f"{s['abstraction_share']:.3f}", f"{s['dbn_share']:.3f}", s["kept"],
                 s["unsupported"], s["edges"], f"{s['abstraction_rows_share']:.3f}",
                 f"{s['dbn_rows_share']:.3f}", s["unresolved_groups"], s["mixed_only"],
                 s["pairs"])  # fmt: skip
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return lines


def rank_strings(record: dict[str, Any], operator: str) -> dict[str, Any]:
    """Place of every candidate in every round ("0,0,1"), and how often the best changed."""
    rounds = [r for r in record["rounds"] if operator in r["candidates"]]
    count = len(rounds[0]["candidates"][operator]) if rounds else 0
    best = [r["best"][operator] for r in rounds]
    return {
        "per_candidate": [
            ",".join(str(r["candidates"][operator][i]["rank"]) for r in rounds)
            for i in range(count)
        ],
        "best_per_round": best,
        "best_changed": sum(a != b for a, b in zip(best, best[1:], strict=False)),
    }


def group_shares(
    record: dict[str, Any], operator: str, key: dict[str, Any] | None
) -> list[list[float | None]]:
    """Per round and candidate: share of the candidate's (abstract state, action) groups
    that the shared log has rows of. The number of groups comes from the answer key."""
    shares: list[list[float | None]] = []
    for rnd in record["rounds"]:
        row: list[float | None] = []
        for candidate in rnd["candidates"].get(operator, []):
            ledger = candidate["ledger"]
            entry = None
            if key is not None:
                kept = [v for v in key["variables"] if v in ledger["kept"]]
                entry = next((s for s in key["kept_sets"] if s["kept"] == kept), None)
            total = entry["groups_in_scope"] if entry and "groups_in_scope" in entry else None
            row.append(round(ledger["groups_seen"] / total, 4) if total else None)
        shares.append(row)
    return shares


def removal_marks(changes: list[dict[str, Any]], key: dict[str, Any] | None) -> dict[str, Any]:
    """Removed edges of one candidate: how many the key needs, how many came back later."""
    removed = [c for c in changes if c["action"] == "remove"]
    harmful = readded = 0
    for position, change in enumerate(changes):
        if change["action"] != "remove":
            continue
        edge = (change["parent"], change["target"])
        if key is not None:
            harmful += edge[0] in key["true_parents"].get(key_target(edge[1]), [])
        # By position: two removals of one edge in one round are equal as records.
        later = changes[position + 1 :]
        readded += any(
            c["action"] in ("add", "replace") and (c["parent"], c["target"]) == edge for c in later
        )
    return {"removed": len(removed), "harmful": None if key is None else harmful,
            "removed_then_added_again": readded}  # fmt: skip


def llm_measures(record: dict[str, Any], keys: dict[str, Any] | None) -> dict[str, Any] | None:
    """The measures that only the LLM conditions have, per operator, over every candidate."""
    if record.get("generation") is None:
        return None
    found: dict[str, Any] = {"generation": record["generation"], "operators": {}}
    for operator, candidates in record["candidates"].items():
        whole = keys["operators"].get(operator) if keys else None
        key = with_parents(whole)
        last = record["rounds"][-1]
        best = last["best"][operator]
        picks = [pick_marks(c["picks"], key) for c in candidates]
        removals = [removal_marks(c["changes"], key) for c in candidates]
        added = [edge_marks(c["changes"], key) for c in candidates]
        retrained = record.get("top_two_retrained")
        if record["condition"] != "1b":
            ranking = "-"
        elif retrained is None:
            ranking = "no candidates in the last round"
        else:
            ranking = retrained["ranking"][operator]["outcome"]
        found["operators"][operator] = {
            "starting_candidates": len(candidates),
            "best": best,
            "picks_best": picks[best],
            "picks_all": {k: (None if key is None and k != "unconfirmed" else
                              sum(p[k] or 0 for p in picks))
                          for k in ("correct", "wrong", "unconfirmed",
                                    "no_true_parent_among_candidates")},
            "wrong_edges_best": added[best]["wrong"],
            "wrong_edges_all": None if key is None else sum(a["wrong"] for a in added),
            "removals_best": removals[best],
            "removals_all": {k: (None if key is None and k == "harmful" else
                                 sum(r[k] or 0 for r in removals))
                             for k in ("removed", "harmful", "removed_then_added_again")},
            "open_ties_at_end": len(last["candidates"][operator][best]["open_ties"])
            if operator in last["candidates"] else None,
            "rounds_until_no_open_tie": rounds_until_no_open_tie(record, operator),
            "ranks": rank_strings(record, operator),
            "group_shares": group_shares(record, operator, whole),
            # 1b only ("-" otherwise): holds, level, flips, one candidate, or no candidates.
            "top_two_ranking": ranking,
            "mixed_only_best_last": (
                (last["candidates"][operator][best].get("ranked", {}).get("score") or {})
                .get("mixed_only") if operator in last["candidates"] else None
            ),
        }  # fmt: skip
    found["tie_breaker"] = record.get("tie_breaker")
    found["scoring"] = scoring_of(record)
    found["scores"] = score_rows(record)
    return found


def generation_rows(out: Path) -> list[dict[str, Any]]:
    """Calls, duplicates and unreadable answers of every stored generation, per operator."""
    rows = []
    for path in sorted((out / "starts").glob("*/g*/generation.json")):
        record = json.loads(path.read_text())
        for operator, found in record["operators"].items():
            rows.append(
                {"domain": record["domain"], "generation": record["generation"],
                 "operator": operator, "model": record["endpoint"]["model"],
                 "temperature": record["endpoint"]["temperature"],
                 "max_tokens": record["endpoint"].get("max_tokens"),
                 "context": record.get("server", {}).get("context_length"), **found}
            )  # fmt: skip
    return rows


@traced
def measures(out: Path) -> list[dict[str, Any]]:
    """One record per run."""
    keys = {p.stem: json.loads(p.read_text()) for p in sorted((out / "keys").glob("*.json"))}
    found = []
    for path in sorted((out / "runs").glob("*.json")):
        record = json.loads(path.read_text())
        setting = setting_of(record)
        key = keys.get(setting)
        operators = {
            op: operator_measures(out, record, op, key["operators"].get(op) if key else None)
            for op in record["final"]
        }
        dropped = record["dropped_edge"]
        restored = None
        if dropped:
            op, parent, target = dropped.split("|")
            edges = operators[op].get("edges", [])
            back = [e for e in edges if (e["parent"], e["target"]) == (parent, target)]
            others = [e for name, o in operators.items() for e in o.get("edges", [])
                      if not (name == op and (e["parent"], e["target"]) == (parent, target))]  # fmt: skip
            # Restored means: added back, and still an edge of the final DBN.
            final_parents = record["final"][op]["dbn"]["parents"].get(target, [])
            first = record["rounds"][0]["candidates"].get(op)
            kept_targets = set(first[0]["ledger"]["kept"]) if first else set()
            restored = {"restored": bool(back) and parent in final_parents,
                        "basis": back[0]["basis"] if back else None,
                        "round": back[0]["round"] if back else None,
                        "other_changes": [f"{e['action']} {e['parent']} -> {e['target']}"
                                          for e in others],
                        "exposure": drop_exposure(record, kept_targets)}  # fmt: skip
        found.append(
            {"run": record["run"], "condition": record["condition"], "setting": setting,
             "seed": record["seed"], "dropped_edge": dropped, "restoration": restored,
             "stop": record["stop"], "rounds": len(record["rounds"]),
             "loop_seconds": record["loop_seconds"],
             "two_outcomes": [r["determinism"]["two_outcomes"] for r in record["rounds"]],
             "has_answer_key": "no" if key is None else "partial" if key.get("partial") else "yes",
             "eval_every": eval_every_of(record), "operators": operators,
             "llm": llm_measures(record, key),
             "final_training": {k: v for k, v in record["final_training"].items()
                                if k != "evaluations"}}
        )  # fmt: skip
    return found


def eval_every_of(record: dict[str, Any]) -> int | None:
    """Steps between evaluations of a run.

    A record without the field was written before the interval could differ from the
    problem's own, so that one is taken. (It cannot be read off the evaluations: each
    falls on the first episode end after a multiple of the interval.)
    """
    if record.get("eval_every"):
        return int(record["eval_every"])
    return make_problem(record["domain"], record["passengers"] or 1).eval_every


def key_table(runs: list[dict[str, Any]], out: Path) -> list[str]:
    """The answer key per setting and operator: every node variable, and each kept set a
    run ended with. It shows whether any set of variables in scope can end the violations."""
    lines = ["", "## Simulator check: violating pairs per kept set", "",
             "Ground states are counted per operator instance, over the states in which the operator applies. \"every Skolem-constant variable\" keeps them all: violating pairs left there need an other-object variable, no edge can fix them.", "",
             "| setting | operator | kept variables | abstract-state-action pairs | violating pairs | share of ground states in a violating pair |", "|---|---|---|---|---|---|"]  # fmt: skip
    ended: dict[tuple[str, str], set[tuple[str, ...]]] = {}
    for run in runs:
        for operator, measured in run["operators"].items():
            if measured.get("evaluated"):
                ended.setdefault((run["setting"], operator), set()).add(tuple(measured["kept"]))
    for path in sorted((out / "keys").glob("*.json")):
        key = json.loads(path.read_text())
        for operator, found in key["operators"].items():
            everything = list(found["variables"])
            wanted = {tuple(sorted(everything)): "every Skolem-constant variable"}
            for kept in sorted(ended.get((key["setting"], operator), ())):
                wanted.setdefault(tuple(sorted(kept)), ", ".join(kept))
            for names, label in wanted.items():
                entry = next(
                    (s for s in found["kept_sets"] if tuple(sorted(s["kept"])) == names), None
                )
                if entry is None:
                    note_ = (
                        "not in the stored partial simulator check"
                        if key.get("partial")
                        else "not in the simulator check"
                    )
                    lines.append(f"| {key['setting']} | {operator} | {label} | {note_} | | |")
                    continue
                share = entry.get("share_of_ground_states")
                lines.append(
                    f"| {key['setting']} | {operator} | {label} | {entry['groups']} | "
                    f"{entry['violating']} | {'not stored' if share is None else share} |"
                )
    return lines


def spread(values: list[float]) -> str:
    """min / median / max of some numbers."""
    if not values:
        return "-"
    return f"{min(values):g} / {statistics.median(values):g} / {max(values):g}"


def total_known(values: list[int | None]) -> str:
    """Sum of the values that were recorded; "-" when none was."""
    known = [v for v in values if v is not None]
    return str(sum(known)) if known else "-"


def total(rows: list[dict[str, Any]], name: str) -> str:
    """Sum of one count over the runs of a row; "-" when there is no answer key for it."""
    return "-" if rows[0][name] is None else str(sum(r[name] for r in rows))


def llm_tables(runs: list[dict[str, Any]], out: Path) -> list[str]:
    """The tables of the LLM conditions (empty when none was run or generated)."""
    lines: list[str] = []
    generations = generation_rows(out)
    if generations:
        # Main numbers: tokens and seconds per answer received (retries included). The
        # reasoning/answer split follows, with how it was obtained: Ollama gives only the
        # total, so there the split is an estimate by characters.
        columns = ("domain", "generation", "operator", "model", "temperature", "max tokens",
                   "context", "distinct DBNs", "calls", "unreadable answers", "retries",
                   "failures", "duplicates", "tokens per call", "seconds per call",
                   "reasoning tokens", "answer tokens", "token split")  # fmt: skip
        lines += ["", "## Starting DBNs from the LLM, per generation", "",
                  "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]  # fmt: skip
        for g in generations:
            attempts = g.get("attempts", [])

            def values(key: str, attempts: list[dict[str, Any]] = attempts) -> list[float]:
                return [a[key] for a in attempts if a.get(key) is not None]

            def per_call(key: str, digits: int) -> str:
                found = values(key)
                return f"{sum(found) / len(found):.{digits}f}" if found else "-"

            def summed(key: str) -> str:
                found = values(key)
                return str(int(sum(found))) if found else "-"

            splits = sorted({a["token_split"] for a in attempts if a.get("token_split")})
            cells = (g["domain"], g["generation"], g["operator"], g["model"], g["temperature"],
                     g.get("max_tokens", "-"), g.get("context") or "-", g["distinct"],
                     g["calls"], len(g["unreadable"]), g.get("retries", "-"),
                     len(g.get("failures", [])), len(g["duplicates"]),
                     per_call("completion_tokens", 0), per_call("elapsed_s", 1),
                     summed("reasoning_tokens"), summed("answer_tokens"),
                     ", ".join(splits) or "-")  # fmt: skip
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    found = [r for r in runs if r.get("llm")]
    if not found:
        return lines
    # Runs ranked by different scorings are never pooled: the scoring is part of the row.
    by: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for run in found:
        scoring = run["llm"].get("scoring", OLD_SCORING)
        for operator, measured in run["llm"]["operators"].items():
            key = (run["condition"], run["setting"], operator, scoring)
            by.setdefault(key, []).append(measured)
    lines += ["", "## LLM conditions, per operator", "",
              "Sums are over the runs of the row. \"best\" is the candidate placed first in the last round; \"all\" is every candidate.", "",
              "| condition | setting | operator | runs | starting candidates | wrong edges added (best / all) | rounds until no several-suspects constraint is left | runs that never got there | several-suspects constraints at the end | LLM picks among several suspects, all: correct / wrong / unconfirmed / no true parent offered | removals, all: removed / harmful / added again | how often the best candidate changed | top two ranked again on their own logs (runs per outcome) | share of the candidate's abstract-state-action pairs that appear in the shared log, last round | scoring (runs) | groups resolved only through a mixed pair (best, last round) |", "|" + "---|" * 16]  # fmt: skip
    for (condition, setting, operator, scoring), ops in sorted(by.items()):
        until = [o["rounds_until_no_open_tie"] for o in ops]
        picks = [o["picks_all"] for o in ops]
        removed = [o["removals_all"] for o in ops]
        ranking = Counter(o["top_two_ranking"] for o in ops)
        shares = [
            s for o in ops if o["group_shares"] for s in o["group_shares"][-1] if s is not None
        ]
        wrong_best = (
            "-" if ops[0]["wrong_edges_best"] is None else sum(o["wrong_edges_best"] for o in ops)
        )
        wrong_all = (
            "-" if ops[0]["wrong_edges_all"] is None else sum(o["wrong_edges_all"] for o in ops)
        )
        lines.append(
            f"| {condition} | {setting} | {operator} | {len(ops)} | "
            f"{spread([o['starting_candidates'] for o in ops])} | {wrong_best} / {wrong_all} | "
            f"{spread([u for u in until if u is not None])} | {sum(u is None for u in until)} | "
            f"{spread([o['open_ties_at_end'] for o in ops if o['open_ties_at_end'] is not None])} | "
            f"{total(picks, 'correct')} / {total(picks, 'wrong')} / {total(picks, 'unconfirmed')} / "
            f"{total(picks, 'no_true_parent_among_candidates')} | "
            f"{total(removed, 'removed')} / {total(removed, 'harmful')} / "
            f"{total(removed, 'removed_then_added_again')} | "
            f"{spread([o['ranks']['best_changed'] for o in ops])} | "
            f"{'-' if set(ranking) == {'-'} else dict(ranking)} | {spread(shares) if shares else NO_KEY} | "
            f"{ {scoring: len(ops)} } | "
            f"{total_known([o.get('mixed_only_best_last') for o in ops])} |"
        )
    return lines + score_table(runs)


def tables(runs: list[dict[str, Any]], out: Path) -> list[str]:
    """The tables as Markdown."""
    lines = ["# Experiment 1: tables", "",
             f"Git hash `{_git_hash()}`. Domain type: deterministic. {len(runs)} runs.", "",
             "Numbers written a / b / c are the smallest, the median and the largest over the runs of the row.", "",
             *GLOSSARY]  # fmt: skip
    by: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        if run["condition"] != "1e":
            by.setdefault((run["condition"], run["setting"]), []).append(run)
    lines += ["## Runs", "",
              "| condition | setting | runs | stopped because | rounds | logs in which one ground state and action had two results | final success | first evaluation with success 0.9 (steps) | final return | simulator check | steps between evaluations |", "|" + "---|" * 11]  # fmt: skip
    for (condition, setting), found in sorted(by.items()):
        training = [r["final_training"] for r in found]
        solved = [t["steps_to_success_0.9"] for t in training]
        lines.append(
            f"| {condition} | {setting} | {len(found)} | {dict(Counter(r['stop'] for r in found))} | "
            f"{spread([r['rounds'] for r in found])} | {sum(any(r['two_outcomes']) for r in found)} | "
            f"{spread([t['final_success'] for t in training])} | "
            f"{spread([s for s in solved if s is not None])} (never: {sum(s is None for s in solved)}) | "
            f"{spread([t['final_return'] for t in training])} | "
            f"{found[0]['has_answer_key']} | {found[0]['eval_every']} |"
        )
    lines += ["", "\"First evaluation with success 0.9\" has the resolution of the evaluation interval. In 1a and 1e the Taxi interval is 20,000 steps of a 100,000-step run, so those numbers are limited by it and say little about learning speed; 1b to 1d evaluate every 5,000 steps."]  # fmt: skip
    lines += ["", "## Per operator", "",
              "Edge changes are summed over the runs of the row; correct and wrong are against the simulator check.", "",
              "| condition | setting | operator | final kept variables | edges added / removed / replaced | per reason | correct / wrong | abstract-state-action pairs at the end: needs an other-object variable | undecided (several suspects) | undecided (mixed) | fixed | runs in which the pairs needing an other-object variable are exactly the violating pairs | runs with such a pair that is not a violating pair | violating pairs not found to need an other-object variable | violating pairs | share of ground states in a violating pair | reach (detected pairs / violating pairs) | visited (violating pairs whose abstract state and action appear in the log) | several-suspects constraints left | kept variables found without parents | mismatches compared per log | seconds of the comparison per log | kept variables whose next value could not be compared |", "|" + "---|" * 23]  # fmt: skip
    for (condition, setting), found in sorted(by.items()):
        for operator in sorted(found[0]["operators"]):
            ops = [r["operators"][operator] for r in found if r["operators"][operator]["evaluated"]]
            if not ops:
                lines.append(
                    f"| {condition} | {setting} | {operator} | not evaluated |" + " |" * 19
                )
                continue
            basis: Counter[str] = Counter()
            for o in ops:
                basis.update({k: v for k, v in o["counts_per_basis"].items() if k != "hidden"})
            keyed = [o["answer_key"] for o in ops if o["answer_key"] not in NOT_KEYED]
            status = {s: spread([o["groups_by_status"][s] for o in ops])
                      for s in (UNFIXABLE, OPEN_TIE, OPEN_HIDDEN, RESOLVED)}  # fmt: skip
            correct = "-" if ops[0]["correct"] is None else (
                f"{sum(o['correct'] for o in ops)} / {sum(o['wrong'] for o in ops)}")  # fmt: skip
            reach = [k["reach"] for k in keyed if k["reach"] is not None]
            visited = [k["visited"] for k in keyed if k["visited"] is not None]
            shares = [k["share_of_ground_states_in_violating"] for k in keyed]
            shares = [x for x in shares if x is not None]
            lines.append(
                f"| {condition} | {setting} | {operator} | "
                f"{dict(Counter(', '.join(o['kept']) for o in ops))} | "
                f"{sum(o['added'] for o in ops)} / {sum(o['removed'] for o in ops)} / {sum(o['replaced'] for o in ops)} | "
                f"{ {SHOWN[k]: v for k, v in basis.items() if v} or 'none'} | {correct} | {status[UNFIXABLE]} | {status[OPEN_TIE]} | "
                f"{status[OPEN_HIDDEN]} | {status[RESOLVED]} | "
                + (f"{sum(k['unfixable_equals_violating'] for k in keyed)} of {len(keyed)}"
                   + (f" ({len(ops) - len(keyed)} run(s) without a simulator check)"
                      if len(keyed) < len(ops) else "") + " | "
                   +
                   f"{sum(bool(k['only_in_log']) for k in keyed)} | "
                   f"{spread([len(k['only_in_key']) for k in keyed])} | "
                   f"{spread([k['violating_groups'] for k in keyed])} | "
                   f"{spread(shares) if shares else 'not stored'} | "
                   f"{spread(reach) if reach else 'no violating pair'} | "
                   f"{spread(visited) if visited else ('no violating pair' if not reach else 'rows not stored')} | "
                   if keyed else (f"{ops[0]['answer_key']} | " * 7))
                + f"{dict(Counter(t for o in ops for t in o['open_ties'])) or 'none'} | "
                f"{dict(Counter(t for o in ops for t in o['no_parents_found'])) or 'none'} | "
                f"{spread([p for o in ops for p in o['pairs_compared_per_log']])} | "
                f"{spread([s for o in ops for s in o['model_test_seconds_per_log']])} | "
                f"{dict(Counter(v for o in ops for v in o['not_compared'])) or 'none'} |"
            )  # fmt: skip
    dropped = [r for r in runs if r["condition"] == "1e"]
    if dropped:
        lines += ["", "## Condition 1e: one needed edge taken away", "",
                  "| edge taken away (operator, parent -> target) | runs | restored | reason of the restoring change | round | runs with any other edge change | the other changes | target is compared (a kept variable, the reward or the ending) | exposed in round 0 by a one-suspect mismatch | by several-suspects mismatches only | never exposed | of these uncertain |", "|" + "---|" * 12]  # fmt: skip
        per: dict[str, list[dict[str, Any]]] = {}
        for run in dropped:
            per.setdefault(run["dropped_edge"], []).append(run["restoration"])
        for edge, found_r in sorted(per.items()):
            op, parent, target = edge.split("|")
            others = Counter(c for r in found_r for c in r["other_changes"])
            lines.append(
                f"| {op}: {parent} -> {target} | {len(found_r)} | "
                f"{sum(r['restored'] for r in found_r)} | "
                f"{dict(Counter(SHOWN[r['basis']] for r in found_r))} | "
                f"{dict(Counter(r['round'] for r in found_r))} | "
                f"{sum(bool(r['other_changes']) for r in found_r)} | {dict(others) or 'none'} | "
                f"{'yes' if found_r[0]['exposure']['compared'] else 'no'} | "
                + " | ".join(str(sum(r["exposure"]["class"] == c for r in found_r))
                             for c in (BY_PROVEN, BY_TIE, NEVER))
                + f" | {sum(r['exposure']['uncertain'] for r in found_r)} |"
            )  # fmt: skip
        lines += ["", f"All edges: restored in {sum(r['restored'] for r in map(lambda x: x['restoration'], dropped))} of {len(dropped)} runs; "
                  f"runs with any other edge change: {sum(bool(r['restoration']['other_changes']) for r in dropped)}.",
                  "", "The stored round holds the edge report after the repair, so \"one-suspect mismatch\" is read off the change itself (an edge added in round 0 on a mismatch in which one variable alone differs). An edge whose target is not compared cannot be exposed: the next value of a variable the abstraction does not keep is never a target."]  # fmt: skip
    lines += key_table(runs, out)
    lines += llm_tables(runs, out)
    reference = sorted((out / "reference").glob("*.json"))
    if reference:
        lines += ["", "## Reference rows (no loop)", "",
                  "| abstraction | setting | runs | final success | first evaluation with success 0.9 (steps) | final return | table size per operator |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        ref: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for path in reference:
            r = json.loads(path.read_text())
            # Records written before the domain was stored are Taxi.
            domain = r.get("domain", "taxi")
            setting = f"taxi_p{r['passengers']}" if domain == "taxi" else domain
            ref.setdefault((r["abstraction"], setting), []).append(r)
        for (name, setting), found_ref in sorted(ref.items()):
            solved = [r["steps_to_success_0.9"] for r in found_ref]
            sizes = {op: spread([r["table_sizes"][op] for r in found_ref])
                     for op in found_ref[0]["table_sizes"]}  # fmt: skip
            lines.append(
                f"| {name} | {setting} | {len(found_ref)} | "
                f"{spread([r['final_success'] for r in found_ref])} | "
                f"{spread([s for s in solved if s is not None])} (never: {sum(s is None for s in solved)}) | "
                f"{spread([r['final_return'] for r in found_ref])} | {sizes} |"
            )
        lines += ["", "Table sizes of the loop's final abstraction (final training run):", ""]
        for (condition, setting), found in sorted(by.items()):
            sizes = {op: spread([r["final_training"]["table_sizes"][op] for r in found])
                     for op in found[0]["final_training"]["table_sizes"]}  # fmt: skip
            lines.append(f"- {condition}, {setting}: {sizes}")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="results/dynabs/exp1")
    args = parser.parse_args(argv)
    out = Path(args.out)
    with run_log("dynabs_exp1_analyse", out, sys.argv[1:] if argv is None else argv):
        runs = measures(out)
        (out / "summary.json").write_text(
            json.dumps({"git_hash": _git_hash(), "runs": runs}, indent=1)
        )
        (out / "tables.md").write_text("\n".join(tables(runs, out)) + "\n")
        note(f"{len(runs)} runs; wrote {out / 'summary.json'} and {out / 'tables.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
