"""The stored learner logs again, with the out-of-scope part of every row's ground state.

The stored rows hold the lifted values of each step, not its ground state. This script runs
the same training run again (same config and seed as ``scripts/data_driven_e1b_rows.py``,
source b, failure rule on) with a light hook that records, for every step of the operator,
the out-of-scope part of the ground state (``reprel.dynabs.rows.out_of_scope``). It checks
that the run is the stored one (same steps, actions and trajectories row by row) and then
runs the new conflict labels on the rows, with only the node variables addable.

    PYTHONHASHSEED=0 uv run python scripts/dynabs_hidden_rows.py --logs 3:1000 3:1001 3:1002 \
        [--rows results/dynabs/stage0] [--out results/dynabs/stage0_hidden] [--workers 3]

Writes ``<out>/raw/<log>.hidden.npz`` and ``.hidden.json`` (not in git), and
``<out>/labels.json`` and ``<out>/labels.md``. Domain type: deterministic.
"""

# ruff: noqa: E501  (table rows are kept on one line each)

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# The E1 script lies next to this one; running a script puts its folder on the import path.
from data_driven_e1 import OPERATOR, config

from reprel.data_driven.coded import CodedRows
from reprel.data_driven.stored import load_rows
from reprel.dynabs.evaluate import UNEXPLAINED, UNFIXABLE, Ledger, model_test
from reprel.dynabs.loop import feed
from reprel.dynabs.replay import additions, start_dbn, stored_nodes
from reprel.dynabs.rows import Hidden, LiftedActionRows, out_of_scope, view_of
from reprel.dynabs.settings import FROZEN
from reprel.execution import train
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.scripts.common import build_domain, build_planner, build_runner, build_schedule
from reprel.seeding import seed_everything

# Steps of a stored learner run, and the offset of its evaluation generator.
STEPS = 1_000_000
EVAL_OFFSET = 10_007
# The frozen-loop settings with the two rows of a conflict compared over the full ground state.
SETTINGS = dataclasses.replace(FROZEN, full_state=True)
SUPPORT = SETTINGS.min_support
# The stored answer key of the earlier experiments and its kept set of three variables.
ANSWER_KEY = Path("results/data_driven/e1/truth/truth.json")
KEY_SET = "hand (taxi.yaml)"
# The variable both loops added when rows were compared over the variables in scope only.
DEST = "dest(P,Location)"


class HiddenHook:
    """Records, per step of one operator, the code of the out-of-scope part of its state."""

    def __init__(self, domain: Any, spec: Any) -> None:
        """Nothing recorded yet."""
        self.domain, self.spec = domain, spec
        self.steps = 0
        self.values: dict[Hidden, int] = {}
        self.hidden: list[int] = []
        self.step: list[int] = []
        self.action: list[int] = []
        self.trajectory: list[int] = []

    def log(self, record: Any) -> None:
        """Take one ``TransitionRecord`` from the executor."""
        step_id = self.steps
        self.steps += 1
        if record.operator != self.spec.name:
            return
        op = self.spec.instantiate(record.args)
        part = out_of_scope(record.state, op, self.domain.static_predicates)
        self.hidden.append(self.values.setdefault(part, len(self.values)))
        self.step.append(step_id)
        self.action.append(self.domain.actions.index(record.action))
        self.trajectory.append(record.episode)


def collect(task: tuple[int, int, str, str]) -> dict[str, Any]:
    """Run one stored training run again and store the hidden part of its rows."""
    passengers, seed, rows, out = task
    name = f"b_{passengers}_true_{seed}"
    started = time.monotonic()
    cfg = config(passengers, True, STEPS)
    domain, planner = build_domain(cfg), build_planner(cfg)
    spec = next(s for s in planner.operator_specs if s.name == OPERATOR)
    hook = HiddenHook(domain, spec)
    runner, _ = build_runner(cfg, domain)
    train(
        runner, seed_everything(seed),
        total_steps=STEPS, eval_every=cfg.training.eval_every,
        eval_episodes=cfg.training.eval_episodes, eval_epsilon=cfg.training.eval_epsilon,
        schedule=build_schedule(cfg), eval_rng=seed_everything(seed + EVAL_OFFSET),
        logger=hook,  # type: ignore[arg-type]
        initial_eval=True,
    )  # fmt: skip
    _, arrays, _ = load_rows(Path(rows) / "raw" / name)
    # The run is the stored one if every row has the same step, action and trajectory.
    same = {
        key: bool(np.array_equal(arrays[key], np.array(getattr(hook, key), dtype=np.int64)))
        for key in ("step", "action", "trajectory")
    }
    folder = Path(out) / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{name}.hidden.npz", hidden=np.array(hook.hidden, np.int64))
    values = [list(map(list, part)) for part in hook.values]
    (folder / f"{name}.hidden.json").write_text(json.dumps(values))
    return {
        "log": name, "rows": len(hook.hidden), "stored_rows": len(arrays["step"]),
        "same_as_stored": same, "hidden_values": len(values),
        "seconds": round(time.monotonic() - started, 1),
    }  # fmt: skip


def load(rows: Path, out: Path, name: str) -> tuple[LiftedActionRows, dict[str, np.ndarray]]:
    """The stored table of a log with the hidden part of its rows added."""
    stored, arrays, _ = load_rows(rows / "raw" / name)
    hidden = np.load(out / "raw" / f"{name}.hidden.npz")["hidden"]
    parts = json.loads((out / "raw" / f"{name}.hidden.json").read_text())
    values: dict[Hidden, int] = {
        tuple(tuple(atoms) for atoms in part): code for code, part in enumerate(parts)
    }
    fields = {f.name: getattr(stored, f.name) for f in dataclasses.fields(CodedRows)}
    table = LiftedActionRows(**fields, hidden=hidden.tolist(), hidden_values=values)
    return table, {**arrays, "hidden": hidden}


def key_groups(passengers: int) -> set[str] | None:
    """The stored answer key's violating groups of the three hand-written variables.

    For the learner's setting (intrinsic reward, failure rule on). Each group is written as
    the key wrote it: the text of ((value, value, value), action). ``None`` when the key
    has no record for this number of passengers.
    """
    if not ANSWER_KEY.exists():
        return None
    for entry in json.loads(ANSWER_KEY.read_text())["exact"]:
        if (entry["passengers"], entry["reward"], entry["failure"]) == (
            passengers,
            "intrinsic",
            True,
        ):
            return set(entry["sets"][KEY_SET]["violating_cells"])
    return None


def identity(ledger: Ledger, view: Any, passengers: int) -> dict[str, Any]:
    """The groups unfixable in scope against the answer key's violating groups."""
    wanted = key_groups(passengers)
    found = ledger.supported(SUPPORT)
    unfixable = UNFIXABLE if ledger.pair_level else UNEXPLAINED
    mine = {repr((c.abstract_key, c.action)) for c in found if c.status == unfixable}
    other = {repr((c.abstract_key, c.action)) for c in found if c.status != unfixable}
    # Share of the logged rows that lie in a group labelled unexplained.
    codes, keys = view.project(list(ledger.kept))
    inside = np.array(
        [
            repr((keys[k], view.table.actions[a])) in mine
            for k, a in zip(codes[view.now].tolist(), view.action.tolist(), strict=True)
        ]
    )
    return {
        "kept": list(ledger.kept),
        "unexplained_groups": len(mine),
        "groups_with_another_label": sorted(other),
        "key_groups": None if wanted is None else len(wanted),
        "same_set": None if wanted is None else mine == wanted,
        "only_in_log": None if wanted is None else sorted(mine - wanted),
        "only_in_key": None if wanted is None else sorted(wanted - mine),
        "rows": len(view),
        "rows_in_unexplained_groups": int(inside.sum()),
        "share_of_rows": round(float(inside.mean()), 5) if len(inside) else None,
        # Pairs with different outcomes per group and target, per kind.
        "pairs_per_group": {
            f"{c.abstract_key} {c.action} / {c.target}": (
                dataclasses.asdict(c.pair_counts) if c.pair_counts else None
            )
            for c in sorted(found, key=lambda c: (repr(c.abstract_key), c.target))
        },
    }


def summary(ledger: Ledger) -> dict[str, Any]:
    """The conflicts of a ledger with support two: per status, per target, and examples."""
    found = ledger.supported(SUPPORT)
    cells = {(c.abstract_key, c.action) for c in found}
    per_cell: dict[Any, set[str]] = {}
    for c in found:
        per_cell.setdefault((c.abstract_key, c.action), set()).add(c.status)
    hidden = [c for c in found if c.hidden != ((), ())]
    return {
        "kept": list(ledger.kept),
        "groups": len(cells),
        "conflicts": len(found),
        "by_status": ledger.status_counts(SUPPORT),
        "by_target_and_status": {
            f"{target} / {status}": n
            for (target, status), n in sorted(Counter((c.target, c.status) for c in found).items())
        },
        "groups_by_status": dict(Counter("+".join(sorted(s)) for s in per_cell.values())),
        # Pair-level rule: the pairs with different outcomes per kind, the variables
        # proven, and the tie constraints ("at least one of these is needed").
        "pairs": ledger.pair_counts(SUPPORT) if ledger.pair_level else None,
        "proven": dict(Counter(f"{v} -> {c.target}" for c in found for v in c.proven)),
        "constraints": dict(
            Counter(f"{list(names)} for {c.target}" for c in found for names in c.constraints)
        ),
        # Hidden-type pairs per conflict: the smallest, the median and the largest, and how
        # many conflicts have none.
        "hidden_pairs": {
            "min": min((c.hidden_pairs for c in found), default=0),
            "median": float(np.median([c.hidden_pairs for c in found])) if found else 0.0,
            "max": max((c.hidden_pairs for c in found), default=0),
            "conflicts_with_none": sum(c.hidden_pairs == 0 for c in found),
        },
        "candidates": dict(Counter(", ".join(c.candidates) or "(none)" for c in found)),
        "out_of_scope_predicates": dict(
            Counter(
                " | ".join(sorted({a.split("(")[0] for side in c.hidden for a in side}))
                for c in hidden
            )
        ),
        "examples": [
            {"target": c.target, "status": c.status, "key": str(c.abstract_key), "action": c.action,
             "in_scope": list(c.candidates), "out_of_scope": [list(c.hidden[0]), list(c.hidden[1])],
             "rows": [list(pair) for pair in c.ground_ids]}
            for c in hidden[:3]
        ],
    }  # fmt: skip


@traced
def label(rows: Path, out: Path, name: str) -> dict[str, Any]:
    """The new labels on one log, node variables only."""
    table, arrays = load(rows, out, name)
    variables = list(table.own_columns)
    nodes = stored_nodes(OPERATOR, variables)
    scope = arrays["scope"]
    start = [v for v in ("at(taxi,Location)", "at(P,Location)", "in(P,taxi)") if v in variables]
    result = feed(table, arrays, scope, start_dbn(nodes, start), SETTINGS, variables=variables)
    old = feed(table, arrays, scope, start_dbn(nodes, start), FROZEN, variables=variables)
    whole = view_of(table, arrays, scope, variables)
    with_dest = start_dbn(nodes, [*start, DEST])
    passengers = int(name.split("_")[1])
    return {
        "log": name,
        "identity": identity(result.ledger, whole, passengers),
        "full_state_additions": additions(result.state),
        "in_scope_only_additions": additions(old.state),
        "full_state_open_ties": [[t.target, list(t.candidates)] for t in result.open_ties],
        # The conflicts the new labels end with (nothing or something added).
        "full_state_end": summary(result.ledger),
        # The groups left after the earlier rule added dest(P,Location), under both labels.
        "after_dest_in_scope_only": summary(model_test(whole, with_dest)),
        "after_dest_full_state": summary(model_test(whole, with_dest, full_state=True)),
    }


def report(collected: list[dict[str, Any]], labelled: list[dict[str, Any]], argv: str) -> list[str]:
    """The labels as a short Markdown report."""
    lines = [
        "# The pair-level rule on the stored learner logs, node variables only", "",
        f"Git hash `{_git_hash()}`; `PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'not set')} uv run python scripts/dynabs_hidden_rows.py {argv}`. Domain type: deterministic.", "",
        "Settings: support two, a check every 1,000 steps, waiting on ties, no removal, no edge check; start: taxi cell, passenger cell, passenger in taxi. The only change from the gate is the pair-level rule: every pair of rows of a group with different outcomes is compared over the full ground state.", "",
        "## The runs are the stored ones", "",
        "| log | rows now / stored | same step, action, trajectory row by row | distinct out-of-scope parts |", "|---|---|---|---|",
    ]  # fmt: skip
    for c in collected:
        lines.append(
            f"| {c['log']} | {c['rows']} / {c['stored_rows']} | {c['same_as_stored']} | {c['hidden_values']} |"
        )
    lines += ["", "## Additions", "",
              "| log | rows compared over variables in scope only | over the full ground state | open ties (full state) |", "|---|---|---|---|"]  # fmt: skip
    for r in labelled:
        lines.append(
            f"| {r['log']} | {r['in_scope_only_additions']} | {r['full_state_additions']} | {r['full_state_open_ties']} |"
        )
    lines += ["", "## The groups unfixable in scope against the answer key", "",
              f"Answer key: `{ANSWER_KEY}`, kept set `{KEY_SET}`, intrinsic reward, failure rule on. Groups are compared by identity: (abstract state, action).", "",
              "| log | kept at the end | groups unfixable in scope | groups with another status | violating groups in the key | same set | only in the log | only in the key | logged rows in those groups / rows (share) |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in labelled:
        i = r["identity"]
        lines.append(
            f"| {r['log']} | {i['kept']} | {i['unexplained_groups']} | {i['groups_with_another_label']} | {i['key_groups']} | {i['same_set']} | {i['only_in_log']} | {i['only_in_key']} | {i['rows_in_unexplained_groups']} / {i['rows']} ({i['share_of_rows']}) |"
        )
    lines += [
        "",
        "Pairs with different outcomes per group and target, per kind (a pair is two different (values in scope, out-of-scope part) of the group seen with different outcomes of the target; pairs with the same outcome are not counted):",
        "",
    ]
    for r in labelled:
        lines.append(f"- {r['log']}: {r['identity']['pairs_per_group']}")
    for title, key in (
        ("Conflicts at the end with the full ground state compared", "full_state_end"),
        (
            "The groups left after `dest(P,Location)` is added, labelled over variables in scope only",
            "after_dest_in_scope_only",
        ),
        ("The same groups, labelled over the full ground state", "after_dest_full_state"),
    ):
        lines += ["", f"## {title}", "", "Conflicts with support two. A group is an (abstract state, action); a conflict is a group and a target.", "",
                  "| log | kept | groups | conflicts by status | by target and status | groups by status | pairs by kind | proven | tie constraints | hidden-type pairs per conflict | in-scope variables named | out-of-scope predicates that differ |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in labelled:
            s = r[key]
            lines.append(
                f"| {r['log']} | {s['kept']} | {s['groups']} | {s['by_status']} | {s['by_target_and_status']} | {s['groups_by_status']} | {s['pairs']} | {s['proven']} | {s['constraints']} | {s['hidden_pairs']} | {s['candidates']} | {s['out_of_scope_predicates']} |"
            )
    lines += [
        "",
        "## Example conflicts with their out-of-scope difference (full ground state, after `dest(P,Location)`)",
        "",
    ]
    for r in labelled:
        for e in r["after_dest_full_state"]["examples"][:2]:
            lines.append(
                f"- {r['log']}: target {e['target']}, status {e['status']}, action {e['action']}, key {e['key']}; in scope: {e['in_scope']}; out of scope, row 1: {e['out_of_scope'][0]}; row 2: {e['out_of_scope'][1]}; rows (trajectory, step): {e['rows']}"
            )
    return lines


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", required=True, help="passengers:seed, e.g. 3:1000")
    parser.add_argument("--rows", default="results/dynabs/stage0")
    parser.add_argument("--out", default="results/dynabs/stage0_hidden")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--labels-only", action="store_true", help="use the stored hidden parts")
    args = parser.parse_args(argv)
    rows, out = Path(args.rows), Path(args.out)
    pairs = [tuple(map(int, text.split(":"))) for text in args.logs]
    with run_log("dynabs_hidden_rows", out, argv):
        record = out / "collected.json"
        if args.labels_only:
            collected = json.loads(record.read_text())
        else:
            tasks = [(n, seed, str(rows), str(out)) for n, seed in pairs]
            with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
                collected = pool.map(collect, tasks, chunksize=1)
            record.write_text(json.dumps(collected, indent=1))
        for c in collected:
            note(f"{c['log']}: same as stored {c['same_as_stored']}, {c['seconds']} s")
        labelled = [label(rows, out, f"b_{n}_true_{seed}") for n, seed in pairs]
        (out / "labels.json").write_text(
            json.dumps(
                {"git_hash": _git_hash(), "collected": collected, "logs": labelled}, indent=1
            )
        )
        command = " ".join(sys.argv[1:] if argv is None else argv)
        (out / "labels.md").write_text("\n".join(report(collected, labelled, command)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
