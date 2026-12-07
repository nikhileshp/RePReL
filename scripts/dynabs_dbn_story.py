"""How one run's final DBN was built: the events, from the stored rows (no new run).

The run record has every DBN before and after each round, the edge changes, the ties, the
LLM picks and the scores, but not the ground state mismatch behind each change. This module
replays the update on the stored rows of every round (``raw/<run>/round_<r>_<op>``),
checks that the replay gives the stored DBN after every round (else it stops), and finds,
for every change, the earliest pair of logged rows that shows it:

- an edge from one suspect: two rows that agree on every variable in scope except the
  parent, on the out-of-scope part and on the action, with different target values;
- several suspects: the same with exactly the suspects differing;
- other-object: rows that agree on every variable in scope and the action, with different
  out-of-scope parts and target values; mixed: some variable in scope and the
  out-of-scope part differ, the target's parents agree.

"Earliest" is the pair whose later row has the smallest step. The ground states are rebuilt
from the rows: the variables in scope with the operator's own object, the other objects'
atoms from the out-of-scope part (their names are not stored: the other objects of the
same type are named in order), and the fixed atoms (walls) of a stored example state.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import problem_of
from dynabs_exp1_coverage import _table

from reprel.abstraction.dbn import DBNError, make_dbn
from reprel.core.state import Atom, State
from reprel.data_driven.stored import load_rows
from reprel.dynabs import loop
from reprel.dynabs.model import restrict, to_dict
from reprel.dynabs.settings import Settings

ROLE = re.compile(r"^[A-Z]$")
SLOT = re.compile(r"^[A-Z][A-Za-z]+$")
ATOM = re.compile(r"^(\w+)\((.*)\)$")


@dataclass
class Rows:
    """The in-scope rows of one round and operator, coded for pair searches."""

    columns: tuple[str, ...]
    actions: tuple[str, ...]
    step: np.ndarray
    action: np.ndarray
    cols: np.ndarray  # rows x columns: code of each column's value
    hidden: np.ndarray
    outcome: dict[str, np.ndarray]  # target -> code of its value
    decode: dict[str, list[Any]]  # target -> value of each code
    atoms: Callable[[int], list[str]]  # row -> the ground state's atoms
    state: Callable[[int], State]
    values: list[tuple[Any, ...]] = field(default_factory=list)
    now: np.ndarray = field(default_factory=lambda: np.zeros(0))
    own: str = ""

    def value(self, row: int, column: str) -> str:
        """A column's value in a row, in words."""
        v = self.values[int(self.now[row])][self.columns.index(column)]
        return _words(v)

    def target_value(self, row: int, target: str) -> str:
        return str(self.decode[target][int(self.outcome[target][row])])


def _words(v: tuple[Any, ...]) -> str:
    if v == ():
        return "false"
    if v == ((),):
        return "true"
    return ", ".join(",".join(a) for a in v)


def _fill(template: str, value: tuple[Any, ...], own: str) -> list[str]:
    """The atoms of one column's value (``at(P,Location)`` with ``(('l_7_0',),)``)."""
    m = ATOM.match(template)
    assert m is not None, template
    pred, args = m.group(1), m.group(2).split(",")
    found = []
    for filled in value:
        slots = iter(filled)
        out = [own if ROLE.match(a) else next(slots) if SLOT.match(a) else a for a in args]
        found.append(f"{pred}({','.join(out)})")
    return found


def parse_atom(text: str) -> Atom:
    m = ATOM.match(text)
    assert m is not None, text
    return Atom(m.group(1), tuple(a for a in m.group(2).split(",") if a))


def load(path: Path) -> Rows:
    """The stored rows of one round and operator (in scope only)."""
    table, arrays = _table(path)
    _, _, extra = load_rows(path)
    scope = arrays["scope"]
    example = next(iter(table.examples.values()))
    own = example.args[0]
    kind = next(o.type for o in example.state.objects if o.name == own)
    others = sorted(o.name for o in example.state.objects if o.type == kind and o.name != own)
    dynamic = {ATOM.match(c).group(1) for c in table.columns}  # type: ignore[union-attr]
    fixed = [a for a in example.state.atoms if a.pred not in dynamic]
    hidden_parts = list(extra["hidden_values"])
    values = list(table.values)
    index = np.flatnonzero(scope)
    now = arrays["now"][index]
    per_column = [{v: i for i, v in enumerate(sorted({vals[j] for vals in values}, key=str))}
                  for j in range(len(table.columns))]  # fmt: skip
    width = len(table.columns)
    cols = np.array([[per_column[j][values[c][j]] for j in range(width)] for c in now],
                    dtype=np.int64).reshape(len(now), width)  # fmt: skip
    nxt = arrays["next"][index]
    outcome = {"reward": arrays["reward"][index], "terminated": arrays["done"][index]}
    decode: dict[str, list[Any]] = {"reward": list(table.rewards),
                                    "terminated": list(table.endings)}  # fmt: skip
    for j, c in enumerate(table.columns):
        codes = {v: i for i, v in enumerate(sorted({vals[j] for vals in values}, key=str))}
        outcome[c] = np.array([codes[values[n][j]] for n in nxt], dtype=np.int64)
        decode[c] = [_words(v) for v in sorted(codes, key=lambda v: codes[v])]

    def atoms(row: int) -> list[str]:
        found = []
        for j, c in enumerate(table.columns):
            found += _fill(c, values[int(now[row])][j], own)
        part = hidden_parts[int(arrays["hidden"][index[row]])]
        for name, signature in zip(others, part, strict=False):
            found += [a.replace("Q", name) for a in signature]
        return found

    def state(row: int) -> State:
        return State(frozenset({*fixed, *(parse_atom(a) for a in atoms(row))}),
                     example.state.objects)  # fmt: skip

    return Rows(tuple(table.columns), tuple(table.actions), arrays["step"][index],
                arrays["action"][index], cols, arrays["hidden"][index], outcome, decode,
                atoms, state, values, now, own)  # fmt: skip


def earliest_pair(rows: Rows, target: str, equal: Sequence[int], differ: Sequence[int],
                  hidden: str) -> tuple[int, int] | None:  # fmt: skip
    """The earliest pair of rows with different values of ``target`` that agree on the
    columns ``equal`` and the action, differ on every column of ``differ``, and whose
    out-of-scope parts are equal (``hidden="same"``) or not (``"differ"``)."""
    order = np.argsort(rows.step, kind="stable")
    seen: dict[tuple[Any, ...], list[int]] = {}
    out = rows.outcome[target]
    for r in order:
        key = (int(rows.action[r]), *(int(rows.cols[r, j]) for j in equal),
               *((int(rows.hidden[r]),) if hidden == "same" else ()))  # fmt: skip
        found = seen.setdefault(key, [])
        for q in found:
            if out[q] == out[r] or any(rows.cols[q, j] == rows.cols[r, j] for j in differ):
                continue
            if hidden == "differ" and rows.hidden[q] == rows.hidden[r]:
                continue
            return int(q), int(r)
        if len(found) < 64:
            found.append(int(r))
    return None


def pair_for(rows: Rows, target: str, suspects: Sequence[str]) -> tuple[int, int] | None:
    """One suspect or several: the others agree, the suspects all differ, same hidden."""
    differ = [rows.columns.index(s) for s in suspects if s in rows.columns]
    equal = [j for j in range(len(rows.columns)) if j not in differ]
    return earliest_pair(rows, target, equal, differ, "same")


def other_object_pair(rows: Rows, target: str) -> tuple[int, int] | None:
    return earliest_pair(rows, target, range(len(rows.columns)), [], "differ")


def mixed_pair(rows: Rows, target: str, parents: Sequence[str]) -> tuple[int, int] | None:
    """The target's parents agree; some other variable in scope and the hidden part differ."""
    equal = [rows.columns.index(p) for p in parents if p in rows.columns]
    rest = [j for j in range(len(rows.columns)) if j not in equal]
    best = None
    for j in rest:
        found = earliest_pair(rows, target, equal, [j], "differ")
        if found and (best is None or rows.step[found[1]] < rows.step[best[1]]):
            best = found
    return best


class ReplayTies:
    """Gives back the stored LLM picks of one candidate, in order (1c), without a call."""

    def __init__(self, picks: Sequence[dict[str, Any]]) -> None:
        self.picks = list(picks)

    def pick(self, dbn: Any, target: str, candidates: Sequence[str], conflict: Any) -> str | None:
        for i, p in enumerate(self.picks):
            if p["target"] == target and set(p["candidates"]) == set(candidates):
                return self.picks.pop(i)["chosen"]
        return None


class ReplayMismatch(RuntimeError):
    """The replay did not give the stored DBN."""


def replay(record: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Per operator, the final candidate's decisions in every round (checked against the
    stored DBNs): ``{op: [{"round", "rows", "decisions": [(dbn_in, changes)]}]}``."""
    names = {f.name for f in dataclasses.fields(Settings)}
    settings = Settings(**{k: v for k, v in record["settings"].items() if k in names})
    problem = problem_of(record["domain"], record["passengers"] or 1, record["condition"])
    # The LLM conditions draw over the restricted node set; 1g's empty start was made over
    # the full one (it lists other-object nodes, without edges). Use the one it was made on.
    full = problem.node_sets()
    nodes = {op: restrict(n) for op, n in full.items()}
    best = record["rounds"][-1]["best"]
    story: dict[str, Any] = {}
    for op, index in best.items():
        candidate = record["candidates"][op][index]
        ties = ReplayTies(candidate.get("picks", []))
        state = None
        story[op] = []
        for r, rd in enumerate(record["rounds"]):
            stored = next(c for c in rd["candidates"][op] if c["index"] == index)
            table, arrays = _table(folder / "raw" / record["run"] / f"round_{r}_{op}")
            seen: list[tuple[dict[str, Any], list[Any]]] = []
            original = loop.decide

            def spy(ledger: Any, report: Any, dbn: Any, *a: Any,
                    original: Any = original, seen: list[Any] = seen, **k: Any) -> Any:
                done = original(ledger, report, dbn, *a, **k)
                if done.changes:
                    seen.append((to_dict(dbn)["parents"], list(done.changes)))
                return done

            loop.decide = spy  # type: ignore[assignment]
            try:
                try:
                    start = make_dbn(nodes[op], stored["before"]["parents"])
                except DBNError:
                    start = make_dbn(full[op], stored["before"]["parents"])
                result = loop.feed(table, arrays, arrays["scope"], start, settings,
                                   state=state, tie_breaker=ties, round_index=r)  # fmt: skip
            finally:
                loop.decide = original  # type: ignore[assignment]
            if to_dict(result.dbn)["parents"] != stored["after"]["parents"]:
                raise ReplayMismatch(f"{record['run']} {op} round {r}")
            state = result.state
            story[op].append({"round": r, "rows": folder / "raw" / record["run"]
                              / f"round_{r}_{op}", "decisions": seen,
                              "ties": [dataclasses.asdict(t) for t in result.state.ties],
                              "before": stored["before"]["parents"],
                              "after": stored["after"]["parents"]})  # fmt: skip
    return story


def record_of(out: Path, run: str) -> dict[str, Any]:
    return json.loads((out / "runs" / f"{run}.json").read_text())
