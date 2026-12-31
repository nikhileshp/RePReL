"""What one recorded episode holds, for every family of domains.

A step shows the ground side (the state's atoms, the applicable ground actions) and the abstract
side (the abstract state, the abstract action of every ground action, its Q-value) of one decision,
and the operator that made it. ``Recording`` keeps the episodes of one method on one test set, with
every distinct state and decision stored once.
"""

from __future__ import annotations

import gzip
import os
import pickle
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# policies and raw recordings are not in git; policy_replay/ holds policies/ and raw/
STORE = Path(os.environ.get("POLICY_REPLAY", "/mnt/project-files/policy_replay"))
EPISODES = 8  # recorded per seed and mode, of the starts that were scored
MODES = {"zero": "zero-shot", "warm": "few-shot", "long": "few-shot, 1M steps",
         "cold": "learned from scratch"}


def text(v: Any) -> str:
    """One value of an abstract state or action, as shown."""
    if isinstance(v, bool | None):
        return {True: "yes", False: "no", None: "none"}[v]
    if isinstance(v, frozenset | set):
        return "{" + ", ".join(sorted(map(text, v))) + "}"
    if isinstance(v, tuple | list):
        return "(" + ", ".join(map(text, v)) + ")"
    return f"{v:g}" if isinstance(v, float) else str(v)


def layout_map(states: Iterable) -> dict:
    """The cells of a layout and the type of its other objects, from its states."""
    objects = {o for s in states for o in s.objects}
    return {"cells": sorted(o.name for o in objects if o.name.startswith("l_")),
            "types": {o.name: o.type for o in sorted(objects, key=lambda o: o.name)
                      if not o.name.startswith("l_")}}


def picked(n: int) -> list[int]:
    """The starts whose episodes are kept: EPISODES of ``n``, evenly spread."""
    return sorted({i * n // EPISODES for i in range(EPISODES)})


@dataclass(frozen=True)
class Decision:
    """One state in which an operator (None: no operators) has to act."""

    operator: str | None  # with its arguments
    layout: str
    atoms: tuple[str, ...]
    abstract: tuple[str, ...] | None  # values of the method's state features; None: ground
    seen: bool  # the abstract state occurs in training
    actions: tuple[tuple[str, tuple[str, ...], bool], ...]  # ground, abstract, seen in training


@dataclass
class Episode:
    mode: str
    seed: int
    start: int
    fewest: int | None  # steps of the plan with every operator done in its fewest steps
    steps: list[tuple[Decision, int, list[float | None]]]  # decision, action taken, Q per action
    end: str  # done, failed, unseen or slow
    last: tuple[str, ...]  # atoms after the last action


@dataclass
class Recording:
    domain: str
    set: str
    method: str
    features: dict[str, dict[str, list[str]]]  # operator -> {"phi": names, "psi": names}
    success: dict[str, dict[int, float]] = field(default_factory=dict)  # mode -> seed -> share
    episodes: list[Episode] = field(default_factory=list)
    note: str = ""
    maps: dict[str, dict] = field(default_factory=dict)  # layout -> its cells and object types

    def share_parts(self) -> None:
        """One copy of every equal decision and atom, which makes the file small."""
        memo: dict = {}

        def one(d: Decision) -> Decision:
            return memo.setdefault(d, d)

        for e in self.episodes:
            e.steps = [(one(d), a, q) for d, a, q in e.steps]


def slug(*parts: str) -> str:
    return "__".join(p.replace(" ", "_").replace("/", "-") for p in parts)


def save(obj: Any, *path: str) -> Path:
    f = STORE.joinpath(*path)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(pickle.dumps(obj), 5))
    tmp.replace(f)
    return f


def load(f: Path) -> Any:
    return pickle.loads(gzip.decompress(f.read_bytes()))  # noqa: S301 - written by ``save``


def recorded(domain: str, set_name: str, method: str) -> bool:
    return (STORE / "raw" / domain / (slug(set_name, method) + ".pkl.gz")).exists()


def save_recording(r: Recording) -> None:
    r.share_parts()
    save(r, "raw", r.domain, slug(r.set, r.method) + ".pkl.gz")


def recordings(domain: str) -> Iterable[Recording]:
    for f in sorted((STORE / "raw" / domain).glob("*.pkl.gz")):
        yield load(f)
