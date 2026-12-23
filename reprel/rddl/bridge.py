"""Bridge between pyRDDLGym environments and RePReL's relational states.

An RDDL domain here has object-grounded boolean action-fluents (``move(?c)``, ``pickup(?p)``)
and ``max-nondef-actions = 1``. The bridge

* turns pyRDDLGym's grounded fluent dict (``taxi-at___l_0_1: True``) into a ``State`` of the
  same atoms the Python domain uses (``at(taxi, l_0_1)``), so the HTN planner, phi and beta
  run unchanged;
* names ground actions as atoms (``move(l_0_1)``) and converts them to pyRDDLGym's keys;
* computes the applicable actions Â(s) = {a : s |= pre(a)} from the domain's
  ``action-preconditions``.

pyRDDLGym has no type hierarchy, so a predicate over several types (``at(X, L)``) is split per
type in RDDL (``taxi-at(?l)``, ``at(?p, ?l)``). An ``AtomMap`` says how each fluent maps back:
argument positions of the fluent, or constant object names, in the atom's argument order.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State

RDDL_DIR = Path(__file__).resolve().parent
SEP = "___"  # pyRDDLGym: fluent name / objects
OBJ_SEP = "__"  # pyRDDLGym: between objects


def ground_key(name: str, args: Sequence[str]) -> str:
    """pyRDDLGym's key of a ground fluent: ``move___l_0_1``, ``nbr___a__b``."""
    return name if not args else name + SEP + OBJ_SEP.join(args)


def split_key(key: str) -> tuple[str, tuple[str, ...]]:
    if SEP not in key:
        return key, ()
    name, rest = key.split(SEP, 1)
    return name, tuple(rest.split(OBJ_SEP))


def action_atom(key: str) -> str:
    """``move___l_0_1`` -> ``move(l_0_1)``."""
    name, args = split_key(key)
    return f"{name}({','.join(args)})"


def action_key(action: str) -> str:
    """``move(l_0_1)`` -> ``move___l_0_1``."""
    atom = Atom.parse(action)
    return ground_key(atom.pred, atom.args)


@dataclass(frozen=True)
class AtomMap:
    """Map a boolean RDDL fluent to a RePReL atom.

    ``args`` lists the atom's arguments: an int is a position in the fluent's arguments, a
    str is a constant object name. ``AtomMap("at", ("taxi", 0))`` maps ``taxi-at(l)`` to
    ``at(taxi, l)``.
    """

    pred: str
    args: tuple[int | str, ...]
    # An int-valued fluent: its value v is the atom's last argument, the object ``<level>v``
    # (``hp(agent, hp3)``). A value of 0 has no atom unless ``zero``.
    level: str | None = None
    zero: bool = False

    def atom(self, fluent_args: Sequence[str], value: Any = True) -> Atom:
        args = tuple(fluent_args[a] if isinstance(a, int) else a for a in self.args)
        return Atom(self.pred, args if self.level is None else (*args, f"{self.level}{int(value)}"))


@dataclass(frozen=True)
class Adapter:
    """How a domain's RDDL fluents and objects read as RePReL atoms and objects."""

    name: str
    # RDDL fluent (state or non-fluent) -> atom; fluents not listed are not atoms.
    atoms: Mapping[str, AtomMap]
    # RDDL type -> RePReL type (types not listed keep their name), or a function of the object.
    types: Mapping[str, str | Callable[[str], str]] = field(default_factory=dict)
    # Objects the RDDL model does not declare (e.g. the single taxi), with RePReL types.
    extra_objects: tuple[Obj, ...] = ()

    @property
    def domain_file(self) -> Path:
        return RDDL_DIR / self.name / "domain.rddl"

    def objects(self, model: Any) -> frozenset[Obj]:
        def kind(t: str, o: str) -> str:
            k = self.types.get(t, t)
            return k if isinstance(k, str) else k(o)

        objs = {
            Obj(o, kind(t, o))
            for t, names in model.type_to_objects.items()
            if t not in model.enum_types
            for o in names
        }
        return frozenset(objs | set(self.extra_objects))

    def state(self, fluents: Mapping[str, Any], model: Any) -> State:
        """RePReL state of a grounded fluent dict (state fluents and non-fluents)."""
        atoms: set[Atom] = set()
        for key, value in fluents.items():
            name, args = split_key(key)
            amap = self.atoms.get(name)
            if amap is not None and (bool(value) or amap.zero):
                atoms.add(amap.atom(args, value))
        return State(frozenset(atoms), self.objects(model))


class RDDLEnv:
    """A pyRDDLGym environment that speaks RePReL atoms.

    ``reset()`` and ``step(action)`` return ``State`` objects (static atoms included);
    actions are ground action atoms such as ``"pickup(p1)"``.
    """

    def __init__(self, adapter: Adapter, instance: str | Path, seed: int | None = None) -> None:
        import pyRDDLGym  # imported here so the rest of RePReL does not need it

        self.adapter = adapter
        self.env = pyRDDLGym.make(
            str(adapter.domain_file), str(instance), enforce_action_constraints=True
        )
        self.model = self.env.model
        self.sampler = self.env.sampler
        if seed is not None:
            self.env.seed(seed)
        self._static = self._ground_non_fluents()
        self.action_keys: tuple[str, ...] = tuple(
            k for k, v in self.model.ground_vars_with_values(self.sampler.noop_actions).items()
        )
        self.state: State | None = None

    # ------------------------------------------------------------------ helpers
    def _ground_non_fluents(self) -> dict[str, Any]:
        nf = {k: v for k, v in self.sampler.subs.items() if k in self.model.non_fluents}
        return dict(self.model.ground_vars_with_values(nf))

    def _current(self) -> State:
        states = self.sampler.states
        return self.adapter.state({**self._static, **states}, self.model)

    def _sim_action(self, action: str) -> dict[str, Any]:
        key = action_key(action)
        if key not in self.action_keys:
            raise ValueError(f"unknown action {action!r}")
        return self.sampler.prepare_actions_for_sim({key: True})

    def _fluent_of(self, atom: Atom) -> tuple[str, tuple[str, ...]] | None:
        """The state fluent (name, objects) that reads as ``atom``, if any."""
        for name in self.model.state_fluents:
            amap = self.adapter.atoms.get(name)
            if amap is None or amap.pred != atom.pred or (
                len(amap.args) + (amap.level is not None) != len(atom.args)
            ):
                continue
            params = self.model.variable_params[name]
            args: list[str | None] = [None] * len(params)
            ok = True
            for pos, spec in enumerate(amap.args):
                if isinstance(spec, str):
                    ok = ok and atom.args[pos] == spec
                else:
                    args[spec] = atom.args[pos]
            ok = ok and all(
                a is not None and self.model.object_to_type.get(a) == t
                for a, t in zip(args, params, strict=True)
            )
            if ok:
                return name, tuple(args)  # type: ignore[arg-type]
        return None

    def set_state(self, state: State) -> None:
        """Make ``state`` the simulator's current state (static atoms are ignored)."""
        subs = self.sampler.subs
        for name in self.model.state_fluents:
            subs[name] = np.zeros_like(subs[name])  # a 0-d array for a fluent without arguments
        for atom in state.atoms:
            hit = self._fluent_of(atom)
            if hit is None:
                continue
            name, args = hit
            level = self.adapter.atoms[name].level
            value = True if level is None else int(atom.args[-1].removeprefix(level))
            subs[name][tuple(self.model.object_indices(args))] = value
        self.state = state

    def transition(self, state: State, action: str) -> tuple[State, float, bool]:
        """One step from an arbitrary ``state`` (the episode counter is not touched)."""
        self.set_state(state)
        sim = self._sim_action(action)
        self.sampler.check_action_preconditions(sim, silent=False)
        obs, reward, done = self.sampler.step(sim)
        nxt = self.adapter.state({**self._static, **obs}, self.model)
        return nxt, float(reward), bool(done)

    def legal_in(self, state: State) -> list[str]:
        """Â(state) for an arbitrary state."""
        self.set_state(state)
        return self.legal_actions()

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None) -> State:
        self.env.reset(seed=seed)
        self.state = self._current()
        return self.state

    def applicable(self, action: str) -> bool:
        sim = self._sim_action(action)
        saved = dict(self.sampler.subs)
        try:
            return bool(self.sampler.check_action_preconditions(sim, silent=True))
        finally:
            self.sampler.subs.update(saved)

    def legal_actions(self) -> list[str]:
        """Â(s): every ground action whose preconditions hold now, in a fixed order."""
        return [a for a in (action_atom(k) for k in self.action_keys) if self.applicable(a)]

    def step(self, action: str) -> tuple[State, float, bool, dict[str, Any]]:
        key = action_key(action)
        _, reward, terminated, truncated, _ = self.env.step({key: True})
        self.state = self._current()
        return self.state, float(reward), bool(terminated), {"truncated": bool(truncated)}


def write_instance(
    path: str | Path,
    domain: str,
    name: str,
    objects: Mapping[str, Iterable[str]],
    non_fluents: Iterable[str],
    init_state: Iterable[str],
    horizon: int,
    discount: float = 1.0,
) -> Path:
    """Write a non-fluents block and an instance with ``max-nondef-actions = 1``.

    ``non_fluents`` and ``init_state`` are RDDL assignments without the trailing ``;``
    (``NBR(l_0_0, south, l_1_0)``, ``STEP-REWARD = -0.1``).
    """
    obj_lines = "\n".join(
        f"\t\t{t} : {{{', '.join(names)}}};" for t, names in objects.items() if list(names)
    )
    nf_lines = "\n".join(f"\t\t{x};" for x in non_fluents)
    init_lines = "\n".join(f"\t\t{x};" for x in init_state)
    text = (
        f"non-fluents nf_{name} {{\n\tdomain = {domain};\n\tobjects {{\n{obj_lines}\n\t}};\n"
        f"\tnon-fluents {{\n{nf_lines}\n\t}};\n}}\n\n"
        f"instance {name} {{\n\tdomain = {domain};\n\tnon-fluents = nf_{name};\n"
        f"\tinit-state {{\n{init_lines}\n\t}};\n"
        f"\tmax-nondef-actions = 1;\n\thorizon = {horizon};\n\tdiscount = {discount};\n}}\n"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def same_reward(a: float, b: float) -> bool:
    return bool(np.isclose(a, b, atol=1e-9))
