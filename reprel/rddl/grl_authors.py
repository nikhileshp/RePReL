"""GRL (Karia & Srivastava, IJCAI 2022) with the authors' code, on the grid domains.

    git clone -b ijcai-22 https://github.com/AAIR-lab/GHN   (commit 70d05c5c, used unchanged)
    export GHN=/path/to/GHN PYTHONHASHSEED=0 GRID_SAMPLED=1

Theirs: the feature generator and its script (``scripts/d2l_features.py``), the encoding of states
and actions (``DescriptionLogicMLP``), the network (``TorchGenericQ``) and the learner
(``AbstractTD``: a table over ground states and actions whose missing entries are read from the
network, and replay). Ours: ``Problem``, which hands them the states, actions and rewards of our
simulators, the loop over episodes, and the scoring. Nothing in their folder is changed; the parts
that need TensorFlow or Java, which this pipeline never calls, are replaced by empty modules.
"""

from __future__ import annotations

import copy
import dataclasses
import heapq
import importlib.machinery
import itertools
import json
import os
import pickle
import random
import re
import shutil
import sys
import tempfile
import time
import types
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reprel.core.state import State
from reprel.planning.planner import PlanningFailure

from . import grid_domains as gd
from . import grid_sampled as gs
from . import grid_task as gt
from . import same_facts as sf

PLANAR = ("taxi", "boxworld")  # their exact models are read by ``grl_authors_planar``
GHN = Path(os.environ.get("GHN", "GHN")).resolve()
GENERATOR = GHN / "dependencies/d2l/src/generators"
STAGES, EPISODES, EPISODE_STEPS = 3, 1250, 250
# (learning rate, discount) by GRL_SETUP. "g10" and "g09": the authors' two configurations, for
# goal-reaching tasks and for tasks in which the agent can be lost, both with -1 per step, nothing
# more at the goal, and a failed agent that stays where it is until the episode ends. Old setups:
# "goal": "g10" with an end and a cost of 250 at a failure. "positive": as "g09" with our reward.
# "mixed": "g10" with our reward (+11 at the end), a combination they never use.
SETUPS = {"g10": (0.8, 1.0), "g09": (0.05, 0.9), "goal": (0.8, 1.0), "positive": (0.05, 0.9),
          "mixed": (0.8, 1.0)}
SETUP = os.environ.get("GRL_SETUP", "g10")
STUCK, NOP = ("g10", "g09"), "nop"
CONFIG = {"experiment_name": "grl", "learning_rate": 0.8, "gamma": 1.0, "epsilon": 0.1,
          "replay_memory_size": 20_000, "training_interval": 32, "batch_size": 32, "epochs": 25,
          "timesteps_per_episode": EPISODE_STEPS, "num_episodes": EPISODES,
          "episodes_per_epoch": 50, "simulator_type": "rddl", "nn_type": "torch_generic",
          "nn_name": "grl"}


def _load() -> SimpleNamespace:
    """The authors' modules."""
    if not (GHN / "generalized_learning").is_dir():
        raise RuntimeError("set GHN to a clone of the authors' code")

    class Empty(types.ModuleType):
        __path__: list = []

        def __getattr__(self, name: str):  # noqa: ANN204
            if name.startswith("__"):
                raise AttributeError(name)
            return object if name == "Sequence" else Empty(f"{self.__name__}.{name}")

        def __call__(self, *a, **k):  # noqa: ANN002, ANN003, ANN204
            return self

    for n in ("tensorflow", "tensorflow.keras", "tensorflow.keras.utils",
              "generalized_learning.util.rddl", "util.rddl"):
        sys.modules[n] = Empty(n)
        sys.modules[n].__spec__ = importlib.machinery.ModuleSpec(n, None)
    for p in (GHN, GHN / "generalized_learning", GHN / "scripts",
              GHN / "dependencies/fast-downward_stochastic", GHN / "dependencies/d2l/src",
              GHN / "dependencies/tarski/src"):
        sys.path.append(str(p))
    from generalized_learning.abstraction import description_logic as dl
    from generalized_learning.concretized import problem
    from generalized_learning.concretized.action import StochasticAction
    from generalized_learning.concretized.state import State
    from generalized_learning.qlearning.abstract_td import AbstractTD
    from generalized_learning.qlearning.ran import RAN
    from pddl import Atom
    return SimpleNamespace(dl=dl, problem=problem, Action=StochasticAction, State=State,
                           TD=AbstractTD, RAN=RAN, Atom=Atom)


A = _load()


def word(p: str) -> str:
    """A predicate or action name for their parsers, which read an ending _g as "in the goal" and
    do not allow an object (Box World's gem) and a predicate with one name."""
    w = p.replace("-", "_").lower()
    return w + "_" if w.endswith("_g") or w == "gem" else w


# ------------------------------------------------------------------------------ facts and files
class Whole(gt.Flat):
    """The whole task as one environment with the interface of ``gd.Env``."""

    op = "task"

    def __init__(self, name: str, set_name: str, resets: list | None = None) -> None:
        gt.Task.__init__(self, name, set_name, resets)
        self.name, self.dom = name, gd.grid(name)
        self.members, self._index, self._rows = [], {}, {}
        none = SimpleNamespace(spec=SimpleNamespace(roles=(), name="task"), args=())
        self.instances = [gd.Instance(str(k), sim, none, tuple(s)) for k, (sim, s) in
                          enumerate(zip(self.sims, self.layouts, strict=True))]
        self.ops, self.envs = ["task"], {"task": self}


class Facts(sf.Facts):
    """``same_facts`` for one operator or the whole task (``op`` = "task"). Office's goal is a fact
    of the whole task; in the other domains the state shows it."""

    def __init__(self, dom: gd.Grid, op: str, members: list, version: str) -> None:
        """``members``: (environment, instance, state) of every state visited in training."""
        self.version, self._pairs, self.dom = version, {}, dom
        self.types = sorted({o.type for e, i, _ in members for o in e.instances[i].starts[0].objects
                             if o.type not in {*dom.constants, "agent", "location", "color"}})
        self.roles = () if op == "task" else dom.operators[op].roles
        self.arity, self._cache, self._fixed = {}, {}, {}
        self.unseen: set[str] = set()
        for e, i, s in members:
            for p, args in self.of(e, i, s):
                self.arity.setdefault(p, args)
        self.arity = {p: len(x) for p, x in self.arity.items()}
        for e, i, _ in members:
            for p, args in self.static(e, i):
                self.arity.setdefault(p, len(args))

    def static(self, env, i: int) -> list:  # noqa: ANN001
        out = super().static(env, i)
        if self.dom.name == "office" and not self.roles:
            out += [("goal-delivered" if x in gd.of.DELIVERABLE else "goal-with", (x,))
                    for x in env.instances[i].starts[0].objects_of_type("item")]
        return out

    def atoms(self, env, m: int) -> frozenset:  # noqa: ANN001
        i, s = env.members[m]
        if (id(env), i) not in self._fixed:
            self._fixed[id(env), i] = self._keep(self.static(env, i))
        return frozenset(self._keep(self.of(env, i, s)) + self._fixed[id(env), i])

    def _keep(self, facts: list) -> list:
        self.unseen |= {p for p, _ in facts if p not in self.arity}
        return [A.Atom(word(p), x) for p, x in facts if p in self.arity]


def action(dom: gd.Grid, kinds: dict, a) -> tuple[str, list[str]]:  # noqa: ANN001
    """(name, objects): a constant argument becomes part of the name, as in the facts."""
    fixed = [x for x in a.args if kinds[x] in dom.constants]
    return word("-".join([a.name, *fixed])), [x for x in a.args if kinds[x] not in dom.constants]


def things(dom: gd.Grid, s) -> list[str]:  # noqa: ANN001
    return sorted(o.name for o in s.objects if o.type not in dom.constants and o.type != "agent")


def visits(name: str, op: str, steps: int, seed: int) -> tuple[list, list]:
    """((environment, instance, state) of every state visited while acting in the training
    layouts, (environment, member) of the starts of ``op``). ``op`` = "task": of every operator."""
    members, starts = [], []
    for o in gt.OPS[name] if op == "task" else [op]:
        env, seen, first = gs.collect(name, o, steps, seed, lambda *_: None)
        members += [(env, *env.members[m]) for m in dict.fromkeys(m for m, _ in seen)]
        starts += [(env, m) for m in dict.fromkeys(first)]
    return members, starts


class Setup:
    """Vocabulary, domain file and problem files of one operator or of the whole task."""

    def __init__(self, name: str, op: str, version: str, folder: Path, steps: int = 100_000
                 ) -> None:
        self.name, self.op, self.folder = name, op, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        if name in PLANAR:
            from . import grl_authors_planar as gp
            self.dom, self.facts, shown, self.starts = gp.vocabulary(name, op, version)
        else:
            self.dom = gd.grid(name)
            members, self.starts = visits(name, op, steps, 0)
            if op == "task":
                members = [(self._whole(e), i, s) for e, i, s in members]
            self.facts = Facts(self.dom, op, members, version)
            shown = ((s, a) for e, i, s in members for a, _ in e.instances[i].sim.successors(s))
        acts: dict[str, int] = {}
        for s, a in shown:
            n, args = action(self.dom, s.types(), a)
            acts.setdefault(n, len(args))
        if SETUP in STUCK:
            acts[NOP] = 0
        self.acts = dict(sorted(acts.items()))
        self.domain = self.folder / "grl.domain.pddl"
        self.domain.write_text(self._domain())
        self._files: dict[tuple, Path] = {}

    @staticmethod
    def _whole(e):  # noqa: ANN001, ANN205
        """``e`` without its operator, so that the operator's objects give no facts."""
        if not hasattr(e, "bare"):
            none = SimpleNamespace(spec=SimpleNamespace(roles=(), name="task"), args=())
            e.bare = SimpleNamespace(instances=[gd.Instance(x.key, x.sim, none, x.starts)
                                                for x in e.instances])
        return e.bare

    def _domain(self) -> str:
        var = lambda n: " ".join(f"?p{k} - object" for k in range(n))  # noqa: E731
        preds = "\n".join(f"    ({word(p)} {var(n)})" for p, n in sorted(self.facts.arity.items()))
        acts = "\n".join(f"(:action {a}\n    :parameters ({var(n)})\n    :precondition (and)\n"
                         "    :effect (and))" for a, n in self.acts.items())
        return (f"(define (domain grl)\n(:requirements :typing)\n(:types)\n(:predicates\n{preds})\n"
                f"{acts})\n")

    def problem_file(self, s) -> Path:  # noqa: ANN001
        objs = tuple(things(self.dom, s))
        if objs not in self._files:
            f = self._files[objs] = self.folder / f"grl_{len(self._files)}.problem.pddl"
            f.write_text("(define (problem p)\n(:domain grl)\n(:objects "
                         + " ".join(objs) + " - object)\n(:init)\n(:goal (and)))\n")
        return self._files[objs]


# ------------------------------------------------------------------------- their problem and state
class S(A.State):
    """Their state, which knows its member. Two members are never equal. The atoms are made when
    they are read, because the states of a run would not fit in memory with them."""

    def __init__(self, atoms, env, i: int, m: int, end=None) -> None:  # noqa: ANN001
        """``end``: the state, if the operator or the task failed there (``m`` is -1)."""
        super().__init__(())
        self.atoms, self.env, self.i, self.m, self.end = atoms, env, i, m, end

    def get_atom_set(self) -> frozenset:
        return self.atoms()

    def __eq__(self, other: object) -> bool:
        return self is other

    __hash__ = object.__hash__


class Problem:
    """An environment with the interface of their ``RDDLProblem``. ``i``: the instance whose
    problem file is given; only their own encoder and feature script read it."""

    def __init__(self, setup: Setup, env, i: int = 0) -> None:  # noqa: ANN001
        self.setup, self.env, self.i = setup, env, i
        self._acts: dict[tuple, object] = {}
        self._states: dict[int, S] = {}
        self._rows: dict[int, list] = {}
        self._lost: dict[tuple, S] = {}

    def lost(self, i: int, t: State) -> S:
        """The state ``t`` of instance ``i`` in which the agent failed and can only wait."""
        if (i, t) not in self._lost:
            f, env = self.setup.facts, self.env
            self._lost[i, t] = S(lambda: frozenset(f._keep(f.of(env, i, t) + f.static(env, i))),
                                 env, i, -1, t)
        return self._lost[i, t]

    def nop(self) -> object:
        return self._acts.setdefault((NOP,), A.Action(f"({NOP})", (), NOP))

    def state(self, m: int) -> S:
        if m not in self._states:
            self._states[m] = S(partial(self.setup.facts.atoms, self.env, m), self.env,
                                self.env.members[m][0], m)
        return self._states[m]

    def rows(self, m: int) -> list:
        """Their actions, in the order of the member's rows."""
        if m not in self._rows:
            kinds, out = self.env.members[m][1].types(), []
            for a, _, _ in self.env.rows(m):
                n, args = action(self.setup.dom, kinds, a)
                if n not in self.setup.acts:
                    raise KeyError(f"training never showed the action {n}")
                if (n, *args) not in self._acts:
                    self._acts[n, *args] = A.Action(f"({' '.join([n, *args])})", args, n)
                out.append(self._acts[n, *args])
            self._rows[m] = out
        return self._rows[m]

    def get_applicable_actions(self, s: S) -> list:
        return list(self.rows(s.m)) if s.end is None else [self.nop()]

    def has_goals(self) -> bool:
        return False

    def is_goal_satisfied(self, s: S) -> bool:  # noqa: ARG002
        return False

    def get_domain_filepath(self) -> Path:
        return self.setup.domain

    def get_problem_filepath(self) -> Path:
        return self.setup.problem_file(self.env.instances[self.i].starts[0])


class Walk(Problem):
    """The problem from which their script samples states: an episode starts in a random start of
    one layout; a state in which the operator or the task ended has no actions."""

    def __init__(self, setup: Setup, env, i: int, starts: list[int]) -> None:  # noqa: ANN001
        super().__init__(setup, env, i)
        self.starts, self._ends = starts, {}

    def get_initial_state(self) -> S:
        return self.state(random.choice(self.starts))

    def get_applicable_actions(self, s: S) -> list:
        return [] if s.m < 0 else super().get_applicable_actions(s)

    def apply_action(self, a, s: S) -> tuple:  # noqa: ANN001
        r = self.rows(s.m).index(a)
        _, j, t = self.env.rows(s.m)[r]
        if j >= 0:
            return self.state(j), gd.STEP_REWARD, False
        if t not in self._ends:
            f, i = self.setup.facts, self.env.members[s.m][0]
            atoms = frozenset(f._keep(f.of(self.env, i, t) + f.static(self.env, i)))
            self._ends[t] = S(lambda: atoms, self.env, i, -1)
        return self._ends[t], gd.STEP_REWARD, True


# ----------------------------------------------------------------------------------- features
def pick_layout(setup: Setup) -> tuple:
    """(environment, instance, members in which episodes start): the smallest training layout in
    which every kind of object of the training layouts occurs (else the most kinds)."""
    if setup.op == "task" and setup.name not in PLANAR:
        env = Whole(setup.name, "train", gd.resets(setup.name, gt.OPS[setup.name][0]))
        first = {k: [env.enter(k, s)[1] for s in x] for k, x in enumerate(env.layouts)}
    else:
        env, first = setup.starts[0][0], {}
        for _, m in setup.starts:
            first.setdefault(env.members[m][0], []).append(m)

    def key(i: int) -> tuple:
        s = env.instances[i].starts[0]
        return -len({o.type for o in s.objects}), len(s.objects), -len(first[i]), i

    i = min(first, key=key)
    return env, i, first[i]


def features(setup: Setup, size: int = 5, episodes: int = 250, steps: int = 500, seed: int = 0
             ) -> Path:
    """Runs their ``d2l_features.py``; returns the feature file."""
    import runpy

    import d2l_sampler  # theirs
    import rddl_to_pddl_converter as conv  # theirs
    from sltp import featuregen  # theirs

    walk = Walk(setup, *pick_layout(setup))
    fake = {setup.folder / "x.domain.rddl": setup.domain,
            setup.folder / "x.problem.rddl": walk.get_problem_filepath()}
    old = d2l_sampler.problem_instance.create_problem, conv.clean_rddl_file, sys.argv
    exe = Path(os.environ.get("GHN_FEATUREGEN", GENERATOR)).resolve()
    call = featuregen.invoke_cpp_generator

    def generate(config):  # noqa: ANN001, ANN202
        config.generators_path = str(exe)
        return call(config)

    try:
        d2l_sampler.problem_instance.create_problem = lambda *_: walk
        conv.clean_rddl_file = lambda d, f, _: fake[Path(d) / f]
        featuregen.invoke_cpp_generator = generate
        domain, problem = fake
        sys.argv = ["d2l_features.py", "--domain-file", str(domain), "--problem-file", str(problem),
                    "--num-episodes", str(episodes), "--num-transitions", str(steps),
                    "--max-concept-size", str(size)]
        random.seed(seed)
        runpy.run_path(str(GHN / "scripts/d2l_features.py"), run_name="__main__")
    finally:
        d2l_sampler.problem_instance.create_problem, conv.clean_rddl_file, sys.argv = old
        featuregen.invoke_cpp_generator = call
    return setup.folder / "features.io"


# ------------------------------------------------------------------------------------ learning
class Values:
    """The value of every feature in one state, and the objects of its concept (a set of bits)."""

    def __init__(self, vector: np.ndarray, concepts: list[int], index: dict[str, int]) -> None:
        self.vector, self.concepts, self.index = vector, concepts, index


class Universe:
    """The objects of one problem. A concept is an integer with one bit per object, a role a tuple
    with one such integer per object; every result is kept."""

    def __init__(self, objects: list[str]) -> None:
        self.index = {x: k for k, x in enumerate(sorted(objects))}
        self.n = len(self.index)
        self.all = (1 << self.n) - 1
        self.kept: dict[tuple, object] = {}
        self.same: dict[tuple, tuple] = {}

    def role(self, pairs: list[tuple[int, int]]) -> tuple:
        rows = [0] * self.n
        for x, y in pairs:
            rows[x] |= 1 << y
        r = tuple(rows)
        return self.same.setdefault(r, r)

    def _once(self, key: tuple, f):  # noqa: ANN001, ANN202
        if key not in self.kept:
            self.kept[key] = f()
        return self.kept[key]

    def inverse(self, r: tuple) -> tuple:
        return self._once(("inverse", id(r)), lambda: self.role(
            [(y, x) for x, row in enumerate(r) for y in bits(row)]))

    def restrict(self, r: tuple, c: int) -> tuple:
        def make() -> tuple:
            x = tuple(row & c for row in r)
            return self.same.setdefault(x, x)

        return self._once(("restrict", id(r), c), make)

    def exists(self, r: tuple, c: int) -> int:
        return self._once(("exists", id(r), c), lambda: sum(
            1 << x for x, row in enumerate(r) if row & c))

    def every(self, r: tuple, c: int) -> int:
        return self._once(("every", id(r), c), lambda: sum(
            1 << x for x, row in enumerate(r) if not row & ~c))

    def distance(self, c1: int, r: tuple, c2: int) -> int:
        """The fewest steps along ``r`` from ``c1`` to ``c2``, 0 if there is none (as encoded)."""
        d = self._once(("to", id(r), c2), lambda: self._to(r, c2))
        return min((d[x] for x in bits(c1) if x in d), default=0)

    def _to(self, r: tuple, c: int) -> dict[int, int]:
        back, d, now, k = self.inverse(r), dict.fromkeys(bits(c), 0), c, 0
        seen = c
        while now:
            k, new = k + 1, 0
            for x in bits(now):
                new |= back[x]
            now = new & ~seen
            seen |= now
            d.update(dict.fromkeys(bits(now), k))
        return d


def bits(c: int) -> list[int]:
    out = []
    while c:
        low = c & -c
        out.append(low.bit_length() - 1)
        c ^= low
    return out


KEEP = 100_000_000  # feature values that all networks of a run keep (16 bytes each)
LOOKUPS = 1_000_000  # results that all their ``Universe``s keep: 3 GB at 50,000 steps with 3,300 features
SHRINK_EVERY = 10_000  # steps of ``few``


class Encoder(A.dl.DescriptionLogicMLP):
    """Their encoding with a faster evaluation of the features (``test_grl_authors`` compares the
    two); each problem's results are kept."""

    share = 1  # networks that learn at the same time

    def __init__(self, *a, **k) -> None:  # noqa: ANN002, ANN003
        super().__init__(*a, **k)
        self.clear()

    def clear(self) -> None:
        super().clear()
        self._known: dict[tuple, Universe] = {}
        self._done: dict[S, Values] = {}
        self._same: dict[int, int] = {}  # equal numbers are kept once

    def create_abstract_state(self, problem: Problem, state: S) -> Values:
        if state not in self._done:
            if len(self._done) * len(self._features) * self.share >= KEEP:  # computed again when needed
                self._done.clear()
                self._known.clear()
                self._same.clear()
            if sum(len(u.kept) for u in self._known.values()) * self.share >= LOOKUPS:
                self._known.clear()
            key = id(state.env), state.i  # the states kept here keep their environment
            if key not in self._known:
                self._known[key] = Universe(
                    things(problem.setup.dom, state.env.instances[state.i].starts[0]))
            self._done[state] = self._values(self._known[key], state)
        return self._done[state]

    def _values(self, u: Universe, state: S) -> Values:
        facts: dict[str, list] = {}
        for a in state.get_atom_set():
            facts.setdefault(a.predicate, []).append(tuple(u.index[x] for x in a.args))
        done: dict = {}

        def value(t):  # noqa: ANN001, ANN202
            if t in done:
                return done[t]
            kind = type(t).__name__
            if kind == "PrimitiveConcept":
                v = 0
                for (x,) in facts.get(t.name, ()):
                    v |= 1 << x
            elif kind == "PrimitiveRole":
                v = u.role(facts.get(t.name, []))
            elif kind == "UniversalConcept":
                v = u.all
            elif kind == "EmptyConcept":
                v = 0
            elif kind == "NotConcept":
                v = u.all & ~value(t.c)
            elif kind == "AndConcept":
                v = value(t.c1) & value(t.c2)
            elif kind == "ExistsConcept":
                v = u.exists(value(t.r), value(t.c))
            elif kind == "ForallConcept":
                v = u.every(value(t.r), value(t.c))
            elif kind == "InverseRole":
                v = u.inverse(value(t.r))
            elif kind == "RestrictRole":
                v = u.restrict(value(t.r), value(t.c))
            else:
                raise NotImplementedError(kind)
            done[t] = v
            return v

        vector, concepts = np.zeros(len(self._features)), []
        for k, f in enumerate(self._features):
            kind, c = type(f).__name__, 0
            if kind == "NullaryAtomFeature":
                vector[k] = f.atom.name in facts
            elif kind == "MinDistanceFeature":
                vector[k] = u.distance(value(f.c1), value(f.r), value(f.c2))
            else:
                c = value(f.c)
                vector[k] = c.bit_count() if kind == "ConceptCardinalityFeature" else c > 0
            concepts.append(self._same.setdefault(c, c))
        value = None  # it refers to itself, so that its memory would be freed late
        return Values(vector, concepts, u.index)

    def _encode_state(self, nn_pkg, **kwargs) -> None:  # noqa: ANN001, ANN003
        nn_pkg.encode("state", kwargs["abstract_state"].vector)

    def _encode_action_params(self, nn_pkg, **kwargs) -> None:  # noqa: ANN001, ANN003
        v, objs = kwargs["abstract_state"], kwargs["action"].get_param_list()
        for i in range(self._max_action_params):
            x = v.index[objs[i]] if i < len(objs) else None
            nn_pkg.encode(f"action_param_{i}", np.zeros(len(v.concepts)) if x is None else
                          np.array([float(c >> x & 1) for c in v.concepts]))


def network(setup: Setup, feature_file: Path, seed: int, encoder: type = Encoder):  # noqa: ANN201
    """Their RAN: the encoder and a new Q-network."""
    import torch

    torch.manual_seed(seed)
    old = A.dl.DescriptionLogic.get_feature_filepath, A.dl.DescriptionLogicMLP.create
    A.dl.DescriptionLogic.get_feature_filepath = staticmethod(lambda _: str(feature_file))
    A.dl.DescriptionLogicMLP.create = staticmethod(lambda d, p, **k: encoder(d, p, **k))
    try:
        return A.RAN.get_instance("description_logic_mlp", setup.domain, None, "torch_generic",
                                  "grl", feature_file="given")
    finally:
        A.dl.DescriptionLogic.get_feature_filepath, A.dl.DescriptionLogicMLP.create = old


class Learner:
    """Their learner, ``AbstractTD``, with the interface of the agents of ``grid_task``. A table
    entry that is missing is the network's prediction."""

    def __init__(self, setup: Setup, ran, env, config: dict) -> None:  # noqa: ANN001
        self.setup, self.ran, self.config = setup, ran, config
        self.begin(env)

    def begin(self, env) -> None:  # noqa: ANN001
        """A new problem: an empty table and replay memory; the network stays."""
        self.td = A.TD(None, self.config)
        self.td.q_table = {}
        self.problem = Problem(self.setup, env)
        self.ran.get_abstraction().clear()
        self.t, self._seen = 0, {}

    def copy(self, env) -> Learner:  # noqa: ANN001
        """The same network, to be trained further on another problem."""
        self.ran.get_abstraction().clear()
        return Learner(self.setup, copy.deepcopy(self.ran), env, self.config)

    def act(self, m: int) -> int:
        a, _ = self.td.get_action(self.problem, self.problem.state(m), self.ran, self.ran, 0, 0, 0)
        return self.problem.rows(m).index(a)

    def learn(self, m: int, r: int, reward: float, j: int) -> None:
        """``j``: the next member, or below 0 if the operator or the task ended."""
        p, s, done = self.problem, self.problem.state(m), j < 0
        self._update(s, p.rows(m)[r], None if done else p.state(j), reward, done)
        self._seen.pop(m, None)

    def fail(self, m: int, r: int, reward: float, wait: int, replay: bool = True) -> None:
        """The agent failed: it stays where it is and pays 1 for each of ``wait`` further steps, as
        in the authors' Navigation and Crossing Traffic, where a lost agent stays lost. Without
        ``replay`` these steps change the table but neither the replay memory nor the network."""
        p = self.problem
        t = p.lost(p.env.members[m][0], p.env.rows(m)[r][2])
        self._update(p.state(m), p.rows(m)[r], t, reward, False)
        self._seen.pop(m, None)
        for _ in range(wait):
            if replay:
                a, _ = self.td.get_action(p, t, self.ran, self.ran, 0, 0, 0)
                self._update(t, a, t, -1.0, False)
            else:
                self.td.td_update(p, t, p.nop(), t, -1.0, False, False, self.ran)

    def _update(self, s: S, a: object, t: S | None, reward: float, done: bool) -> None:
        p = self.problem
        self.td.td_update(p, s, a, t, reward, done, False, self.ran)
        self.td._replay_memory.append((s, a, t, reward, done, False))
        self.t += 1
        if self.t % self.config["training_interval"] == 0:
            self.td.replay(p, self.ran, self.ran)
            self._seen.clear()

    def best(self, env, m: int) -> list[int]:  # noqa: ANN001, ARG002
        """The greedy actions. What is predicted here is not written into the table."""
        if m not in self._seen:
            p = self.problem
            s, acts = p.state(m), p.rows(m)
            if (s, acts[0]) in self.td.q_table:
                q = np.array([self.td.q_table[s, a] for a in acts])
            else:
                from generalized_learning.qlearning.evaluator.dqn_evaluator import DQNEvaluator
                q = np.zeros(len(acts))
                DQNEvaluator.update_q_values(acts, s, self.ran.q_nn, p, q, 1.0)
            q = np.round(q, 9)
            self._seen[m] = np.flatnonzero(q == q.max()).tolist()
        return self._seen[m]


def reward(j: int, step: float = gd.STEP_REWARD) -> float:
    """``step``: the environment's reward of the action itself. A normal step costs 1 (the authors'
    reward for goal-reaching tasks) and Office's move onto a plant 11, 11 times a step as in the
    environment."""
    if SETUP in STUCK or SETUP == "goal":
        fails = SETUP == "goal" and j == gd.FAILURE
        return float(-EPISODE_STEPS if fails else round(-step / gd.STEP_REWARD, 6))
    return gs.ENDS.get(j, step)


def episodes(task: gt.Task, learners: dict, layouts: list[int], limit: int,  # noqa: ANN001
             count: int = 0, steps: int = 0, after=None) -> int:
    """Whole-task episodes from random starts of ``layouts``, until ``count`` episodes or
    ``steps`` steps are done; every operator learns from its own steps. The steps that a failed
    agent waits are not counted; with ``steps`` they are not replayed either. ``after(step)``."""
    done = t = 0
    while (done < count) if count else (t < steps):
        node = gt.FAILED
        while node in (gt.DONE, gt.FAILED) or not task.envs[node[0]].rows(node[1]):
            k = random.choice(layouts)
            node = task.enter(k, random.choice(task.layouts[k]))
        for n in range(limit):
            op, m = node
            r = learners[op].act(m)
            (j, node), before = task.step(node, r), node
            if isinstance(task, gt.Task):
                got = reward(j, task.envs[op].reward(m, r))
            else:
                got = reward(j) if SETUP in (*STUCK, "goal") else task.reward(before, r, j)
            if j == gd.FAILURE and node == gt.FAILED and SETUP in STUCK:
                learners[op].fail(m, r, got, limit - n - 1, replay=bool(count))
            else:
                learners[op].learn(m, r, got, j)
            t += 1
            if after:
                after(t)
            if node in (gt.DONE, gt.FAILED) or (steps and t >= steps):
                break
        done += 1
    return t


# --------------------------------------------------------------------------------------- runs
OUT = Path("results/studies/grl_authors")
SIZE = int(os.environ.get("GRL_SIZE", "5"))  # 5 is theirs; others are for sensitivity checks
ALPHA = float(os.environ.get("GRL_ALPHA", SETUPS[SETUP][0]))
CONFIG = {**CONFIG, "learning_rate": SETUPS[SETUP][0], "gamma": SETUPS[SETUP][1]}
LONG = int(os.environ.get("GRL_LONG", "1"))  # times as many training episodes
BUDGET = int(os.environ.get("GRL_STEPS", "0"))  # training steps of all operators and parts together
SHIFT = os.environ.get("GRL_SHIFT") == "1"  # ``few``: predictions minus their largest in training
FRESH = os.environ.get("GRL_FRESH") == "1"  # no training before the test sets
SHORT = int(os.environ.get("GRL_SHORT", "0"))  # tasks that start this many steps from the end
SHORT_STEPS = 50_000  # training steps per part with short tasks: the paper's 1,250 x 40
SIZE_TAG = "" if SIZE == 5 else f"_k{SIZE}"
NET_TAG = f"{SIZE_TAG}_{SETUP}"  # ``few`` learns from the networks of the main runs
RUN_TAG = (SIZE_TAG + ("" if ALPHA == CONFIG["learning_rate"] else f"_a{ALPHA:g}")
           + ("" if SETUP == "mixed" else f"_{SETUP}")
           + ("" if LONG == 1 else f"_x{LONG}") + (f"_short{SHORT}" if SHORT else "")
           + ("_fresh" if FRESH else "") + ("_shift" if SHIFT else "")
           + (f"_n{BUDGET}" if BUDGET else ""))


def ops(name: str, mode: str) -> list[str]:
    if name in PLANAR:
        from . import same_exact as se
        return ["task"] if mode == "whole" else list(se.OPS[name])
    return ["task"] if mode == "whole" else gt.OPS[name]


class Grids:
    """The tasks, starts and scores of a grid domain."""

    def __init__(self, name: str) -> None:
        self.name, self.sets = name, gd.grid(name).tests
        self.limit = gt.LIMITS.get(name, gt.HORIZON)

    def train(self, mode: str) -> gt.Task:
        return training_task(self.name, mode)

    def test(self, mode: str, set_name: str) -> gt.Task:
        return (Whole if mode == "whole" else gt.Task)(self.name, set_name)

    def starts(self, set_name: str) -> list:
        return gt.task_starts(self.train("operators") if set_name == "train" else
                              self.test("operators", set_name))

    @staticmethod
    def score(task: gt.Task, learners: dict, starts: list, seed: int) -> dict:
        return gt.score(task, learners, [(task.enter(k, s), n) for k, s, n in starts], (seed,))


def path(env: gd.Env, m: int, cap: int = 60_000) -> list | None:
    """``gd.shortest`` with every state on the way, the first and the last included."""
    i, s0 = env.members[m]
    b, sim = env.binding(m), env.instances[i].sim
    best, before, ends, tick = {s0: 0}, {}, {}, itertools.count()
    queue = [(env.dom.bound(env.op, s0, b), next(tick), 0, s0, None)]
    while queue and len(best) < cap:
        _, _, g, s, end = heapq.heappop(queue)
        if end is not None:
            out = [end, s]
            while out[-1] != s0:
                out.append(before[out[-1]])
            return out[::-1]
        if g > best[s]:
            continue
        for _, t in sim.successors(s):
            e = env.end(i, t)
            if e == gd.SUCCESS and t not in ends:
                ends[t] = g + 1
                heapq.heappush(queue, (g + 1, -1 - next(tick), g + 1, s, t))
            elif e is None and g + 1 < best.get(t, 10**9):
                best[t], before[t] = g + 1, s
                heapq.heappush(queue, (g + 1 + env.dom.bound(env.op, t, b), next(tick), g + 1, t,
                                       None))
    return None


class Short(Grids):
    """The same maps, but the whole task starts ``steps`` steps from its end, counted along the
    plan with every operator done in its fewest steps. Training: 1 to ``steps`` steps from the end.
    The count is used to define the tasks only; no learner sees it."""

    def __init__(self, name: str, steps: int, per_layout: int = 25) -> None:
        super().__init__(name)
        self.steps, self.per_layout, self._ways = steps, per_layout, {}

    def ways(self, set_name: str) -> list[list]:
        """For every layout, the states of the way from each of some starts to the end."""
        if set_name not in self._ways:
            task = training_task(self.name, "operators") if set_name == "train" else gt.Task(
                self.name, set_name)
            rng, out = random.Random(0), []
            count = max(self.per_layout, 0 if set_name == "train" else
                        gt.N_STARTS // len(task.layouts))
            for k, starts in enumerate(task.layouts):
                out.append([])
                for s in rng.sample(list(starts), len(starts)):
                    node, way = task.enter(k, s), []
                    while node not in (gt.DONE, gt.FAILED):
                        op, m = node
                        part = path(task.envs[op], m)
                        if part is None:
                            node = gt.FAILED
                            break
                        way += part[:-1]
                        node = task.enter(k, part[-1])
                    if node == gt.DONE:
                        out[-1].append(way)
                    if len(out[-1]) == count:
                        break
            self._ways[set_name] = out
        return self._ways[set_name]

    def near(self, set_name: str) -> list[dict]:
        """For every layout, states and their steps to the end (at most ``steps``): the ends of the
        ways and what random walks from there visit."""
        if ("near", set_name) not in self._ways:
            n, rng, out = self.steps, random.Random(1), []
            task = training_task(self.name, "operators") if set_name == "train" else gt.Task(
                self.name, set_name)
            for k, ways in enumerate(self.ways(set_name)):
                out.append(found := {})
                far = set()

                def begins(s, k=k):  # noqa: ANN001, ANN202
                    try:
                        node = task.enter(k, s)
                        return None if node in (gt.DONE, gt.FAILED) else node
                    except PlanningFailure:  # a random walk can make the task impossible
                        return None

                for way in ways:
                    for m, s in enumerate(way[:-n - 1:-1], 1):
                        if begins(s):
                            found[s] = min(m, found.get(s, m))
                for _ in range(40 if ways else 0):
                    if sum(x == n for x in found.values()) >= self.per_layout:
                        break
                    s = rng.choice(list(found))
                    for _ in range(2 * n + 1):
                        if s not in found and s not in far:
                            node = begins(s)
                            m = task.plan_steps(node) if node else None
                            if m is not None and 0 < m <= n:
                                found[s] = m
                            else:
                                far.add(s)
                        if s in far or len(found) > 20 * self.per_layout:
                            break
                        s = rng.choice(task.sims[k].successors(s))[1]
            self._ways["near", set_name] = out
        return self._ways["near", set_name]

    def _shorten(self, task: gt.Task, set_name: str, exact: bool) -> gt.Task:
        """The starts of ``task`` replaced; the layouts keep their numbers."""
        task.layouts = [[s for s, m in x.items() if not exact or m == self.steps]
                        for x in self.near(set_name)]
        return task

    def train(self, mode: str) -> gt.Task:
        return self._shorten(super().train(mode), "train", exact=False)

    def test(self, mode: str, set_name: str) -> gt.Task:
        return self._shorten(super().test(mode, set_name), set_name, exact=True)

    def starts(self, set_name: str) -> list:
        """(layout, state, steps): exactly ``steps`` from the end; in training layouts whose
        whole task is shorter, as far as they go."""
        near = self.near(set_name)
        rng, out = random.Random(0), []
        for k, x in enumerate(near):
            far = self.steps if set_name != "train" else max(x.values(), default=0)
            pool = [s for s, m in x.items() if m == far]
            most = max(gt.N_STARTS // len(near), 1)
            out += [(k, s, x[s]) for s in rng.sample(pool, min(most, len(pool)))]
        return out


class Chance:
    """Random actions."""

    @staticmethod
    def best(env, m: int) -> list[int]:  # noqa: ANN001
        return list(range(len(env.rows(m))))


def source(name: str):  # noqa: ANN201
    if SHORT:
        return Short(name, SHORT)
    if name in PLANAR:
        from . import grl_authors_planar as gp
        return gp.Planar(name)
    return Grids(name)


def training_task(name: str, mode: str) -> gt.Task:
    """The task on every training layout of its operators, small to large."""
    layouts, keys, starts = [], set(), set()
    for o in gt.OPS[name]:
        for i in gd.resets(name, o):
            key = o, re.match(r".*_s\d+", i.key).group()
            if key not in keys and frozenset(i.starts) not in starts:
                # CraftWorld's pick and go_to use one key for two maps: name them apart
                layouts.append(dataclasses.replace(i, key=f"{o}-{i.key}"))
                starts.add(frozenset(i.starts))
            keys.add(key)
    layouts.sort(key=lambda i: len(i.starts[0].objects))
    task = (Whole if mode == "whole" else gt.Task)(name, "train", layouts)
    if name == "craftworld":
        task.plan = gs.hammer_only(task.plan)
    return task


def stages(task: gt.Task) -> list[list[int]]:
    return [x.tolist() for x in np.array_split(np.arange(len(task.layouts)), STAGES)]


def feature_file(name: str, op: str, version: str) -> Path:
    return OUT / "features" / version / f"{name}_{op}{SIZE_TAG}.io"


def make_features(name: str, version: str, op: str) -> None:
    with tempfile.TemporaryDirectory() as d:
        f = feature_file(name, op, version)
        f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(features(Setup(name, op, version, Path(d)), SIZE), f)
        print(name, op, version, len(f.read_text().splitlines()), "features", flush=True)


def load(learners: dict, f: Path) -> None:
    """The networks that ``run`` saved, for scoring on other maps."""
    import torch

    for o, p in torch.load(f).items():
        learners[o].ran.q_nn._model.load_state_dict(p)


def validate(name: str, mode: str, src, learners: dict, seed: int) -> dict:  # noqa: ANN001
    """Success of the networks on the validation maps within the task's step limit ("limit") and
    within twice the plan's steps ("twice"; not in Taxi and Box World), without learning there."""
    from . import same_validate as sv
    from . import same_validate_exact as se

    t = (se.SET if name in PLANAR else sv.VALIDATION)[name]
    test = src.test(mode, t)
    new = {o: x.copy(test.envs[o]) for o, x in learners.items()}
    if name in PLANAR:
        return {"set": t, "limit": src.score(test, new, src.starts(t), seed)[gt.DONE]}
    starts = [(test.enter(k, s), n) for k, s, n in gt.saved_starts(name, t)]
    limit, twice = both_limits(test, new, starts, seed)
    return {"set": t, "limit": limit, "twice": twice}


def run(name: str, version: str, mode: str, seed: int, config: dict = CONFIG, tag: str = "",
        scale: float = 1.0, test: bool = True) -> dict:
    """Training in three stages, then every test set zero-shot and few-shot. ``scale`` shortens
    both for a trial. Without ``test`` the networks are scored on the validation maps only."""
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    out = {"domain": name, "version": version, "mode": mode, "seed": seed, "config": config,
           "setup": SETUP,
           "training": [], "zero": {}, "few": {}}
    with tempfile.TemporaryDirectory() as d:
        src = source(name)
        task = src.train(mode)
        setups = {o: Setup(name, o, version, Path(d) / o) for o in ops(name, mode)}
        learners = {o: Learner(s, network(s, feature_file(name, o, version), seed), task.envs[o],
                               config) for o, s in setups.items()}
        starts = src.starts("train")
        for part in [] if FRESH else stages(task):
            for o, x in learners.items():
                x.begin(task.envs[o])
            k = len(out["training"])
            left = BUDGET * (k + 1) // STAGES - BUDGET * k // STAGES
            much = ({"steps": round(left * scale)} if BUDGET else
                    {"steps": round(SHORT_STEPS * LONG * scale)} if SHORT else
                    {"count": round(EPISODES * LONG * scale)})
            n = episodes(task, learners, [k for k in part if task.layouts[k]], EPISODE_STEPS,
                         **much)
            got = src.score(task, learners, [x for x in starts if x[0] in part], seed)
            out["training"].append({"steps": n, "steps_of": {o: x.t for o, x in learners.items()},
                                    "greedy": got, "seconds": round(time.time() - t0)})
            print(name, mode, seed, out["training"][-1], flush=True)
        out["steps"] = sum(x["steps"] for x in out["training"])  # each few-shot run adds STEPS
        import torch

        f = OUT / "nets" / version / f"{name}_{mode}_s{seed}{tag}.pt"
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save({o: x.ran.q_nn._model.state_dict() for o, x in learners.items()}, f)
        fresh = {o: x.copy(task.envs[o]) for o, x in learners.items()}
        out["network_on_training"] = src.score(task, fresh, starts, seed)  # an empty table
        if not test:
            out["validation"] = validate(name, mode, src, learners, seed)
            out["seconds"] = round(time.time() - t0)
            f = OUT / "choice" / version / f"{name}_{mode}_s{seed}{tag}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(out))
            print(name, mode, seed, tag, out["validation"], out["seconds"], flush=True)
            return out
        chance = dict.fromkeys(learners, Chance)
        out["random"] = {"training": src.score(task, chance, starts, seed)} if SHORT else {}
        print(name, mode, seed, "network on training maps", out["network_on_training"], flush=True)
        for t in src.sets:
            test, starts = src.test(mode, t), src.starts(t)
            if not starts:  # no task of this length in the set
                continue
            new = {o: x.copy(test.envs[o]) for o, x in learners.items()}
            out["zero"][t] = src.score(test, new, starts, seed)
            curve = [out["zero"][t][gt.DONE]]
            if SHORT:
                out["random"][t] = src.score(test, chance, starts, seed)

            def after(step: int, test=test, new=new, starts=starts, curve=curve) -> None:  # noqa: ANN001
                if step % gt.gr.EVERY == 0:
                    curve.append(src.score(test, new, starts, seed)[gt.DONE])

            episodes(test, new, [k for k, x in enumerate(test.layouts) if x], src.limit,
                     steps=round(gt.gr.STEPS * scale), after=after)
            out["few"][t] = curve
            print(name, mode, seed, t, out["zero"][t], curve, round(time.time() - t0), flush=True)
        out["unseen_facts"] = sorted(set().union(*(s.facts.unseen for s in setups.values())))
    out["seconds"] = round(time.time() - t0)
    f = OUT / "runs" / version / f"{name}_{mode}_s{seed}{tag}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


CHECKPOINTS = (0, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000, 300_000, 500_000, 750_000,
               1_000_000, 1_500_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000)
MOST = int(os.environ.get("GRL_FEW_STEPS", "1000000"))  # steps of ``few``; as the other methods


def largest(learner: Learner, env, states: list[int], count: int = 1000) -> float:  # noqa: ANN001
    """The network's largest prediction on ``count`` of the training states."""
    from generalized_learning.qlearning.evaluator.dqn_evaluator import DQNEvaluator

    p, best = Problem(learner.setup, env), -np.inf
    for m in random.Random(0).sample(states, min(count, len(states))):
        q = np.zeros(len(p.rows(m)))
        DQNEvaluator.update_q_values(p.rows(m), p.state(m), learner.ran.q_nn, p, q, 1.0)
        best = max(best, float(q.max()))
    learner.ran.get_abstraction().clear()
    return best


def lower(learner: Learner, by: float) -> None:
    """Subtracts ``by`` from every prediction: the bias of the network's last layer."""
    import torch

    with torch.no_grad():
        learner.ran.q_nn._model.linear_relu_stack[-1].bias -= by


def walked(task: gt.Task, seed: int = 0, count: int = 200) -> dict[str, list[int]]:
    """The states that random episodes visit in the training layouts, by operator."""
    rng, seen = random.Random(seed), {o: {} for o in task.envs}
    for _ in range(count):
        k = rng.randrange(len(task.layouts))
        node = task.enter(k, rng.choice(task.layouts[k]))
        for _ in range(EPISODE_STEPS):
            if node in (gt.DONE, gt.FAILED) or not task.envs[node[0]].rows(node[1]):
                break
            seen[node[0]][node[1]] = None
            node = task.step(node, rng.randrange(len(task.envs[node[0]].rows(node[1]))))[1]
    return {o: list(x) for o, x in seen.items()}


class Small(State):
    """A state that keeps only how its atoms differ from another state's. ``shrink`` turns the
    states of a long run into this class; they stay the same objects."""

    @property
    def atoms(self) -> frozenset:
        d = self.__dict__
        return (d["base"] - d["minus"]) | d["plus"]

    def __hash__(self) -> int:
        return self.__dict__["hash"]

    def __eq__(self, other: object) -> bool:
        return self is other or (isinstance(other, State) and hash(self) == hash(other)
                                 and self.atoms == other.atoms and self.objects == other.objects)


def shrink(task: gt.Task) -> None:
    """Frees most of the memory of the visited states, 8 to 18 KB each: their lookup tables, which
    are made again when needed, and the atoms that a state shares with the first of its layout."""
    known: dict = {}
    for env in task.envs.values():
        bases: dict = {}
        for i, s in [*env.members, *((None, s) for s in getattr(env, "_ends", ()))]:
            d = s.__dict__
            for x in ("_by_pred", "_type_index", "_by_type"):
                d.pop(x, None)
            if type(s) is not State:
                continue
            base = bases.setdefault(s.objects if i is None else i, s.atoms)
            if base is s.atoms:
                continue
            small = {"hash": hash(s), "base": base,
                     "plus": frozenset(known.setdefault(a, a) for a in s.atoms - base),
                     "minus": frozenset(known.setdefault(a, a) for a in base - s.atoms)}
            del d["atoms"]
            d.update(small)
            object.__setattr__(s, "__class__", Small)


def both_limits(task: gt.Task, learners: dict, starts: list, seed: int) -> list[float]:
    """Success within the task's limit, and within twice the plan's steps."""
    out, memo = [], {}
    for k, (node, n) in enumerate(starts):
        rng, end = random.Random(1000 * seed + k), 0
        for t in range(1, max(task.limit, 2 * n) + 1):
            if node not in memo:
                memo[node] = learners[node[0]].best(task.envs[node[0]], node[1])
            node = task.step(node, rng.choice(memo[node]))[1]
            if node in (gt.DONE, gt.FAILED):
                end = t if node == gt.DONE else 0
                break
        out.append((0 < end <= task.limit, 0 < end <= 2 * n))
    return [round(float(x), 4) for x in np.mean(out, 0)]


def save_state(f: Path, step: int, task: gt.Task, learners: dict) -> None:
    """What learning on a grid task depends on, so that ``load_state`` can continue it: tables,
    replay memories, networks with their optimizers, and the random states."""
    import torch

    shrink(task)
    out = {"step": step, "inst": list(getattr(task, "_inst", ())), "ops": {},
           "rng": (random.getstate(), np.random.get_state(), torch.get_rng_state())}
    for o, x in learners.items():
        env, nn, new = task.envs[o], x.ran.q_nn, {}
        n = lambda s, new=new: None if s is None else new.setdefault(s, len(new))  # noqa: E731
        act = lambda a: (a.get_name(), *a.get_param_list())  # noqa: E731
        table = [(n(s), act(a), float(q)) for (s, a), q in x.td.q_table.items()]
        memory = [(n(s), act(a), n(t), *rest) for s, a, t, *rest in x.td._replay_memory]
        out["ops"][o] = {"table": table, "memory": memory, "members": [
            (s.i, s.end or env.members[s.m][1], s.end is not None) for s in new],
                         "starts": [i.starts for i in env.instances], "t": x.t,
                         "net": nn._model.state_dict(), "optimizer": nn._optimizer.state_dict()}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".new").write_bytes(pickle.dumps(out))
    f.with_suffix(".new").replace(f)


def load_state(f: Path, task: gt.Task, learners: dict) -> int:
    """Puts a saved state into a new task and new learners; returns the step."""
    import torch

    x = pickle.loads(f.read_bytes())  # noqa: S301 - written by ``save_state``
    for op, layout, args in x["inst"]:
        if (op, layout, args) not in task._inst:
            env = task.envs[op]
            n = task._inst[op, layout, args] = len(env.instances)
            task.layout[op].append(layout)
            env.instances.append(gd.Instance(f"{layout}_{args}", task.sims[layout],
                                             env.dom.operators[op].instantiate(args),
                                             x["ops"][op]["starts"][n]))
    if list(task._inst) != x["inst"]:
        raise ValueError(f"{f} began with other starts")
    for o, y in x["ops"].items():
        env, learner = task.envs[o], learners[o]
        p, nn = learner.problem, learner.ran.q_nn
        add = env._add if hasattr(env, "_add") else lambda i, s, env=env: env.enter(i, s)[1]
        states = [p.lost(i, s) if lost else p.state(add(i, s)) for i, s, lost in y["members"]]

        def act(a: tuple, p=p):  # noqa: ANN001, ANN202
            return p._acts.setdefault(a, A.Action(f"({' '.join(a)})", a[1:], a[0]))

        learner.td.q_table = {(states[m], act(a)): q for m, a, q in y["table"]}
        learner.td._replay_memory.extend(
            (states[m], act(a), None if t is None else states[t], *rest)
            for m, a, t, *rest in y["memory"])
        nn._model.load_state_dict(y["net"])
        nn._optimizer.load_state_dict(y["optimizer"])
        learner.t, learner._seen = y["t"], {}
    random.setstate(x["rng"][0])
    np.random.set_state(x["rng"][1])
    torch.set_rng_state(x["rng"][2])
    return x["step"]


GROUP, FRESH_SEEDS = 8, 32  # maps learned together; maps of a kind in a final test set


def group(set_name: str, count: int, seed: int) -> list[int]:
    """The maps of a set that are learned together: all, or for the final test maps ("fresh") the
    ``seed``-th 8 of the 32 of each kind, in the order of their index, as for the other methods.
    Only Dungeon World's large room has more than one kind, its 3 enemy layouts."""
    if "fresh" not in set_name:
        return list(range(count))
    if count % FRESH_SEEDS or GROUP * (seed + 1) > FRESH_SEEDS:
        raise ValueError(f"{set_name} has {count} maps, no group {seed}")
    return [k for k in range(count) if k % FRESH_SEEDS // GROUP == seed]


def few(name: str, version: str, mode: str, seed: int, set_name: str, most: int = MOST) -> dict:
    """Learning on one test set for ``most`` steps from the networks ``run`` saved (GRL_FRESH=1:
    from new networks). Written after every checkpoint. Grid domains: success with both limits;
    Taxi and Box World: within the task's horizon. In the grid domains the end is saved (states/),
    and a call with a higher ``most`` continues there, with a new episode. On the final test maps
    only the maps of ``group`` are used."""
    t0 = time.time()
    config = {**CONFIG, "learning_rate": ALPHA}
    f = OUT / "few" / version / f"{name}_{mode}_s{seed}{RUN_TAG}_{set_name.replace(' ', '_')}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    out = {"domain": name, "version": version, "mode": mode, "seed": seed, "set": set_name,
           "setup": SETUP, "config": config, "steps": [], "success": [], "seconds": [],
           "finished": False}
    with tempfile.TemporaryDirectory() as d:
        src = source(name)
        test = src.test(mode, set_name)
        setups = {o: Setup(name, o, version, Path(d) / o) for o in ops(name, mode)}
        learners = {o: Learner(s, network(s, feature_file(name, o, version), seed), test.envs[o],
                               config) for o, s in setups.items()}
        Encoder.share = len(learners)
        if not FRESH:
            load(learners, OUT / "nets" / version / f"{name}_{mode}_s{seed}{NET_TAG}.pt")
        if SHIFT:
            task = src.train(mode)
            states = walked(task)
            out["shift"] = {o: largest(x, task.envs[o], states[o]) for o, x in learners.items()}
            for o, x in learners.items():
                lower(x, out["shift"][o])
        if name in PLANAR:
            starts = src.starts(set_name)
            maps = list(range(len(test.layouts)))
        else:
            maps = group(set_name, len(test.layouts), seed)
            starts = [(test.enter(k, s), n) for k, s, n in gt.saved_starts(name, set_name)
                      if k in maps]
        out["maps"] = maps
        random.seed(seed)
        np.random.seed(seed)
        state, done = OUT / "states" / version / f"{f.stem}.pkl", 0
        if state.exists():
            done, out = load_state(state, test, learners), json.loads(f.read_text())
            if done not in out["steps"] or done >= most:
                raise ValueError(f"{state} is at step {done}, {f} at {out['steps']}, asked {most}")
            kept = out["steps"].index(done) + 1  # a continued run that was stopped has more
            out |= {x: out[x][:kept] for x in ("steps", "success", "seconds")}
            t0 -= out["seconds"][-1]

        def after(t: int) -> None:
            step = done + t
            if step % SHRINK_EVERY == 0:
                shrink(test)
            if step in CHECKPOINTS or step == most:
                out["steps"].append(step)
                out["success"].append([src.score(test, learners, starts, seed)[gt.DONE]] if
                                      name in PLANAR else both_limits(test, learners, starts, seed))
                out["seconds"].append(round(time.time() - t0))
                out["finished"] = step == most
                f.write_text(json.dumps(out))
                print(name, mode, seed, set_name, step, out["success"][-1], out["seconds"][-1],
                      flush=True)

        if not done:
            after(0)
        episodes(test, learners, maps, src.limit, steps=most - done, after=after)
        if name not in PLANAR:
            save_state(state, most, test, learners)
    return out


def zero(name: str, version: str, mode: str, set_name: str, seeds: range = range(5)) -> dict:
    """Success of the saved networks, and of random actions ("random"), on every map of one test
    set, without learning there: within twice the plan's steps (``score``; Taxi and Box World:
    within the horizon) and, in the grid domains, within the task's step limit ("horizon")."""
    f = OUT / "zero" / version / f"{name}_{mode}{NET_TAG}_{set_name.replace(' ', '_')}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    out = {"domain": name, "version": version, "mode": mode, "set": set_name, "score": {},
           "horizon": {}}
    with tempfile.TemporaryDirectory() as d:
        src = source(name)
        task, by = src.test(mode, set_name), {}
        for x in src.starts(set_name) if name in PLANAR else gt.saved_starts(name, set_name):
            by.setdefault(x[0], []).append(x)
        maps = [by[k] for k in sorted(by)]
        setups = {o: Setup(name, o, version, Path(d) / o) for o in ops(name, mode)}
        for who in [*seeds, "random"]:
            if who == "random":
                learners, seed = dict.fromkeys(setups, Chance), 0
            else:
                seed = who
                learners = {o: Learner(s, network(s, feature_file(name, o, version), seed),
                                       task.envs[o], CONFIG) for o, s in setups.items()}
                load(learners, OUT / "nets" / version / f"{name}_{mode}_s{seed}{NET_TAG}.pt")
            out["score"][str(who)] = [src.score(task, learners, x, seed)[gt.DONE] for x in maps]
            if name not in PLANAR:
                out["horizon"][str(who)] = [both_limits(
                    task, learners, [(task.enter(k, s), n) for k, s, n in x], seed)[0]
                    for x in maps]
            print(name, mode, set_name, who, len(maps), "maps", round(float(np.mean(
                out["score"][str(who)])), 3), flush=True)
    f.write_text(json.dumps(out))
    return out


def main(argv: list[str]) -> int:
    """features DOMAIN VERSION OP | (run|validate) DOMAIN VERSION (operators|whole) SEED |
    few DOMAIN VERSION (operators|whole) SEED TEST_SET |
    zero DOMAIN VERSION (operators|whole) TEST_SET"""
    if argv[0] == "features":
        make_features(*argv[1:4])
    else:  # "validate" is "run" with the validation maps instead of the tests
        import torch

        torch.set_num_threads(1)
        if argv[0] == "few":
            few(argv[1], argv[2], argv[3], int(argv[4]), argv[5])
            return 0
        if argv[0] == "zero":
            zero(*argv[1:5])
            return 0
        run(argv[1], argv[2], argv[3], int(argv[4]), {**CONFIG, "learning_rate": ALPHA}, RUN_TAG,
            test=argv[0] == "run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
