"""D2L description-logic features (GRL, Karia & Srivastava IJCAI-22) for the RDDL Box World
operators, as taxi_d2l does for Taxi.

D2L features are goal-relative, so each operator grounding is one PDDL instance per layout:
pick_key(K) has goal (own K), unlock(L) has goal (open L). The D2L sample is every exact state
of the grounding (pre_o holds, beta_o does not) plus the goal states one step away, with the
model's transitions among them (bumps are self-loops in RDDL and are left out, as Taxi's
illegal pickups were), so the feature values come out on every exact state.

PDDL view of a state: cell(l), adj(l, l') (4-neighbours on the grid), is-agent(agent), key(k)
(keys and the gem), is-gem(gem), lock(l), colour(c), at(o, l) for the agent, free/locked keys and
closed locks, locked(k), own(k), open(l), inside(l, k), color(o, c). One PDDL action
move(?from ?to) (the RDDL action move(to) from the agent's cell), so GRL's action input is
the action name and the concept memberships of ?from and ?to. Its schema is a language
declaration only: D2L reads transitions from the sample files, not from the schema.

    uv run python -m reprel.rddl.bw_d2l export --op pick_key            # training set
    uv run python -m reprel.rddl.bw_d2l export --op pick_key --set new6 # a test set
    GHN/grl_env/bin/python bw_k9/run_d2l.py --dir bw_k9/pick_key --max-concept-size 9
    python3 bw_k9/drop_dist.py bw_k9/pick_key          # features_nodist.io (no Dist[...])
    GHN/grl_env/bin/python bw_k9/membership.py --dir D --features bw_k9/pick_key/features_nodist.io
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from reprel.domains.boxworld import AGENT, GEM, MOVES, cell_of, loc_name
from reprel.domains.boxworld_planning import BOXWORLD_OPERATORS

from .bw_exact import OUT, SIG, TASK

GHN_BW = Path("/home/nick/Projects/third_party/taxi_ghn/bw_k9")
GOAL = {"pick_key": lambda p: f"(own {p})", "unlock": lambda p: f"(open {p})",
        "task": lambda p: f"(own {p})"}

DOMAIN = """(define (domain boxworld)
   (:requirements :strips :conditional-effects)
   (:predicates (cell ?l) (is-agent ?a) (key ?k) (is-gem ?k) (lock ?l) (colour ?c)
                (at ?o ?l) (adj ?l1 ?l2) (locked ?k) (own ?k) (open ?l)
                (inside ?l ?k) (color ?o ?c))

   ; the RDDL action move(?to) from the agent's cell; its pick / unlock / bump effects are
   ; in the sample transitions (D2L reads those, not this schema)
   (:action move
       :parameters (?from ?to)
       :precondition (and (cell ?from) (cell ?to) (adj ?from ?to))
       :effect (and (forall (?a) (when (and (is-agent ?a) (at ?a ?from))
                                       (and (at ?a ?to) (not (at ?a ?from))))))))
"""


def load(set_name: str) -> dict:
    with open(OUT / "models" / set_name / "model.pkl", "rb") as f:
        return pickle.load(f)


def statics(state) -> list[str]:  # noqa: ANN001
    locs = sorted(o.name for o in state.objects if o.type == "location")
    have = set(locs)
    out = [f"cell({x})" for x in locs] + [f"is-agent({AGENT})"]
    out += [f"key({k})" for k in sorted(state.objects_of_type("key"))]
    out += [f"lock({k})" for k in sorted(state.objects_of_type("lock"))]
    out += [f"colour({c})" for c in sorted(state.objects_of_type("colour"))]
    out += [f"is-gem({GEM})"]
    for x in locs:
        r, c = cell_of(x)
        for dr, dc in MOVES.values():
            n = loc_name((r + dr, c + dc))
            if n in have:
                out.append(f"adj({x},{n})")
    return out


def fluents(state) -> list[str]:  # noqa: ANN001
    keep = ("at", "locked", "own", "open", "inside", "color")
    return [f"{a.pred}({','.join(a.args)})" for a in sorted(state.atoms, key=str)
            if a.pred in keep]


def objects(state) -> list[str]:  # noqa: ANN001
    return sorted(o.name for o in state.objects
                  if o.type in ("location", "key", "lock", "colour")) + [AGENT]


def problem_text(name: str, state, goal: str) -> str:  # noqa: ANN001
    init = [f"({x.replace('(', ' ').replace(',', ' ').rstrip(')')})"
            for x in statics(state) + fluents(state)]
    return (f"(define (problem {name})\n(:domain boxworld)\n(:objects {' '.join(objects(state))})"
            f"\n(:init\n" + "\n".join(init) + f"\n)\n(:goal (and {goal}))\n)\n")


def layout_of(model) -> list[int]:  # noqa: ANN001
    out = [0] * len(model.states)
    for k, (lo, hi, _n) in enumerate(model.bounds):
        out[lo:hi] = [k] * (hi - lo)
    return out


def export(op: str, root: Path, set_name: str = "train") -> None:
    """One PDDL instance per (layout, grounding): problem, D2L sample, row index."""
    d = root / op if set_name == "train" else root / f"test_{set_name}" / op
    d.mkdir(parents=True, exist_ok=True)
    (d / "boxworld.domain.pddl").write_text(DOMAIN)
    saved = load(set_name)
    model, qs = saved["model"], saved["q"]
    lay_of = layout_of(model)
    spec = next(s for s in (*BOXWORLD_OPERATORS, TASK) if s.name == op)
    instances = []
    for key in sorted(k for k in qs if k.startswith(op + "(")):
        p = key[key.index("(") + 1:-1]
        opi = spec.instantiate((p,))
        by_layout: dict[int, list[int]] = defaultdict(list)
        for i in sorted(qs[key].states):
            by_layout[lay_of[i]].append(i)
        for lay, members in sorted(by_layout.items()):
            ids = {i: n for n, i in enumerate(members)}
            goals, edges = [], set()
            for i in members:
                for _a, j, _r, _d in model.moves[i]:
                    if j == i:
                        continue  # bump: no state change
                    if j not in ids and opi.is_terminated(model.states[j], signature=SIG):
                        ids[j] = len(ids)
                        goals.append(j)
                    if j in ids:
                        edges.add((ids[i], ids[j]))
            name = f"{op}_{p}_L{lay}"
            (d / f"{name}.problem.pddl").write_text(
                problem_text(name.replace("_", "-"), model.states[members[0]], GOAL[op](p)))
            goal_set = set(goals)
            with open(d / f"{name}.sampled", "w") as f:
                for i, n in sorted(ids.items(), key=lambda kv: kv[1]):
                    s = model.states[i]
                    f.write(f"(N) {n} {int(i in goal_set)} 0 "
                            + " ".join(statics(s) + fluents(s)) + "\n")
                for a, b in sorted(edges):
                    f.write(f"(E) {a} {b}\n")
            instances.append({"name": name, "key": key, "P": p, "layout": model.bounds[lay][2],
                              "states": [i for i, _ in sorted(ids.items(), key=lambda kv: kv[1])],
                              "goals": goals})
            print(name, len(members), "states", len(goals), "goal states", len(edges), "edges",
                  flush=True)
    (d / "instances.json").write_text(json.dumps({"op": op, "set": set_name,
                                                  "instances": instances}))


# ------------------------------------------------------------------ GRL inputs
def feature_names(path: Path) -> list[str]:
    return [line.split("\t")[0].replace(" ", "") for line in path.read_text().splitlines()
            if line.strip()]


class GRLInputs:
    """Per (grounding, model state): the feature values (membership.py, grl_values.npy) and each
    object's membership in every feature's concept (grl_membership.npy)."""

    def __init__(self, d: Path, n_feat: int) -> None:
        self.vals = np.load(d / "grl_values.npy").astype(np.float64)
        self.packed = np.load(d / "grl_membership.npy")
        objs = json.loads((d / "grl_objects.json").read_text())
        inst = json.loads((d / "instances.json").read_text())["instances"]
        if self.vals.shape[1] != n_feat:
            raise ValueError(f"{d}: {self.vals.shape[1]} features, expected {n_feat}")
        self.n_feat = n_feat
        self.index: dict[tuple[str, int], tuple[dict[str, int], int]] = {}
        off = 0
        for it, ob in zip(inst, objs, strict=True):
            oi = {o: k for k, o in enumerate(ob)}
            for n, i in enumerate(it["states"]):
                self.index[(it["key"], i)] = (oi, off + n)
            off += len(it["states"])
        if off != self.vals.shape[0]:
            raise ValueError(f"{d}: values have {self.vals.shape[0]} rows, instances {off}")

    def state(self, key: str, i: int) -> np.ndarray:
        return self.vals[self.index[(key, i)][1]]

    def members(self, key: str, i: int, objs: list[str]) -> np.ndarray:
        oi, r = self.index[(key, i)]
        m = np.unpackbits(self.packed[r], axis=1, count=self.n_feat)
        return m[[oi[o] for o in objs]]


def move_params(state, action: str) -> list[str]:  # noqa: ANN001
    """PDDL parameters (?from ?to) of the RDDL action move(to)."""
    here = next(a.args[1] for a in state.atoms_with("at") if a.args[0] == AGENT)
    return [here, action[action.index("(") + 1:-1]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["export"])
    ap.add_argument("--op", required=True, choices=list(GOAL))
    ap.add_argument("--set", default="train")
    ap.add_argument("--dir", default=str(GHN_BW))
    a = ap.parse_args(argv)
    export(a.op, Path(a.dir), a.set)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
