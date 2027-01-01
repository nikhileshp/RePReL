"""Does Refine find the same predicates with one test per target and unrolling as with its one test
of the whole set? (results/studies/per_target/README.md)

    python -m reprel.rddl.per_target <domain> <operator>   # one operator, both tests
    python -m reprel.rddl.per_target across <domain> <operator>  # grid domains, pairs across maps
    python -m reprel.rddl.per_target table

``abstraction.refine`` tests the pair (phi, psi) as a whole: two transitions with equal (phi, psi)
must agree on the reward, the outcome, every next value of phi and the available abstract actions.
It keeps no edges. Here every target has its own parents, as in ``reprel.largo``:

* targets: the reward, the outcome, and the next value of every kept state predicate (while the
  operator goes on). Kept = reached from the reward and the outcome over parents (unrolling).
  With ``applicable`` the set of applicable abstract actions of a state is a third first target.
* a target starts from its parents in the planning description's DBN. While two transitions agree
  on its parents and not on it, a predicate is added: one that is the only difference of some pair
  if there is one (most such groups), else the one that leaves the fewest such transitions; ties
  go to fewer values. Then every parent that the target does not need is removed, most values first.

These are the rules of ``abstraction.refine``, applied per target. The inputs are the very objects
that ``taxi_stages``, ``bw_stages`` and ``grid_methods.refine_and_prune`` pass to it (recorded while
they run), so both sides see the same transitions, candidates and starting predicates. The removal
of never-optimal actions and, in the grid domains, the last step across instances are the same
functions on both sides. Nothing of the current code or results is changed.
"""

from __future__ import annotations

import itertools
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import abstraction as ab

HOME = Path("results/studies/per_target")
SAVED = Path("results/studies/action_predicates/abstractions.json")
OPS = [("taxi", "pickup"), ("taxi", "drop"), ("boxworld", "pick_key"), ("boxworld", "unlock"),
       ("minigrid", "pickup"), ("minigrid", "unlock"), ("minigrid", "reach"),
       ("dungeon", "attack_enemy"), ("dungeon", "get_key_in_door"), ("office", "pickup"),
       ("office", "deliver"), ("craftworld", "pick"), ("craftworld", "go_to"),
       ("goldminer", "get"), ("goldminer", "reach"), ("goldminer", "mine")]
REWARD, OUTCOME, CAN = "reward", "outcome", "applicable actions"


# ------------------------------------------------------------------ the transitions as numbers
def codes(values) -> np.ndarray:  # noqa: ANN001
    ids: dict = {}
    return np.array([ids.setdefault(v, len(ids)) for v in values], dtype=np.int64)


class Table:
    """The rows of ``abstraction.refine`` with every column as integers. A set of columns is the sum
    of one random 64-bit number per column and value, so a column is left out by subtraction."""

    def __init__(self, rows: ab.Rows, cols, by_instance: bool) -> None:  # noqa: ANN001
        self.rows, self.n = rows, len(rows)
        self.kind = {c.name: c.kind for c in cols}
        self.rng = np.random.default_rng(0)
        self.n_vals, self.hash, self.next = {}, {}, {}
        for c in self.kind:
            both = codes([*rows.values[c], *rows.next_values.get(c, ())])
            self.n_vals[c] = len(np.unique(both[: self.n]))
            self.hash[c] = self.numbers(both[: self.n])
            if self.kind[c] == "state":
                self.next[c] = both[self.n:]
        self.base = self.numbers(codes(rows.instance)) if by_instance else np.zeros(
            self.n, np.int64)
        self.on = np.array([o == ab.CONTINUES for o in rows.outcome])
        self.y = {REWARD: codes([round(r, 6) for r in rows.reward]), OUTCOME: codes(rows.outcome)}

    def numbers(self, c: np.ndarray) -> np.ndarray:
        return self.rng.integers(-2**62, 2**62, c.max() + 1 if len(c) else 1, dtype=np.int64)[c]

    def key(self, names) -> np.ndarray:  # noqa: ANN001
        with np.errstate(over="ignore"):
            return sum((self.hash[c] for c in names), self.base)

    def target(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(rows on which the target is defined, its values there)."""
        if name in self.y:
            return np.arange(self.n), self.y[name]
        at = np.flatnonzero(self.on)
        return at, self.next[name[:-1]][at]

    def states_of(self, names) -> list[str]:  # noqa: ANN001
        """The state predicates among ``names`` and those that an action predicate among them reads:
        ``eq(0,at(K,Location))``, the move's cell is K's cell, needs at(K,Location), as a derived
        node keeps its base atoms in ``reprel.largo.graph``."""
        return [c for c in self.kind if self.kind[c] == "state" and any(
            c == n or (self.kind[n] == "action" and n.endswith(f",{c})")) for n in names)]

    def applicable(self, psi: list[str]) -> None:
        self.y[CAN] = codes(ab.available(self.rows, sorted(psi)))


def groups(key: np.ndarray, *ys: np.ndarray) -> list[np.ndarray]:
    """Per row and y: does its group (equal key) have more than one value of y?"""
    _, g = np.unique(key, return_inverse=True)
    out = []
    for y in ys:
        lo, hi = np.full(g.max() + 1, np.iinfo(np.int64).max), np.full(g.max() + 1, -2**62)
        np.minimum.at(lo, g, y)
        np.maximum.at(hi, g, y)
        out.append((lo < hi)[g])
    return [*out, g]


# ------------------------------------------------------------------ one target
def refine_target(t: Table, name: str, start: list[str], fixed: list[str]) -> dict:
    """The parents of one target, and how they were found."""
    at, y = t.target(name)
    usable = [c for c in t.kind if name != CAN or t.kind[c] == "state"]
    pa = [c for c in dict.fromkeys([*([] if name == CAN else fixed), *start]) if c in usable]
    steps: list[str] = []
    left = lambda names: int(groups(t.key(names)[at], y)[0].sum())  # noqa: E731
    now = left(pa)
    while now:
        mixed = groups(t.key(pa)[at], y)[0]
        sub, ys = at[mixed], y[mixed]
        cand = [c for c in usable if c not in pa]
        every = t.key([*pa, *cand])[sub]
        single = {}
        for c in cand:
            with np.errstate(over="ignore"):
                a, b, g = groups(every - t.hash[c][sub], ys, t.hash[c][sub])
            if (a & b).any():
                single[c] = len(np.unique(g[a & b]))
        if single:
            pick = max(single, key=lambda c: (single[c], -t.n_vals[c]))
            why = f"only difference in {single[pick]} groups"
        else:
            pick = min(cand, key=lambda c: (left([*pa, c]), t.n_vals[c]), default=None)
            why = "fewest left"
            if pick is None or left([*pa, pick]) >= now:
                steps.append(f"stop: {now} rows left that no predicate explains")
                break
        pa.append(pick)
        now = left(pa)
        steps.append(f"+ {pick} ({why}; {now} rows left)")
    for c in sorted(pa, key=lambda c: -t.n_vals[c]):
        if c not in fixed and left([p for p in pa if p != c]) <= now:
            pa.remove(c)
            steps.append(f"- {c}")
    return {"parents": pa, "unexplained_rows": now, "steps": steps}


def unroll(t: Table, start: dict[str, list[str]], fixed: list[str], applicable: bool) -> dict:
    """Edges of every target reached from the reward and the outcome; the kept predicates."""
    edges: dict[str, dict] = {}
    todo = [REWARD, OUTCOME]
    while True:
        while todo:
            name = todo.pop(0)
            if name in edges:
                continue
            edges[name] = refine_target(t, name, start.get(name, []), fixed)
            todo += [f"{c}'" for c in t.states_of(edges[name]["parents"])]
        seen = {c for e in edges.values() for c in e["parents"]}
        psi = [c for c in t.kind if t.kind[c] == "action" and (c in seen or c in fixed)]
        if not applicable or (CAN in edges and edges[CAN]["psi"] == psi):
            return {"phi": t.states_of(seen), "psi": psi, "edges": edges}
        t.applicable(psi)
        edges.pop(CAN, None)
        edges[CAN] = refine_target(t, CAN, [], fixed) | {"psi": psi}
        todo = [f"{c}'" for c in edges[CAN]["parents"]]


# ------------------------------------------------------------------ the whole set
def exact(t: Table, phi, psi: list[str], applicable: bool) -> int:  # noqa: ANN001
    """Transitions that fail the whole-set test (0: the pair is model-irrelevant)."""
    key = t.key([*phi, *psi])
    bad = np.zeros(t.n, bool)
    for name in [REWARD, OUTCOME, *([CAN] if applicable else []), *(f"{c}'" for c in phi)]:
        at, y = t.target(name)
        bad[at] |= groups(key[at], y)[0]
    return int(bad.sum())


def smallest(t: Table, phi: list[str], psi: list[str], applicable: bool) -> list[list[str]] | None:
    """Every subset of phi that passes the whole-set test and has no smaller such subset: what is
    left of phi without predicates that it does not need. None if phi itself does not pass."""
    if exact(t, phi, psi, applicable):
        return None
    what = [REWARD, OUTCOME, *([CAN] if applicable else []), *(f"{c}'" for c in phi)]
    ys = np.zeros((len(what), t.n), np.int64)  # 0: the next value is not defined
    for i, name in enumerate(what):
        at, y = t.target(name)
        ys[i, at] = y + 1
    every = np.stack([t.hash[c] for c in [*phi, *psi]])
    _, one = np.unique(np.concatenate([[t.base], every, ys]), axis=1, return_index=True)
    base, every, ys = t.base[one], every[:, one], ys[:, one]  # each distinct transition once
    found: list[tuple] = []

    def passes(s: tuple) -> bool:
        with np.errstate(over="ignore"):
            g = base + every[[*s, *range(len(phi), len(every))]].sum(0)
        _, g = np.unique(g, return_inverse=True)
        for i in [*range(len(what) - len(phi)), *(len(what) - len(phi) + c for c in s)]:
            on = ys[i] > 0
            lo, hi = np.full(g.max() + 1, 2**62), np.zeros(g.max() + 1, np.int64)
            np.minimum.at(lo, g[on], ys[i, on])
            np.maximum.at(hi, g[on], ys[i, on])
            if (lo < hi).any():
                return False
        return True

    for k in range(len(phi) + 1):
        for s in itertools.combinations(range(len(phi)), k):
            if not any(set(f) <= set(s) for f in found) and passes(s):
                found.append(s)
    return [[phi[i] for i in s] for s in found]


def finer(t: Table, a: list[str], b: list[str]) -> bool:
    """Do equal values of the columns ``a`` give equal values of the columns ``b``?"""
    size = lambda names: len(np.unique(t.key(names)))  # noqa: E731
    return size([*a, *(c for c in b if c not in a)]) == size(a)


def relation(t: Table, old: dict, new: dict) -> dict[str, str]:
    """Which transitions the two sides merge: states by phi, transitions by phi and psi."""
    out = {}
    for what, names in (("states", ["phi"]), ("states and actions", ["phi", "psi"])):
        a, b = ([c for n in names for c in side[n]] for side in (old, new))
        out[what] = {(True, True): "same", (True, False): "current is finer",
                     (False, True): "per target is finer", (False, False): "neither"}[
                         finer(t, a, b), finer(t, b, a)]
    return out


# ------------------------------------------------------------------ one operator
def record(dom: str, op: str) -> dict:
    """Runs the current code and keeps what it passes to ``refine`` and the steps after it."""
    calls: list[dict] = []
    refine, pi_refine, never = ab.refine, ab.pi_refine, ab.never_optimal
    found: dict = {"calls": calls}

    def spy(rows, cols, phi0, psi0, **kw):  # noqa: ANN001, ANN003, ANN202
        phi, psi, steps = refine(rows, cols, phi0, psi0, **kw)
        calls.append({"rows": rows, "cols": list(cols), "phi0": list(phi0), "psi0": list(psi0),
                      "by_instance": kw.get("by_instance", False), "fixed": list(kw["fixed"]),
                      "phi": list(phi), "psi": list(psi),
                      "steps": [f"{s.action} {s.column}" for s in steps]})
        return phi, psi, steps

    def spy_never(rows, qs, psi, key, *a):  # noqa: ANN001, ANN002, ANN202
        found.update(qs=qs, key=key)
        return never(rows, qs, psi, key, *a)

    def spy_pi(rows, qs, cols, phi, psi, key, **kw):  # noqa: ANN001, ANN003, ANN202
        out = pi_refine(rows, qs, cols, phi, psi, key, **kw)
        found["last"] = list(out[0])
        return out

    ab.refine, ab.never_optimal, ab.pi_refine = spy, spy_never, spy_pi
    quiet = lambda *a, **k: None  # noqa: E731
    try:
        if dom in ("taxi", "boxworld"):
            found |= planar(dom, op, calls, quiet)
        else:
            from . import action_predicates as ap
            from . import grid_methods as gm
            keep = gm.pddl_start

            def start(*a):  # noqa: ANN002, ANN202
                found["dbn"] = keep(*a).dbn.edges()
                return keep(*a)
            gm.pddl_start = start
            try:
                gm.refine_and_prune(gm.lifted_table(ap.gm_train(dom, op)), quiet)
            finally:
                gm.pddl_start = keep
    finally:
        ab.refine, ab.never_optimal, ab.pi_refine = refine, never, pi_refine
    return found


def planar(dom: str, op: str, calls: list, quiet) -> dict:  # noqa: ANN001
    """Taxi and Box World: the stage scripts, writing to a temporary folder."""
    from . import bw_stages, taxi_stages
    m = taxi_stages if dom == "taxi" else bw_stages
    place = "four_walls_2p" if dom == "taxi" else "train"
    ops, starts = ("TAXI_OPERATORS", "BOXWORLD_OPERATORS")[dom != "taxi"], m.pddl_starts
    every, out = getattr(m, ops), {}

    def start(*a):  # noqa: ANN002, ANN202
        s = starts(*a)
        out["dbn"] = s[op].dbn.edges()
        return s
    setattr(m, ops, tuple(s for s in every if s.name == op))
    m.pddl_starts = start
    try:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / place).symlink_to((m.OUT / "models" / place).resolve())
            write = Path.write_text
            Path.write_text = lambda *a, **k: 0  # the saved stages stay as they are
            try:
                if dom == "taxi":
                    m.run("four_walls", 2, Path(d), log=quiet)
                else:
                    m.run(place, Path(d), log=quiet)
            finally:
                Path.write_text = write
    finally:
        setattr(m, ops, every)
        m.pddl_starts = starts
    del calls[2:]  # the third call is the version within an instance, which no prompt uses
    out["last"] = None
    return out


def parents_of(dbn) -> dict[str, list[str]]:  # noqa: ANN001
    """The planning description's DBN: target -> parents, in this module's names."""
    from reprel.abstraction.nodes import REWARD as R
    from reprel.abstraction.nodes import TERMINATED as T
    out: dict[str, list[str]] = {}
    for a, b in sorted(dbn):
        b = {R: REWARD, T: OUTCOME}.get(b, b.rstrip("'") + "'")
        out.setdefault(b, []).append(a)
    return out


def compare(dom: str, op: str) -> dict:
    t0 = time.time()
    f = record(dom, op)
    start = parents_of(f["dbn"])
    out: dict = {"start": start, "rows": len(f["calls"][0]["rows"])}
    qs, key = f["qs"], f["key"]
    last = f["last"]
    now = f["calls"][-1]
    out["current"] = {"phi": last or now["phi"], "psi": now["psi"], "refined_phi": now["phi"],
                      "first": {k: f["calls"][0][k] for k in ("phi", "psi", "steps")},
                      "steps": now["steps"]}
    first = f["calls"][0]
    cols, by = first["cols"], first["by_instance"]
    out["candidates"] = {c.name: c.kind for c in cols}
    for name, can in (("per_target", False), ("per_target_applicable", True)):
        rows = first["rows"]
        r1 = unroll(Table(rows, cols, by), start, first["fixed"], can)
        pruned = ab.never_optimal(rows, qs, r1["psi"], key)
        r2, fixed = r1, first["fixed"]
        if pruned or not by:  # as the current code does
            bs = ab.keys(rows, r1["psi"])
            rows = ab.restrict(rows, [k for k in range(len(rows)) if bs[k] not in pruned])
            fixed = r1["psi"]
            r2 = unroll(Table(rows, cols, by), start, fixed, can)
        phi = ab.pi_refine(rows, qs, cols, r2["phi"], r2["psi"], key,
                           log=lambda s: None)[0] if by else r2["phi"]
        e = ab.evaluate(rows, qs, phi, r2["psi"], key)
        out[name] = {"phi": phi, "psi": r2["psi"], "refined_phi": r2["phi"],
                     "pruned": sorted(map(str, pruned)), "states": e.abstract_states,
                     "unsafe": e.unsafe_abstract_states, "edges": r2["edges"],
                     "before_removal": {k: r1[k] for k in ("phi", "psi", "edges")},
                     "seconds": round(time.time() - t0)}
    t = Table(now["rows"], cols, by)
    t.applicable(now["psi"])
    out["whole_set"] = {k: {"failing": exact(t, now["phi"], now["psi"], a),
                            "smallest": smallest(t, now["phi"], now["psi"], a)}
                        for k, a in (("applicable", True), ("not_applicable", False))}
    for name in ("per_target", "per_target_applicable"):
        out[name]["merges"] = relation(t, out["current"], out[name])
        out[name]["merges_before_last_step"] = relation(
            t, now, {"phi": out[name]["refined_phi"], "psi": out[name]["psi"]})
    e = ab.evaluate(now["rows"], qs, out["current"]["phi"], now["psi"], key)
    out["current"] |= {"states": e.abstract_states, "unsafe": e.unsafe_abstract_states}
    saved = json.loads(SAVED.read_text())[f"{dom}/{op}"]
    out["current"]["equals_prompt"] = (set(saved["phi"]) == set(out["current"]["phi"])
                                       and set(saved["psi"]) == set(now["psi"])
                                       and saved["states"] == e.abstract_states)
    out["seconds"] = round(time.time() - t0)
    return out


def across(dom: str, op: str) -> dict:
    """Grid domains: the per-target test with pairs from different maps as well, as Taxi and Box
    World are tested, in place of the last step across instances."""
    f = record(dom, op)
    now, start = f["calls"][-1], parents_of(f["dbn"])
    t = Table(now["rows"], now["cols"], by_instance=False)
    r = unroll(t, start, now["fixed"], applicable=True)
    e = ab.evaluate(now["rows"], f["qs"], r["phi"], r["psi"], f["key"])
    cur = {"phi": f["last"], "psi": now["psi"]}
    return {"phi": r["phi"], "psi": r["psi"], "states": e.abstract_states,
            "unsafe": e.unsafe_abstract_states, "merges": relation(t, cur, r), "edges": r["edges"],
            "not_in_prompt": [c for c in r["phi"] if c not in cur["phi"]],
            "only_in_prompt": [c for c in cur["phi"] if c not in r["phi"]]}


def main(argv: list[str]) -> int:
    if argv[0] == "table":
        from .per_target_table import table
        table()
        return 0
    if argv[0] == "across":
        out = across(*argv[1:])
        (HOME / "across").mkdir(parents=True, exist_ok=True)
        (HOME / "across" / f"{argv[1]}_{argv[2]}.json").write_text(json.dumps(out, indent=1))
        print(*argv[1:], {k: v for k, v in out.items() if k != "edges"}, "unexplained",
              {k: e["unexplained_rows"] for k, e in out["edges"].items() if e["unexplained_rows"]})
        return 0
    out = compare(*argv)
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / f"{argv[0]}_{argv[1]}.json").write_text(json.dumps(out, indent=1))
    print(*argv, out["seconds"], "s; same as the prompt:", out["current"]["equals_prompt"])
    for k in ("current", "per_target", "per_target_applicable"):
        print(f"  {k:22s}", out[k]["states"], out[k]["unsafe"], sorted(out[k]["phi"]),
              out[k]["psi"], out[k].get("merges"), out[k].get("pruned"))
    print("  whole set", json.dumps(out["whole_set"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
