"""Which predicates the code of the saved candidates reads (no LLM call, no policy run).

    SAME_VERSION=around python -m reprel.rddl.read_predicates <domain> <operator> OUT_DIR

Every state and action predicate of a saved candidate runs on sampled training states. The state
records what is read. A distance, the neighbor relation and the free cells are kept apart.
"read" is what the code looks at, also where the result would be the same without it.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from . import same_no_feedback as nf
from . import same_planar as sl
from . import same_prompt as sp

LOG: set = set()
N_STATES = 240


class Rec(dict):
    """A dict that records the path of every value that is taken out of it."""

    path: tuple = ()

    def _log(self, k, v) -> None:  # noqa: ANN001
        if not isinstance(v, Rec):
            LOG.add((*self.path, k))

    def __getitem__(self, k):  # noqa: ANN001, ANN204
        v = dict.__getitem__(self, k)
        self._log(k, v)
        return v

    def get(self, k, default=None):  # noqa: ANN001, ANN201
        return self[k] if k in self else default

    def items(self):  # noqa: ANN201
        return [(k, self[k]) for k in self]

    def values(self):  # noqa: ANN201
        return [self[k] for k in self]


class Names(list):
    """A list of objects: which names are asked for."""

    path: tuple = ()

    def __contains__(self, x: object) -> bool:
        LOG.add((*self.path, x))
        return list.__contains__(self, x)

    def __iter__(self):  # noqa: ANN204
        LOG.add((*self.path, None))
        return list.__iter__(self)

    def __len__(self) -> int:
        LOG.add((*self.path, None))
        return list.__len__(self)


class RView(Rec, sp.View):
    pass


WHOLE = {"next", "free", "soft", "hard"}


def rec(v, path: tuple = (), top: type = Rec):  # noqa: ANN001, ANN201
    if path[:1] and path[0] in WHOLE:
        return v
    if isinstance(v, dict):
        out = top({k: rec(x, (*path, k)) for k, x in v.items()})
        out.path = path
        return out
    if path in (("with",), ("delivered",)):
        out = Names(v)
        out.path = path
        return out
    return v


def rview(v: sp.View) -> RView:
    out = rec(v, (), RView)
    out.graph, out.shut, out.fuel = v.graph, v.shut, v.fuel
    return out


_dist = sp.dist


def dist(s, a, b):  # noqa: ANN001, ANN201
    LOG.add(("dist",))
    return _dist(s, a, b)


def lifted(dom: str, op: str, path: tuple, p: str, s: sp.View) -> set[str]:
    """The lifted predicates of one recorded path, with the roles of the abstraction files."""
    k, rest = path[0], path[1:]
    if k in ("next", "free", "dist"):
        return {k}
    if k in ("agent", "taxi"):
        return {"at(agent)"}
    if k == "facing":
        return {"facing"}
    if k == "ahead":
        return {"facing", "at(agent)", "ahead"}
    if dom == "taxi":
        o, f = rest
        r = "P" if o == p else "Q"
        return {{"at": f"at({r})", "dest": f"dest({r})", "in_taxi": f"in({r},taxi)",
                 "delivered": f"delivered({r})"}[f]}
    if dom == "boxworld":
        if k == "owned":
            return {"own(Key)"}
        o, f = rest
        if k == "keys":
            r = "P" if o == p else "Key"
            return {{"at": f"at({r})", "locked": f"locked({r})", "own": f"own({r})",
                     "colour": f"color({r})", "gem": "type"}[f]}
        r = "P" if o == p else "Lock"
        return {{"at": f"at({r})", "open": f"open({r})", "colour": f"color({r})",
                 "holds": f"inside({r},Key)"}[f]}
    if dom == "minigrid":
        if k in ("open", "locked"):
            return {f"{k}(door)"}
        if k == "holding":
            return {"holding"}
        o = rest[0]
        r = "P" if o == p else "door" if o == "door" else "goal" if o == "goal" else "Q"
        return {f"{k}({r})" if k == "at" else f"color({r})"}
    if dom == "dungeon":
        if k == "hp":
            return {"hp(agent)"}
        if k == "door":
            return {"at(door)"}
        o, f = rest
        mine = p if op == "attack_enemy" else dict.__getitem__(
            dict.__getitem__(dict.__getitem__(s, "key"), p), "enemy")
        if k == "enemy":
            r = "E" if o == mine else "Q"
            return {f"{f}({r})"}
        keys = dict.__getitem__(s, "key")
        r = ("K" if op != "attack_enemy" and o == p else
             "Key" if op == "attack_enemy" and dict.__getitem__(keys[o], "enemy") == mine else "Q")
        return {{"at": f"at({r})", "enemy": f"key_of({r})", "held": f"holding({r})",
                 "in_door": f"in_door({r})"}[f]}
    if dom == "office":
        if k == "office":
            return {"office"}
        o = rest[0] if rest else None
        r = "P" if o == p else "Q"
        return {f"at({r})" if k == "item" else f"{k}({r})"}
    if k in ("soft", "hard"):
        return {f"{k}_rock"}
    if k == "holding":
        return {"holding"}
    o, f = rest
    kind = dict.__getitem__(dict.__getitem__(dict.__getitem__(s, "object"), o), "kind")
    if f == "kind":
        return {"type"}
    r = "P" if o == p else kind
    return {f"at({r})" if f == "at" else f"{'built' if kind == 'sticks' else f}({r})"}


def samples(dom: str, op: str) -> list[tuple]:
    """(state, its view, P as the code gets it, P's name, the actions)."""
    rng = random.Random(0)
    out = []
    if dom in ("taxi", "boxworld"):
        rows, d = sl.data(dom, op)
        by: dict = {}
        for i, p, a, _ in rows:
            by.setdefault((i, p), []).append(a)
        states = d["model"].states
        for i, p in rng.sample(sorted(by), min(N_STATES, len(by))):
            cells = sp._names(frozenset(sl.OLD[dom][0](states[i])["free"]))  # noqa: SLF001
            acts = []
            for a in by[i, p]:
                b = sp.Action(sp._rename(sl.OLD[dom][1](a), cells))  # noqa: SLF001
                b.after = rview(sl.view(dom, states[d["after"][i][a]]))
                acts.append(b)
            out.append((rview(sl.view(dom, states[i])), p, p, acts))
        return out
    from . import prompt_ablation as pa
    e = pa.load(dom, op).env
    for m in rng.sample(range(len(e.members)), min(N_STATES, len(e.members))):
        acts = sp.acts(e, m)
        for b in acts:
            b.after = rview(b.after)
        p = e.binding(m)
        out.append((rview(sp.view(e.dom, e.members[m][1])), p, next(iter(p.values())), acts))
    return out


def reads(dom: str, op: str, cand: dict, data: list[tuple]) -> dict:
    got = {"phi": set(), "psi": set()}
    errors = 0
    for kind in ("phi", "psi"):
        for f in cand.get(kind, []):
            fn = sp.compile_fn(f["code"])
            for s, p, name, acts in data:
                for b in acts if kind == "psi" else [None]:
                    LOG.clear()
                    try:
                        fn(s, p) if b is None else fn(s, p, b)
                    except Exception:  # noqa: BLE001 - counted
                        errors += 1
                    got[kind] |= set().union(*(lifted(dom, op, x, name, s) for x in LOG))
    return {k: sorted(v) for k, v in got.items()} | {"errors": errors}


def main(argv: list[str]) -> int:
    dom, op, home = argv
    sp.use(nf.VERSION)
    sp.dist = dist
    data = samples(dom, op)
    out = {}
    for n in range(5):
        for h in nf.history("feedback", dom, op, n):
            key = f"feedback|{n}|{op}|r{h['round']}c{h['index']}"
            try:
                out[key] = reads(dom, op, h["cand"], data)
            except Exception as e:  # noqa: BLE001 - a candidate that does not compile
                out[key] = {"broken": f"{type(e).__name__}: {e}"}
    Path(home).mkdir(parents=True, exist_ok=True)
    (Path(home) / f"{dom}_{op}.json").write_text(json.dumps(out, indent=1))
    print(dom, op, len(data), "states", len(out), "candidates",
          sum("broken" in v for v in out.values()), "broken")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
