"""The states that the LLM's features saw (``view`` of each domain) as structures of ``logic``."""

from __future__ import annotations

from .logic import World

ROWS = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}  # cells are (row, column)
XY_DOWN = {"N": (0, -1), "S": (0, 1), "W": (-1, 0), "E": (1, 0)}  # MiniGrid: (x, y), y grows south
XY_UP = {"N": (0, 1), "S": (0, -1), "W": (-1, 0), "E": (1, 0)}  # Office: y grows north
VEC = {"minigrid": XY_DOWN, "office": XY_UP}
COMPASS = {"up": "N", "down": "S", "left": "W", "right": "E",
           "north": "N", "south": "S", "west": "W", "east": "E"}
DAMAGE = {"dragon": 2, "skeleton": 1, "wraith": 3}
ROLE = {"E": "Enemy"}  # E is also a direction


def world(dom: str, v: dict, p: dict | str) -> World:
    here = v["taxi"] if dom == "taxi" else v["agent"]
    if dom in ("taxi", "boxworld"):
        p = {{"taxi": "P", "boxworld": "K" if p in v.get("keys", ()) else "L"}[dom]: p}
    w = World(tuple(here), {}, {ROLE.get(k, k): x for k, x in p.items()})
    w.vec = VEC.get(dom, ROWS)
    BUILD[dom](w, v)
    return w


def act(w: World, a: dict) -> None:
    """Puts an action into the structure."""
    w.name, to = a["name"], a.get("to")
    w.way = COMPASS[to] if isinstance(to, str) else None
    w.to = tuple(to) if to is not None and w.way is None else None
    w.arg = a.get("object", a.get("passenger"))


def _put(w: World, at: dict) -> None:
    w.pos.update({o: [tuple(c)] if c is not None else [] for o, c in at.items()})


def _unary(w: World, **sets) -> None:  # noqa: ANN003
    w.rel.update({p: {(o,) for o in os} for p, os in sets.items()})


def _patch(w: World, patch: dict) -> dict:
    return {(w.here[0] + d[0], w.here[1] + d[1]): x for d, x in patch.items()}


def _colours(w: World, of: dict) -> None:
    w.test["sameColour"] = lambda a, b: of.get(a) == of.get(b)


def _taxi(w: World, v: dict) -> None:
    ps, free = v["passengers"], v["free"]
    _put(w, {p: x["at"] for p, x in ps.items()})
    _put(w, {"goal": ps[w.role["P"]]["dest"]})
    _unary(w, **{"holding": [p for p, x in ps.items() if x["in_taxi"]],
                 "delivered": [p for p, x in ps.items() if x["delivered"]]})
    w.test["open"] = lambda c: c in free


def _boxworld(w: World, v: dict) -> None:
    keys, locks, (h, b) = v["keys"], v["locks"], v["size"]
    _put(w, {o: x["at"] for o, x in {**keys, **locks}.items()})
    _unary(w, key=keys, lock=locks, gem=[k for k, x in keys.items() if x["gem"]],
           locked=[k for k, x in keys.items() if x["locked"]],
           own=[k for k, x in keys.items() if x["own"]])
    _colours(w, {o: x["colour"] for o, x in {**keys, **locks}.items()})
    w.test["inside"] = lambda c: 0 <= c[0] < h and 0 <= c[1] < b


def _minigrid(w: World, v: dict) -> None:
    keys = [o for o in v["at"] if o not in ("door", "goal")]
    _put(w, v["at"])
    _unary(w, key=keys, facing=[COMPASS[v["facing"]]],
           holding=[v["holding"]] if v["holding"] else [])
    _colours(w, v["color"])
    free = _patch(w, v["window"])
    w.test.update({"open": lambda c: free.get(c, False), "ahead": lambda o: v["ahead"] == o,
                   "wallAhead": lambda: v["ahead"] == "wall",
                   "emptyAhead": lambda: v["ahead"] == "empty",
                   "doorOpen": lambda: v["open"], "doorLocked": lambda: v["locked"]})


def _dungeon(w: World, v: dict) -> None:
    es, ks = v["enemy"], v["key"]
    _put(w, {**{e: x["at"] for e, x in es.items()}, **{k: x["at"] for k, x in ks.items()},
             "door": v["door"]})
    _unary(w, enemy=es, dead=[e for e, x in es.items() if x["dead"]],
           agitated=[e for e, x in es.items() if x["agitated"]],
           holding=[k for k, x in ks.items() if x["held"]], facing=[COMPASS[v["facing"]]])
    w.rel["keyOf"] = {(k, x["enemy"]) for k, x in ks.items()}
    w.num = {"hp": {"agent": v["hp"], **{e: x["hp"] for e, x in es.items()}},
             "dmg": {e: DAMAGE[x["kind"]] for e, x in es.items()}}
    free = _patch(w, v["window"])
    w.test["open"] = lambda c: free.get(c, False)


def _office(w: World, v: dict) -> None:
    items = {i: [tuple(c) for c in cs] for i, cs in v["item"].items()}
    w.pos.update(items)
    _put(w, {"office": v["office"]})
    _unary(w, holding=v["with"])
    walls = {c: {COMPASS[d] for d in ds} for c, ds in _patch(w, v["blocked"]).items()}
    w.test["wall"] = lambda c, d: d in walls.get(c, ())
    order = items.get(w.role["X"], [])
    w.test["listed"] = lambda a, b: order.index(a) < order.index(b)


def _objects(w: World, v: dict) -> None:
    os = v["object"]
    _put(w, {o: x["at"] for o, x in os.items()})
    kinds: dict[str, list] = {}
    for o, x in os.items():
        kinds.setdefault(x["kind"], []).append(o)
    _unary(w, holding=[v["holding"]] if v["holding"] else [], **kinds)


def _craftworld(w: World, v: dict) -> None:
    _objects(w, v)
    _unary(w, used=[o for o, x in v["object"].items() if x["used"]])
    free = _patch(w, v["window"])
    w.test["open"] = lambda c: free.get(c, False)


def _goldminer(w: World, v: dict) -> None:
    _objects(w, v)
    for k in ("laser", "bomb", "gold"):  # one of each is in reach of the features' code
        o = next((o for o, x in v["object"].items() if x["kind"] == k), None)
        w.role[k.title()] = o or k
    rock = _patch(w, v["rock"])
    w.test.update({"soft": lambda c: rock.get(c) == "soft", "hard": lambda c: rock.get(c) == "hard",
                   "inside": lambda c: rock.get(c, "outside") != "outside"})
    (r, c), near = w.here, (-1, 0, 1)
    w.pos["ring"] = [(r + i, c + j) for i in near for j in near if (i, j) != (0, 0)]
    w.pos["eastPart"] = [(r + i, c + j) for i in range(-2, 3) for j in (1, 2)]


BUILD = {"taxi": _taxi, "boxworld": _boxworld, "minigrid": _minigrid, "dungeon": _dungeon,
         "office": _office, "craftworld": _craftworld, "goldminer": _goldminer}
