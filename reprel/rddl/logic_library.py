"""The named predicates into which the LLM's picked features are translated.

``DEFINED``: auxiliary predicates; ``PLACES``: cells given by a formula, used like an object in
``at``; ``FEATURES``: name -> (parameters, meaning, formulas). A feature is a finite family of
predicates; its value is the vector of their truth values. Formulas: see ``logic``. T stands for the
feature's target: an operator parameter, an object or a place.
"""

# ruff: noqa: E501 - text for tables
from __future__ import annotations

from .logic import DEFINED, DIRS, PLACES

WARD = {"N": "north", "S": "south", "W": "west", "E": "east"}
AXES = ("vertical", "horizontal")

DEFINED.update({
    "toward": (("d", "T"), "exists(l, at(T, l) & beyond(here, d, l))"),
    "gap2": (("d", "T"), "exists(l, at(T, l) & beyond(go(1, d), d, l))"),
    "gap3": (("d", "T"), "exists(l, at(T, l) & beyond(go(2, d), d, l))"),
    "gap4": (("d", "T"), "exists(l, at(T, l) & beyond(go(3, d), d, l))"),
    "aligned": (("T",), "exists(l, at(T, l) & (~exists(d, vertical(d) & beyond(here, d, l))"
                        " | ~exists(d, horizontal(d) & beyond(here, d, l))))"),
    "near5x5": (("l",), "~exists(e, beyond(go(2, e), e, l))"),
    "along": (("d",), "(way == d) | (to == next(here, d))"),  # the action's direction
    "approach": (("T",), "exists(d, (to == next(here, d)) & toward(d, T))"),
    "recede": (("T",), "exists(l, at(T, l)) & exists(d, (to == next(here, d)) & ~toward(d, T))"),
    # Box World's cells
    "gemAt": (("l",), "exists(o, at(o, l) & key(o) & gem(o))"),
    "keyAt": (("l",), "exists(o, at(o, l) & key(o) & ~gem(o) & ~locked(o))"),
    "lockedKeyAt": (("l",), "exists(o, at(o, l) & key(o) & ~gem(o) & locked(o))"),
    "fits": (("T",), "exists(q, own(q) & sameColour(q, T))"),
    "lockFits": (("l",), "exists(o, at(o, l) & lock(o) & fits(o))"),
    "lockShut": (("l",), "exists(o, at(o, l) & lock(o) & ~fits(o))"),
    "bumps": (("l",), "lockedKeyAt(l) | lockShut(l)"),
    "clear": (("l",), "inside(l) & ~exists(o, at(o, l) & (key(o) | lock(o)))"),
    "passable": (("l", "T"), "clear(l) | (at(T, l) & fits(T))"),
    # Gold Miner, Dungeon World, CraftWorld
    "rocky": (("l",), "soft(l) | hard(l)"),
    "foe": (("o",), "enemy(o) & ~dead(o)"),
    "beside": (("o",), "exists(l, at(o, l) & within(here, 1, l) & ~(l == here))"),
    "standing": (("o",), "~(tree(o) & used(o))"),
    # MiniGrid: the way to the cell in front of the door
    "lead": (("d",), "(at(porch, here) & horizontal(d) & toward(d, D))"
                     " | (horizontal(d) & toward(d, porch))"
                     " | (vertical(d) & toward(d, porch)"
                     " & ~exists(e, horizontal(e) & toward(e, porch)))"),
    "side": (("d",), "vertical(d) & toward(d, porch)"
                     " & exists(e, horizontal(e) & toward(e, porch))"),
    "awayV": (("T",), "exists(d, facing(d) & vertical(d) & toward(back(d), T))"),
})
PLACES.update({
    "porch": "exists(m, at(D, m) & exists(e, horizontal(e) & toward(e, D) & (l == next(m, back(e)))))",
    "waypoint": "(toward(E, door) & at(door, l)) | (~toward(E, door) & at(G, l))",
    "aim": "(holding(K) & at(door, l)) | (~holding(K) & at(K, l))",
    "nearest": "at(X, l) & ~exists(m, at(X, m) & closer(m, l))",
    "firstNearest": "at(nearest, l) & ~exists(m, at(nearest, m) & listed(m, l))",
    "firstListed": "at(X, l) & ~exists(m, at(X, m) & listed(m, l))",
    "westNearest": "at(nearest, l) & ~exists(m, at(nearest, m) & (beyond(m, E, l)"
                   " | (~beyond(l, E, m) & beyond(m, N, l))))",
})
PLACE_MEANING = {
    "goal": "the destination of passenger P",
    "porch": "the cell next to door D on the agent's side",
    "waypoint": "the door while the agent is west of it, else the goal G",
    "aim": "the door while key K is held, else K",
    "nearest": "the cells of X closest to the agent (compares two distances)",
    "ring": "the 8 cells around the agent",
    "eastPart": "the cells of the 5x5 window east of the agent",
    "firstListed": "the first cell of X in the simulator's list",
    "westNearest": "among the closest cells of X, the most western, then the most southern",
    "Laser": "the laser", "Bomb": "the bomb supply", "Gold": "the gold",
    "firstNearest": "among the closest cells of X, the first in the simulator's list",
}


def dirs(f: str) -> list[str]:
    """One formula per direction; D# is the direction."""
    return [f.replace("D#", d) for d in DIRS]


def axes(f: str) -> list[str]:
    """One formula per axis; A# is ``vertical`` or ``horizontal``, B# the other one."""
    return [f.replace("A#", a).replace("B#", b) for a, b in (AXES, AXES[::-1])]


def _cells(classes: list[str], cells: list[str]) -> list[str]:
    return [c.replace("C#", x) for x in cells for c in classes]


RING = [f"next(go(1, {v}), {h})" for v in "NS" for h in "WE"]
NEXT, FAR = [f"go(1, {d})" for d in DIRS], [f"go(2, {d})" for d in DIRS]
KNIGHT = [f"next(go(2, {a}), {b})" for a in "NS" for b in "WE"] + [
    f"next(go(2, {a}), {b})" for a in "WE" for b in "NS"]
CORNERS = [f"next(next(go(2, {v}), {h}), {h})" for v in "NS" for h in "WE"]
CONTENT = ["inside(C#)", "gemAt(C#)", "keyAt(C#)", "lockedKeyAt(C#)", "lockFits(C#)",
           "lockShut(C#)"]
STEP = "exists(d, A#(d) & toward(d, T) & {})"
KINDS = {"craft": ("hammer", "axe", "rock", "tree", "sticks", "wheat", "bread"),
         "gold": ("laser", "bomb", "gold")}
THREAT = "total(o, foe(o) & agitated(o) & beside(o), dmg(o))"

FEATURES: dict[str, tuple[tuple[str, ...], str, list[str]]] = {
    # ---------------------------------------------------------------- where the target is
    "TargetToward": (("T",), "in which directions T lies", dirs("toward(D#, T)")),
    "TargetPlaced": (("T",), "T is on the map (not carried)", ["exists(l, at(T, l))"]),
    **{f"OffsetCap{k}": (("T",), f"rows and columns to T, with direction, capped at {k}", [
        f for j in range(1, k + 1)
        for f in dirs("toward(D#, T)" if j == 1 else f"gap{j}(D#, T)")]) for k in (2, 3, 4)},
    "RowOffsetCap2": (("T",), "rows to T, with direction, capped at 2", [
        f"{p}({d}, T)" for p in ("toward", "gap2") for d in "NS"]),
    "ColumnGapCap3": (("T",), "columns to T without direction, capped at 3", [
        f"exists(d, horizontal(d) & {p}(d, T))" for p in ("toward", "gap2", "gap3")]),
    "EastGapCap3": (("T",), "T is at least 2, at least 3 columns to the east", [
        "gap2(E, T)", "gap3(E, T)"]),
    **{f"DistanceCap{k}": (("T",), f"steps to T ignoring walls, capped at {k}", [
        f"exists(l, at(T, l) & within(here, {j}, l))" for j in range(k)]) for k in (3, 4)},
    "Contact": (("T",), "T is here, one step away, or neither", [
        "at(T, here)", "beside(T)"]),
    "DistanceFrom1Cap4": (("T",), "steps to T ignoring walls: at most 1, 2, 3 or more", [
        f"exists(l, at(T, l) & within(here, {j}, l))" for j in (1, 2, 3)]),
    "OffsetGap": (("T",), "T is at least 2 rows, at least 2 columns away", axes(
        "exists(d, A#(d) & gap2(d, T))")),
    "SquareDistanceCap3": (("T",), "the larger of row and column gap to T, capped at 3", [
        f"exists(d, {p}(d, T))" for p in ("toward", "gap2", "gap3")]),
    "LongerAxis": (("T",), "whether T is further away by rows, by columns or equally", axes(
        "exists(l, at(T, l) & exists(d, A#(d) & longer(d, l)))")),
    "TargetHere": (("T",), "T is on the agent's cell", ["at(T, here)"]),
    "TargetAdjacent": (("T",), "T is one step away", ["beside(T)"]),
    "TargetAligned": (("T",), "T is in the agent's row or column", ["aligned(T)"]),
    "WindowOffset": (("T",), "exact offset of T within the 5x5 window, else far", [
        "exists(l, at(T, l) & near5x5(l))"] + [
        f"exists(l, at(T, l) & near5x5(l)) & {p}({d}, T)" for p in ("toward", "gap2")
        for d in DIRS]),
    "BombOffset": ((), "exact offset of the bomb supply within the 5x5 window, unless a bomb is"
                   " held", [f"~exists(o, holding(o) & bomb(o)) & {x}" for x in [
                       "exists(l, at(Bomb, l) & near5x5(l))"] + [
                       f"exists(l, at(Bomb, l) & near5x5(l)) & {p}({d}, Bomb)"
                       for p in ("toward", "gap2") for d in DIRS]]),
    "SideOfDoor": (("T",), "T is west of, east of or in the door's column", [
        f"exists(l, at(T, l) & exists(m, at(door, m) & beyond(l, {d}, m)))" for d in "EW"]),
    "AgentWestOfDoor": ((), "the agent is west of the door", ["toward(E, door)"]),
    "AgentSideOfDoor": ((), "the agent is west of, east of or in the door's column", [
        "toward(E, door)", "toward(W, door)"]),
    "SameSideOfDoor": (("T",), "T and the agent are on the same side of the door", [
        "exists(l, at(T, l) & exists(m, at(door, m) & ~exists(d, horizontal(d)"
        " & ((beyond(l, d, m) & ~beyond(here, d, m)) | (~beyond(l, d, m) & beyond(here, d, m))))))"
    ]),
    "KeyBetween": (("T",), "another key lies in the rectangle between the agent and T", [
        "exists(l, at(T, l) & exists(o, key(o) & ~(o == T) & exists(m, at(o, m)"
        " & ~exists(d, beyond(here, d, m) & beyond(l, d, m)))))"]),
    # ---------------------------------------------------------------- free cells
    "OpenNeighbours": ((), "which neighbour cells are open", [f"open({c})" for c in NEXT]),
    "OpenSecond": ((), "which cells two steps away are open", [f"open({c})" for c in FAR]),
    "OpenRing": ((), "which of the 8 surrounding cells are open", [
        f"open({c})" for c in NEXT + RING]),
    "AnyOpen": ((), "some neighbour cell is open", ["exists(d, open(go(1, d)))"]),
    "OpenToward": (("T",), "the next cell towards T is open, per axis", axes(
        STEP.format("open(go(1, d))"))),
    "OpenTowardCount": (("T",), "on how many axes the next cell towards T is open", [
        f"atleast({j}, d, toward(d, T) & open(go(1, d)))" for j in (1, 2)]),
    "SomeWayOpen": (("T",), "T is not adjacent and some next cell towards it is open", [
        "~beside(T) & exists(d, toward(d, T) & open(go(1, d)))"]),
    "ApproachOpen": (("T",), "some next cell towards T is open", [
        "exists(d, toward(d, T) & open(go(1, d)))"]),
    "SecondToward": (("T",), "T is at least 2 away on an axis, and the second cell is open", [
        *axes("exists(d, A#(d) & gap2(d, T))"),
        *axes("exists(d, A#(d) & gap2(d, T) & open(go(2, d)))")]),
    "SecondOpenToward": (("T",), "the second cell towards T is open, per axis", axes(
        STEP.format("open(go(2, d))"))),
    "TwoOpenToward": (("T",), "T is at least 2 away on an axis, and both next cells are open", [
        *axes("exists(d, A#(d) & gap2(d, T))"),
        *axes("exists(d, A#(d) & gap2(d, T) & open(go(1, d)) & open(go(2, d)))")]),
    "DiagonalOpen": (("T",), "T is off both axes and the diagonal cell towards it is open", [
        "exists(d, vertical(d) & toward(d, T) & exists(e, horizontal(e) & toward(e, T)"
        " & open(next(go(1, d), e))))"]),
    "KnightOpen": (("T",), "two cells along one axis and one along the other, towards T, is open",
                   axes("exists(d, A#(d) & toward(d, T) & (exists(e, B#(e) & toward(e, T)"
                        " & open(next(go(2, d), e))) | (~exists(e, B#(e) & toward(e, T))"
                        " & open(go(2, d)))))")),
    "SidePathOpen": (("T",), "a detour north / south and then towards T is open", [
        f"open(go(1, {v})) & ~exists(e, horizontal(e) & toward(e, T)"
        f" & ~open(next(go(1, {v}), e)))" for v in "NS"]),
    "ColumnFirstOpen": (("T",), "the next cell towards T is open, along the row if possible", [
        "exists(d, horizontal(d) & toward(d, T) & open(go(1, d))) | (~exists(d, horizontal(d)"
        " & toward(d, T)) & exists(d, vertical(d) & toward(d, T) & open(go(1, d))))"]),
    # ---------------------------------------------------------------- hand
    "HandEmpty": ((), "nothing is held", ["~exists(o, holding(o))"]),
    "HoldingTarget": (("T",), "T is held", ["holding(T)"]),
    "HeldStatus": (("T",), "the hand holds nothing, T or something else", [
        "holding(T)", "exists(o, holding(o))"]),
    "HoldingHammer": ((), "the hammer is held", ["exists(o, holding(o) & hammer(o))"]),
    "HoldingAxe": ((), "the hand holds nothing, the axe or something else", [
        "exists(o, holding(o))", "exists(o, holding(o) & axe(o))"]),
    "HoldingLaser": ((), "the laser is held", ["exists(o, holding(o) & laser(o))"]),
    "HeldTool": ((), "kind of the held object (Gold Miner)", [
        f"exists(o, holding(o) & {k}(o))" for k in KINDS["gold"]]),
    "HeldKind": ((), "kind of the held object (CraftWorld)", [
        f"exists(o, holding(o) & {k}(o))" for k in KINDS["craft"]]),
    # ---------------------------------------------------------------- Taxi
    "Unavailable": (("P",), "P is in the taxi or delivered", ["holding(P) | delivered(P)"]),
    # ---------------------------------------------------------------- Box World
    "KeyStatus": (("K",), "K is owned, locked or free", ["own(K)", "locked(K)"]),
    "NothingOwned": ((), "no key is owned", ["~exists(o, own(o))"]),
    "KeyFits": (("L",), "the owned key opens L", ["fits(L)"]),
    "NeighbourContents": ((), "what is on each neighbour cell", _cells(CONTENT, NEXT)),
    "WindowContents": ((), "what is on each cell of the 5x5 window", _cells(
        CONTENT, ["here", *NEXT, *FAR, *RING, *KNIGHT, *CORNERS])),
    "ObstacleMap": ((), "the 8 surrounding and 4 second cells: blocked, empty, fitting lock, key",
                    _cells(["clear(C#)", "lockFits(C#)", "keyAt(C#) | gemAt(C#)"],
                           NEXT + RING + FAR)),
    "RingClasses": (("T",), "the 8 surrounding cells: T, outside, blocked or passable", _cells(
        ["at(T, C#)", "~at(T, C#) & inside(C#)", "~at(T, C#) & bumps(C#)"], NEXT + RING)),
    "BlockedCount4": ((), "number of blocked cells in the 5x5 window, capped at 4", [
        f"atleast({j}, o, exists(l, at(o, l) & near5x5(l) & ((key(o) & ~gem(o) & locked(o))"
        " | (lock(o) & ~fits(o)))))" for j in (1, 2, 3, 4)]),
    "StepClasses": (("T",), "the next cell towards T, per axis: T, blocked, empty, lock, key", [
        x for c in ("at(T, go(1, d))", "~at(T, go(1, d)) & clear(go(1, d))",
                    "~at(T, go(1, d)) & lockFits(go(1, d))",
                    "~at(T, go(1, d)) & (keyAt(go(1, d)) | gemAt(go(1, d)))")
        for x in axes(STEP.format(c))]),
    "StepContents": (("T",), "what is on the next cell towards T, per axis", [
        x for c in CONTENT for x in axes(STEP.format(c.replace("C#", "go(1, d)")))]),
    "StepKinds": (("T",), "the next cell towards T, per axis: T, blocked, empty or other", [
        x for c in ("at(T, go(1, d))", "~at(T, go(1, d)) & clear(go(1, d))",
                    "~at(T, go(1, d)) & inside(go(1, d)) & ~bumps(go(1, d))")
        for x in axes(STEP.format(c))]),
    "SecondClass": (("T",), "the second cell along the longer axis to T: T, blocked, empty, ...", [
        "exists(d, major(d, T) & " + c + ")" for c in (
            "at(T, go(2, d))", "~at(T, go(2, d)) & clear(go(2, d))",
            "~at(T, go(2, d)) & lockFits(go(2, d))",
            "~at(T, go(2, d)) & (keyAt(go(2, d)) | gemAt(go(2, d)))")]),
    "PassableNeighbours": (("T",), "which neighbour cells are empty or T with its key owned", dirs(
        "passable(go(1, D#), T)")),
    "PassableToward": (("T",), "which of them bring the agent closer to T", dirs(
        "toward(D#, T) & passable(go(1, D#), T)")),
    "NeighbourKinds": (("T",), "each neighbour cell: T, blocked, a key or other", _cells(
        ["at(T, C#)", "~at(T, C#) & keyAt(C#)", "~at(T, C#) & inside(C#) & ~bumps(C#)"], NEXT)),
    "NeighbourHazards": ((), "each neighbour cell: outside, blocked, wrong key or gem, other",
                         _cells(["inside(C#)", "bumps(C#)", "~bumps(C#) & (gemAt(C#) | exists(o, at(o, C#)"
                                 " & key(o) & ~exists(q, own(q) & sameColour(q, o))))"], NEXT)),
    # ---------------------------------------------------------------- MiniGrid
    "Facing": ((), "the agent's direction", dirs("facing(D#)")),
    "FacingRow": ((), "the agent faces along its row", ["exists(d, facing(d) & horizontal(d))"]),
    "FacingTarget": (("T",), "the agent faces towards T, away from it, or neither", [
        "exists(d, facing(d) & toward(d, T))", "exists(d, facing(d) & toward(back(d), T))"]),
    "FacingAxis": (("T",), "as FacingTarget, for rows and columns separately", [
        *axes("exists(d, facing(d) & A#(d) & toward(d, T))"),
        *axes("exists(d, facing(d) & A#(d) & toward(back(d), T))")]),
    "HeadingClass": (("T",), "facing along or across the row, towards T or away", [
        *axes("exists(d, facing(d) & A#(d) & toward(d, T))"), "awayV(T)",
        "exists(d, facing(d) & vertical(d))"]),
    "FacingSideways": (("T",), "facing towards T, or at a right angle to a direction towards T", [
        "exists(d, facing(d) & toward(d, T))",
        "exists(d, facing(d) & ~toward(d, T) & (toward(right(d), T) | toward(left(d), T)))"]),
    "TargetSide": (("T",), "T is ahead, behind, to the right or left", [
        "exists(d, facing(d) & toward(d, T))",
        *(f"exists(d, facing(d) & toward({t}(d), T))" for t in ("right", "back", "left"))]),
    "AheadIsTarget": (("T",), "T is on the cell ahead", [
        "exists(d, facing(d) & at(T, go(1, d)))"]),
    "AheadKind": (("T",), "the cell ahead: wall, empty, T, door or other", [
        "wallAhead()", "emptyAhead()", "ahead(T)", "ahead(door)"]),
    "AheadEmpty": ((), "the cell ahead is empty", ["emptyAhead()"]),
    "AheadPlain": ((), "the cell ahead: wall, empty or something", ["wallAhead()", "emptyAhead()"]),
    "OpenAhead": ((), "the cell ahead can be entered", ["exists(d, facing(d) & open(go(1, d)))"]),
    "OpenBeside": ((), "the cells left and right of the agent can be entered", [
        f"exists(d, facing(d) & open(go(1, {t}(d))))" for t in ("left", "right")]),
    "OpenAcross": (("T",), "the two cells beside the agent, the one towards T first", [
        "exists(d, facing(d) & horizontal(d)) & exists(e, vertical(e) & (toward(e, T)"
        " | ((e == S) & ~exists(d, vertical(d) & toward(d, T)))) & open(go(1, {0})))".replace(
            "{0}", x) for x in ("e", "back(e)")] + [
        f"exists(d, facing(d) & vertical(d)) & exists(e, horizontal(e) & toward(e, T)"
        f" & open(go(1, {x})))" for x in ("e", "back(e)")]),
    "CornerOpen": (("T",), "the next cell towards T is open, diagonal unless T is aligned", [
        "exists(d, vertical(d) & toward(d, T) & exists(e, horizontal(e) & toward(e, T)"
        " & open(next(go(1, d), e)))) | (aligned(T) & exists(d, toward(d, T) & open(go(1, d))))"]),
    "DoorState": ((), "the door is open, closed or locked", ["doorOpen()", "doorLocked()"]),
    "DoorOpen": ((), "the door is open", ["doorOpen()"]),
    "KeyFitsDoor": (("T",), "T has the door's colour", ["sameColour(T, door)"]),
    "RouteTurn": ((), "the direction to take to the front of the door, seen from the agent", [
        "exists(d, facing(d) & lead(d))",
        *(f"exists(d, facing(d) & lead({t}(d)))" for t in ("right", "back"))]),
    "RouteOpen": ((), "the next cells on the way to the front of the door are open", [
        "exists(d, lead(d) & open(go(1, d)))", "exists(d, side(d) & open(go(1, d)))"]),
    # ---------------------------------------------------------------- Dungeon World
    **{f"EnemyHealthCap{k}": (("T",), f"hit points of T, capped at {k}", [
        f"hp(T) >= {j}" for j in range(1, k + 1)]) for k in (3, 5, 6)},
    **{f"HealthCap{k}": ((), f"the agent's hit points, capped at {k}", [
        f"hp(agent) >= {j}" for j in range(1, k + 1)]) for k in (3, 4)},
    "EnemyAgitated": (("T",), "T is agitated and strikes next", ["agitated(T)"]),
    "EnemyDamage": (("T",), "hit points one strike of T costs", ["dmg(T) >= 2", "dmg(T) >= 3"]),
    "SurvivalMargin": (("T",), "hit points left after one strike of T, from -1 to 2", [
        f"hp(agent) >= dmg(T) + {j}" for j in (0, 1, 2)]),
    "OtherAdjacent": (("T",), "another living enemy is next to the agent", [
        "exists(o, foe(o) & ~(o == T) & beside(o))"]),
    "OtherThreat": (("T",), "another agitated enemy is next to the agent", [
        "exists(o, foe(o) & ~(o == T) & agitated(o) & beside(o))"]),
    "OtherThreatCount": (("T",), "number of other agitated enemies next to the agent, up to 2", [
        f"atleast({j}, o, foe(o) & ~(o == T) & agitated(o) & beside(o))" for j in (1, 2)]),
    "OtherDamage": (("T",), "damage all other adjacent enemies can do, capped at 3", [
        f"total(o, foe(o) & ~(o == T) & beside(o), dmg(o)) >= {j}" for j in (1, 2, 3)]),
    "ThreatCap3": ((), "damage the adjacent agitated enemies do next, capped at 3", [
        f"{THREAT} >= {j}" for j in (1, 2, 3)]),
    "ThreatLethal": ((), "that damage kills the agent", [
        f"({THREAT} >= hp(agent)) & ({THREAT} >= 1)"]),
    "HealthAfterThreat": ((), "hit points left after that damage, from -1 to 3", [
        f"hp(agent) >= {THREAT} + {j}" for j in (0, 1, 2, 3)]),
    # ---------------------------------------------------------------- Office (thin walls)
    "WallsHere": ((), "which sides of the agent's cell have a wall", dirs("wall(here, D#)")),
    "WallToward": (("T",), "a wall blocks the next step towards T, per axis", axes(
        STEP.format("wall(here, d)"))),
    "SecondWallToward": (("T",), "a wall blocks the second step towards T, per axis", axes(
        STEP.format("wall(go(1, d), d)"))),
    "RunToward": (("T",), "steps towards T without a wall, up to 2, per axis", [
        *axes(STEP.format("~wall(here, d)")),
        *axes(STEP.format("~wall(here, d) & ~wall(go(1, d), d)"))]),
    "ClearTowardCount": (("T",), "steps towards T without a wall and not past T, up to 2", [
        *axes(STEP.format("~wall(here, d)")),
        *axes("exists(d, A#(d) & gap2(d, T) & ~wall(here, d) & ~wall(go(1, d), d))")]),
    "ExitsHere": ((), "number of open sides of the agent's cell", [
        f"atleast({j}, d, ~wall(here, d))" for j in (1, 2, 3, 4)]),
    "NeighbourExits": ((), "number of open sides of each neighbour cell", [
        f"atleast({j}, e, ~wall({c}, e))" for c in NEXT for j in (1, 2, 3, 4)]),
    "WalledNeighbours": ((), "number of neighbour cells with a wall", [
        f"atleast({j}, d, exists(e, wall(go(1, d), e)))" for j in (1, 2, 3, 4)]),
    # ---------------------------------------------------------------- CraftWorld
    "KindToward": (("T",), "kind of the object on the next cell towards T, per axis", [
        x for k in KINDS["craft"] for x in axes(STEP.format(
            f"exists(o, at(o, go(1, d)) & {k}(o) & standing(o))"))]),
    "RockToward": (("T",), "the next cell towards T is open and has a rock, per axis", axes(
        STEP.format("open(go(1, d)) & exists(o, rock(o) & at(o, go(1, d)))"))),
    "BlockerToward": (("T",), "what blocks the next cell towards T, along the column if possible", [
        "exists(d, rowFirst(d, T) & ~open(go(1, d)))",
        *(f"exists(d, rowFirst(d, T) & ~open(go(1, d)) & exists(o, at(o, go(1, d)) & {k}(o)))"
          for k in ("rock", "tree")),
        "exists(d, rowFirst(d, T) & ~open(go(1, d)) & ~exists(o, at(o, go(1, d))))"]),
    # ---------------------------------------------------------------- Gold Miner
    "NeighbourRock": ((), "each neighbour cell: soft rock, hard rock, no rock or outside", _cells(
        ["soft(C#)", "hard(C#)", "inside(C#)"], NEXT)),
    "RockCount4": ((), "number of rocks on the 8 surrounding cells, capped at 4", []),
    "RockTowardTarget": (("T",), "the next cell towards T, per axis: soft, hard or no rock", [
        x for c in ("soft", "hard") for x in axes(STEP.format(f"{c}(go(1, d))"))]),
    "RockRun": (("T",), "rocks on the two next cells to the east, and north or south towards T", [
        "rocky(go(1, E)) | rocky(go(2, E))", "rocky(go(1, E)) & rocky(go(2, E))",
        "exists(d, vertical(d) & toward(d, T) & (rocky(go(1, d)) | rocky(go(2, d))))",
        "exists(d, vertical(d) & toward(d, T) & rocky(go(1, d)) & rocky(go(2, d)))"]),
    "RockAtTarget": (("T",), "T's cell: carried, outside the window, soft, hard or no rock", [
        "exists(l, at(T, l))", "exists(l, at(T, l) & near5x5(l))",
        "exists(l, at(T, l) & near5x5(l) & soft(l))", "exists(l, at(T, l) & near5x5(l) & hard(l))"]),
    "RockMajorStep": (("T",), "rock on the next cell along the longer axis to T", [
        f"exists(d, majorRow(d, T) & {c}(go(1, d)))" for c in ("soft", "hard")]),
}
DEFINED.update({
    # the longer axis to T; a tie goes to rows (major) or to columns (majorRow)
    "major": (("d", "T"), "toward(d, T) & exists(l, at(T, l) & (longer(d, l) | (vertical(d)"
                          " & ~exists(e, horizontal(e) & longer(e, l)))))"),
    "majorRow": (("d", "T"), "toward(d, T) & exists(l, at(T, l) & (longer(d, l) | (horizontal(d)"
                             " & ~exists(e, vertical(e) & longer(e, l)))))"),
    "rowFirst": (("d", "T"), "toward(d, T) & (vertical(d) | ~exists(e, vertical(e)"
                             " & toward(e, T)))"),
})


FEATURES["RockCount4"] = ((), "number of rocks on the 8 surrounding cells, capped at 4", [
    f"atleast({j}, l, at(ring, l) & rocky(l))" for j in (1, 2, 3, 4)])
for _k in ("soft", "hard"):
    FEATURES[f"{_k.title()}RockEast"] = (
        (), f"number of {_k} rocks in the part of the window to the east, capped at 3",
        [f"atleast({j}, l, at(eastPart, l) & {_k}(l))" for j in (1, 2, 3)])

# -------------------------------------------------------------------- action features
ACTIONS: dict[str, tuple[tuple[str, ...], str, list[str]]] = {
    "ActionDirection": ((), "direction of the action's cell, or of the turn", dirs("along(D#)")),
    "ActionMoveDirection": ((), "direction of the action's cell (nothing for a turn)", dirs(
        "to == next(here, D#)")),
    "ActionAxis": ((), "whether the action's cell is in the row or the column", axes(
        "exists(d, A#(d) & (to == next(here, d)))")),
    "MovesCloser": (("T",), "the action's cell is one step closer to T", ["approach(T)"]),
    "MovesAway": (("T",), "the action's cell is one step further from T", ["recede(T)"]),
    "TurnsToward": (("T",), "the agent turns or steps in a direction towards T", [
        "exists(d, along(d) & toward(d, T))"]),
    "TurnsAway": (("T",), "the agent turns or steps in a direction away from T", [
        "exists(d, along(d) & toward(back(d), T))"]),
    "LeavesTarget": (("T",), "the agent turns away from T, or its step leads further from T", [
        "(act(turn) & toward(back(way), T)) | recede(T)"]),
    "NearestCloser": (("T",), "the closest cell of T gets closer, stays as close, or neither", [
        "exists(m, at(nearest, m) & exists(l, at(T, l) & lessFar(to, l, here, m)))",
        "exists(m, at(nearest, m) & exists(l, at(T, l) & ~lessFar(here, m, to, l)))"]),
    "EntersTarget": (("T",), "the action's cell is T's", ["at(T, to)"]),
    "EntersAdjacent": (("T",), "the action's cell is next to T", [
        "act(move) & exists(l, at(T, l) & within(to, 1, l) & ~(l == to))"]),
    "EntersAligned": (("T",), "the action's cell is in T's row or column", [
        "act(move) & exists(l, at(T, l) & (~exists(d, vertical(d) & beyond(to, d, l))"
        " | ~exists(d, horizontal(d) & beyond(to, d, l))))"]),
    "EntersOpen": ((), "the action's cell is open", ["open(to)"]),
    "ActsOnTarget": (("T",), "the action's object is T", ["arg == T"]),
    "PicksTarget": (("T",), "the action picks up T", ["act(pickup) & (arg == T)"]),
    "AttacksTarget": (("T",), "the action attacks T", ["act(attack) & (arg == T)"]),
    "AttacksOwner": (("T",), "the action attacks the enemy that had key T", [
        "act(attack) & keyOf(T, arg)"]),
    "AttackHits": (("T",), "the agent attacks while it faces T", [
        "act(attack) & exists(d, facing(d) & at(T, go(1, d)))"]),
    "AttackKills": ((), "the attacked enemy has one hit point left", [
        "act(attack) & (hp(arg) >= 1) & ~(hp(arg) >= 2)"]),
    "HandlesTarget": (("T",), "pickup or unlock while the agent faces T", [
        "(act(pickup) | act(unlock)) & exists(d, facing(d) & at(T, go(1, d)))"]),
    "TakesKeyOf": (("T",), "the action attacks T or picks up its key", [
        "act(attack) & (arg == T)", "act(pickup) & keyOf(arg, T)"]),
    "MoveClass": (("T",), "the action's cell is T's, blocked, closer to T or other", [
        "at(T, to)", "~at(T, to) & open(to)", "~at(T, to) & open(to) & approach(T)"]),
    "AlignsCloser": (("T",), "it is open, closer to T and in T's row or column", [
        "~at(T, to) & open(to) & approach(T) & exists(l, at(T, l) & (~exists(d, vertical(d)"
        " & beyond(to, d, l)) | ~exists(d, horizontal(d) & beyond(to, d, l))))"]),
    "BumpsInto": ((), "the action's cell has a locked key or a lock that does not fit", [
        "bumps(to)"]),
    "EntersClass": (("T",), "the action's cell: T, blocked, empty or other", [
        "at(T, to)", "~at(T, to) & clear(to)", "~at(T, to) & inside(to) & ~bumps(to)"]),
    "ActionObject": (("T",), "the action's object: T, the door or other", [
        "arg == T", "arg == door"]),
    "UsesDoor": ((), "the action's object is the door", ["arg == door"]),
    "TogglesTarget": (("T",), "the action opens T", ["act(toggle) & (arg == T)"]),
    "TurnSide": ((), "the turn is to the right or to the left", [
        f"exists(d, facing(d) & (way == {t}(d)))" for t in ("right", "left")]),
    "ActionSide": ((), "direction of the action seen from the agent: ahead, right, back or left", [
        "exists(d, facing(d) & along(d))",
        *(f"exists(d, facing(d) & along({t}(d)))" for t in ("right", "back", "left"))]),
    "RouteStep": ((), "along the way to the front of the door: first, second, back or other", [
        "exists(d, along(d) & lead(d))", "exists(d, along(d) & side(d) & ~lead(d))",
        "exists(d, along(d) & lead(back(d)) & ~side(d))", "exists(d, along(d))"]),
    "DoorManoeuvre": (("T",), "step towards T; turn along T's row or column, towards T or not", [
        "act(move) & approach(T)", "act(turn) & horizontal(way) & awayV(T)",
        "act(turn) & horizontal(way) & ~awayV(T) & toward(way, T)", "act(turn) & vertical(way)",
        "act(turn) & vertical(way) & toward(way, T)",
        "act(turn) & vertical(way) & ~exists(d, vertical(d) & toward(d, T)) & open(go(1, way))",
        "act(turn) & vertical(way) & exists(d, vertical(d) & toward(d, T))"]),
    "TurnPreference": (("T",), "turn towards T, along rows or columns; east or south if aligned", [
        "act(turn) & vertical(way)",
        *axes("act(turn) & A#(way) & (toward(way, T) | (~exists(d, A#(d) & toward(d, T))"
              " & ((way == E) | (way == S))))")]),
    "TargetKindEntered": ((), "kind of the object on the action's cell (CraftWorld)", [
        f"exists(o, at(o, to) & {k}(o) & standing(o))" for k in KINDS["craft"]]),
    "EntersRock": ((), "the action's cell has a rock", ["exists(o, rock(o) & at(o, to))"]),
    "ObjectKind": ((), "kind of the action's object (CraftWorld)", [
        f"{k}(arg)" for k in KINDS["craft"]]),
    "PicksHammer": ((), "the action picks up the hammer", ["act(pickup) & hammer(arg)"]),
    "ToolKind": ((), "kind of the action's object (Gold Miner)", [
        f"{k}(arg)" for k in KINDS["gold"]]),
    "RockAhead": ((), "the action's cell: soft, hard or no rock, or outside", [
        "soft(to)", "hard(to)", "inside(to)"]),
    "ExitsEntered": ((), "number of open sides of the action's cell", [
        f"atleast({j}, d, ~wall(to, d))" for j in (1, 2, 3, 4)]),
    "KeepsProgress": (("T",), "from the action's cell another step towards T has no wall", [
        "exists(l, at(T, l) & exists(d, beyond(to, d, l) & ~wall(to, d)))"]),
    "RelativeMove": (("T",), "per axis: no step, towards T, away from it, or T is aligned", [
        *axes("exists(d, A#(d) & (to == next(here, d)))"),
        *axes("exists(d, A#(d) & (to == next(here, d)) & toward(d, T))"),
        *axes("exists(d, A#(d) & (to == next(here, d)) & toward(back(d), T))")]),
    # only for move and fire: two picks ignore detonate
    "DrillAxis": ((), "for move and fire: whether the cell is in the row or the column", axes(
        "(act(move) | act(fire)) & exists(d, A#(d) & (to == next(here, d)))")),
    "DrillCloser": (("T",), "for move and fire: the cell is closer to T", [
        "(act(move) | act(fire)) & approach(T)"]),
    "DrillRock": ((), "for move and fire: soft, hard or no rock", [
        f"(act(move) | act(fire)) & {k}(to)" for k in ("soft", "hard", "inside")]),
    "DrillTarget": (("T",), "for move and fire: the cell is T's", [
        "(act(move) | act(fire)) & at(T, to)"]),
    "StepCloser": (("T",), "a move to a cell closer to T", ["act(move) & approach(T)"]),
}
