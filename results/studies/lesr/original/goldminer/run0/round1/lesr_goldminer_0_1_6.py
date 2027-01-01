import heapq
from functools import lru_cache

import numpy as np

N_SRC = 45                 # updated_s[0:45] is the unchanged source state
N_EXTRA = 21               # updated_s[45:66] are task features
GRID = 4                   # source layout: row-major, 4 columns wide
STEP_COST = 0.1            # environment cost per action
GAMMA = 0.99
H_CAP = 60.0               # cap and normalisation for remaining actions
FAIL_EXTRA = 10.0          # destroyed gold sits this far below the cap
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E
HAND_EMPTY, HAND_LASER, HAND_BOMB, HAND_GOLD = 0, 1, 2, 3
NO_CELL = -1


def _as_int(x):
    return int(np.rint(x))


def _successors(node, R, C, rock, bomb_ok, gold, supply):
    """Macro-actions from node = (cell, hand, lloc, opened).
    rock/bomb_ok/opened are bitmasks over cell ids (r*GRID + c)."""
    cell, hand, lloc, opened = node
    r, c = divmod(cell, GRID)
    out = []

    for d, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        nb = nr * GRID + nc
        bit = 1 << nb
        is_rock = ((rock >> nb) & 1) and not ((opened >> nb) & 1)
        if not is_rock:
            out.append((1.0, (nb, hand, lloc, opened), ("move", d)))
        elif hand == HAND_LASER and nb != gold:
            # laser removes any rock, but never the gold
            out.append((2.0, (nb, hand, lloc, opened | bit), ("laser", d)))
        elif hand == HAND_BOMB and ((bomb_ok >> nb) & 1):
            # bomb removes soft rock only; leaves gold; bomb consumed
            out.append((2.0, (nb, HAND_EMPTY, lloc, opened | bit), ("bomb", d)))

    if hand == HAND_EMPTY and lloc == cell:
        out.append((1.0, (cell, HAND_LASER, NO_CELL, opened), ("pick_laser", -1)))
    if hand == HAND_EMPTY and supply == cell:
        out.append((1.0, (cell, HAND_BOMB, lloc, opened), ("pick_bomb", -1)))
    if hand == HAND_LASER:
        out.append((1.0, (cell, HAND_EMPTY, cell, opened), ("put_laser", -1)))
    if hand == HAND_EMPTY and gold == cell:
        out.append((1.0, (cell, HAND_GOLD, lloc, opened), ("take_gold", -1)))
    return out


@lru_cache(maxsize=1 << 16)
def _plan(R, C, rock, bomb_ok, robot, hand, lloc, gold, supply):
    """Exact minimum number of actions to hold the gold, capped at H_CAP.
    Returns (cost, actions) or (None, ()) if no plan within the cap."""
    start = (robot, hand, lloc, 0)
    dist = {start: 0.0}
    prev = {}
    heap = [(0.0, start)]
    goal = None
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        if node[1] == HAND_GOLD:
            goal = node
            break
        for cost, nxt, act in _successors(node, R, C, rock, bomb_ok, gold, supply):
            nd = d + cost
            if nd > H_CAP or nd >= dist.get(nxt, np.inf):
                continue
            dist[nxt] = nd
            prev[nxt] = (node, act)
            heapq.heappush(heap, (nd, nxt))
    if goal is None:
        return None, ()
    acts = []
    node = goal
    while node != start:
        node, act = prev[node]
        acts.append(act)
    acts.reverse()
    return dist[goal], tuple(acts)


def revise_state(s):
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = int(np.clip(_as_int(s[0]), 1, GRID))
    C = int(np.clip(_as_int(s[1]), 1, GRID))

    def cell_of(r, c):
        return r * GRID + c if (0 <= r < R and 0 <= c < C) else NO_CELL

    rock = 0
    bomb_ok = 0
    for r in range(R):
        for c in range(C):
            k = r * GRID + c
            hard = s[29 + k] > 0.5
            soft = (s[13 + k] > 0.5) and not hard
            if soft:
                bomb_ok |= 1 << k
            if soft or hard:
                rock |= 1 << k

    rr, rc = _as_int(s[2]), _as_int(s[3])
    robot_ok = 0 <= rr < R and 0 <= rc < C
    robot = cell_of(rr, rc)

    holds_gold = bool(s[6] > 0.5)
    holds_laser = bool(s[9] > 0.5)
    holds_bomb = bool(s[12] > 0.5)

    gold = NO_CELL if holds_gold else cell_of(_as_int(s[4]), _as_int(s[5]))
    gold_exists = gold != NO_CELL
    success = holds_gold
    failure = (not holds_gold) and (not gold_exists)     # gold destroyed

    supply = cell_of(_as_int(s[10]), _as_int(s[11]))
    laser = cell_of(_as_int(s[7]), _as_int(s[8]))
    lloc = NO_CELL if holds_laser else laser
    hand = HAND_LASER if holds_laser else (HAND_BOMB if holds_bomb else HAND_EMPTY)

    gold_buried = gold_exists and bool((bomb_ok >> gold) & 1)
    gold_exposed = gold_exists and not bool((rock >> gold) & 1)

    plan_cost, acts = None, ()
    if gold_exists and robot_ok:
        plan_cost, acts = _plan(R, C, rock, bomb_ok, robot, hand, lloc, gold, supply)

    if success:
        h_norm, plan_found = 0.0, 1.0
    elif failure or plan_cost is None:
        h_norm, plan_found = 1.0, 0.0
    else:
        h_norm, plan_found = min(plan_cost, H_CAP) / H_CAP, 1.0

    max_d = max(R + C - 2, 1)
    if gold_exists:
        gr, gc = divmod(gold, GRID)
        manhattan = abs(rr - gr) + abs(rc - gc)
    else:
        manhattan = 0
    dist_gold = manhattan / max_d if gold_exists else 0.0
    gold_adjacent = float(gold_exists and manhattan == 1)

    kinds = [a[0] for a in acts]
    laser_digs = kinds.count("laser")
    bomb_digs = kinds.count("bomb")
    needs_supply = float("pick_bomb" in kinds)
    needs_laser = float("pick_laser" in kinds)

    next_dir = [0.0, 0.0, 0.0, 0.0]
    first_kind = acts[0][0] if acts else ""
    if first_kind in ("move", "laser", "bomb"):
        next_dir[acts[0][1]] = 1.0
    next_is_dig = float(first_kind in ("laser", "bomb"))
    next_is_tool = float(first_kind in ("pick_laser", "pick_bomb", "put_laser", "take_gold"))

    extra = np.array([
        float(gold_exists),          # 45 gold on map and not held
        float(gold_buried),          # 46 gold cell has soft rock (needs bomb)
        float(gold_exposed),         # 47 gold cell open
        float(failure),              # 48 gold destroyed (terminal, bad)
        float(success),              # 49 gold held (terminal, good)
        float(success or failure),   # 50 episode over
        float(hand == HAND_EMPTY and not success),   # 51 hand empty
        plan_found,                  # 52 a plan within the cap exists
        h_norm,                      # 53 remaining actions / H_CAP
        dist_gold,                   # 54 Manhattan robot->gold / (R+C-2)
        laser_digs / 16.0,           # 55 laser digs on the plan
        bomb_digs / 16.0,            # 56 bomb detonations on the plan
        needs_supply,                # 57 plan must fetch a bomb
        needs_laser,                 # 58 plan must fetch the laser
        next_dir[0],                 # 59 first action moves/digs North
        next_dir[1],                 # 60 South
        next_dir[2],                 # 61 West
        next_dir[3],                 # 62 East
        next_is_dig,                 # 63 first action is a dig
        next_is_tool,                # 64 first action is pick/put/take gold
        gold_adjacent,               # 65 robot adjacent to gold
    ], dtype=np.float64)

    return np.concatenate([base, extra])


def _potential(u):
    if u[49] > 0.5:                                   # gold held: best value
        return 0.0
    if u[48] > 0.5:                                   # gold destroyed: lowest value
        return -STEP_COST * (H_CAP + FAIL_EXTRA)
    return -STEP_COST * u[53] * H_CAP                 # -0.1 * remaining actions


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping F = gamma*Phi(s') - Phi(s).
    Pass the previous step's updated_s (at reset, pass the initial updated_s).
    Without it the function returns 0.0, to avoid a non-invariant bias."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if prev_updated_s is None:
        return 0.0
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _potential(u) - _potential(p))
