import heapq
from functools import lru_cache

import numpy as np

# ----------------------------------------------------------------- constants
GRID = 4               # source rock layout: row-major, 4 columns per row
N_SRC = 45             # updated_s[0:45] = source state, unchanged
STEP_COST = 0.1        # environment cost of every action
GAMMA = 0.99           # must equal the learner's discount factor
H_CAP = 60.0           # cap and normalisation for the remaining-action estimate
FAIL_EXTRA = 10.0      # failure potential sits this many steps below H_CAP
DEAD_PHI = -STEP_COST * (H_CAP + FAIL_EXTRA)   # -7.0, below every live state
MAX_EXPAND = 200000    # node budget per exact search

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))      # N, S, W, E
EMPTY, LASER, BOMB, GOLD = 0, 1, 2, 3          # hand contents; GOLD = goal node
LAB_MOVE, LAB_DIG, LAB_HAND = 0, 4, 8          # first-action labels: 0-3 move, 4-7 dig, 8 hand

# Extra features, appended at updated_s[45:]. Order defines the indices.
_NAMES = (
    "gold_exists",        # gold on map and not held
    "gold_closed",        # gold cell still holds soft rock (needs a bomb)
    "failure",            # gold destroyed (terminal, -11)
    "success",            # gold held (terminal, +11)
    "episode_over",       # success or failure
    "reachable",          # an exact plan to the gold exists within H_CAP
    "H_norm",             # optimal remaining actions / H_CAP (0 on success, 1 if failed or unreachable)
    "gold_dist",          # Manhattan(robot, gold) / (R+C-2)
    "hand_empty",         # empty hand and not successful
    "hand_laser",
    "hand_bomb",
    "gold_adjacent",      # robot is next to the gold
    "laser_on_floor",     # laser lies on the ground
    "laser_dist",         # Manhattan(robot, laser) / (R+C-2), 0 if not on floor
    "supply_dist",        # Manhattan(robot, bomb supply) / (R+C-2)
    "laser_needed",       # no optimal plan avoids the laser
    "flag_move_N", "flag_move_S", "flag_move_W", "flag_move_E",   # first action is optimal
    "flag_dig_N", "flag_dig_S", "flag_dig_W", "flag_dig_E",
    "flag_hand",          # pick / put / take bomb / pick gold
    "soft_frac",          # soft rock cells / (R*C)
    "hard_frac",          # hard rock cells / (R*C)
    "search_exact",       # 1 if every planner search finished within MAX_EXPAND
)
N_EXTRA = len(_NAMES)
N_TOTAL = N_SRC + N_EXTRA
_IDX = {name: N_SRC + i for i, name in enumerate(_NAMES)}
F_SUCC = _IDX["success"]
F_FAIL = _IDX["failure"]
F_REACH = _IDX["reachable"]
F_H = _IDX["H_norm"]
F_EXACT = _IDX["search_exact"]


# ------------------------------------------------------------ exact planner
# Node = (cell, hand, laser_cell, opened). All actions cost 1.
#   cell        robot cell index r*C + c
#   hand        EMPTY / LASER / BOMB / GOLD
#   laser_cell  cell index of a laser lying on the floor, -1 if held or absent
#   opened      bitmask of cells whose rock was removed earlier in the plan
# ctx = (R, C, rock, bomb_ok, gold, supply, allow_laser)
#   rock     bitmask of cells holding any rock
#   bomb_ok  bitmask of soft rock that is not hard rock (the only cells a bomb clears)
#   gold     cell index of the gold (must be >= 0)
#   supply   cell index of the bomb supply, -1 if absent

def _open(idx, rock, opened):
    bit = 1 << idx
    return (not (rock & bit)) or bool(opened & bit)


def _manh(a, b, C):
    ar, ac = divmod(a, C)
    br, bc = divmod(b, C)
    return abs(ar - br) + abs(ac - bc)


def _h(node, ctx):
    """Admissible and consistent lower bound on remaining actions."""
    R, C, rock, bomb_ok, gold, supply, allow_laser = ctx
    cell, hand, lloc, opened = node
    if hand == GOLD:
        return 0
    m = _manh(cell, gold, C)
    if _open(gold, rock, opened):
        # walk to gold, pick it up; drop the laser first if it is held
        return m + 1 + (1 if hand == LASER else 0)
    # buried gold: walk to a neighbour (m - 1), detonate (1), step in (1), pick up (1);
    # plus a bomb fetch if the hand is empty, or drop-laser plus bomb fetch if holding the laser
    return m + 2 + (1 if hand == EMPTY else 0) + (2 if hand == LASER else 0)


def _succ(node, ctx):
    """One-action successors. Returns list of (next_node, label)."""
    R, C, rock, bomb_ok, gold, supply, allow_laser = ctx
    cell, hand, lloc, opened = node
    r, c = divmod(cell, C)
    out = []
    for d, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        nb = nr * C + nc
        bit = 1 << nb
        if _open(nb, rock, opened):
            out.append(((nb, hand, lloc, opened), LAB_MOVE + d))
        elif hand == LASER and allow_laser and nb != gold:
            # fire: removes any rock, never the gold; robot stays put
            out.append(((cell, hand, lloc, opened | bit), LAB_DIG + d))
        elif hand == BOMB and (bomb_ok & bit):
            # detonate: clears soft rock, keeps gold; bomb is consumed; robot stays put
            out.append(((cell, EMPTY, lloc, opened | bit), LAB_DIG + d))
    if hand == EMPTY:
        if allow_laser and lloc == cell:
            out.append(((cell, LASER, -1, opened), LAB_HAND))         # pick up laser
        if cell == supply:
            out.append(((cell, BOMB, lloc, opened), LAB_HAND))        # take a bomb
        if cell == gold and _open(gold, rock, opened):
            out.append(((cell, GOLD, lloc, opened), LAB_HAND))        # pick up gold
    elif hand == LASER:
        out.append(((cell, EMPTY, cell, opened), LAB_HAND))           # put laser down here
    return out


def _cost_to_go(start, ctx, budget):
    """Exact minimum actions from start to holding the gold, bounded by H_CAP.
    Returns (cost or None, exact)."""
    best = {start: 0}
    heap = [(_h(start, ctx), 0, start)]
    expanded = 0
    while heap:
        f, g, node = heapq.heappop(heap)
        if g > best[node]:
            continue
        if node[1] == GOLD:
            return g, True
        if f > H_CAP:                       # f is admissible, so no goal lies within the cap
            return None, True
        expanded += 1
        if expanded > budget:
            return None, False
        for nxt, _ in _succ(node, ctx):
            ng = g + 1
            if ng < best.get(nxt, 1 << 30):
                best[nxt] = ng
                heapq.heappush(heap, (ng + _h(nxt, ctx), ng, nxt))
    return None, True


@lru_cache(maxsize=8192)
def _plan_cost(R, C, rock, bomb_ok, gold, supply, start_cell, hand, lloc, allow_laser):
    ctx = (R, C, rock, bomb_ok, gold, supply, allow_laser)
    return _cost_to_go((start_cell, hand, lloc, 0), ctx, MAX_EXPAND)


@lru_cache(maxsize=8192)
def _first_flags(R, C, rock, bomb_ok, gold, supply, start_cell, hand, lloc, H):
    """flags[label] = 1 if that first action begins some optimal plan of length H.
    Returns (flags tuple of 9, exact)."""
    ctx = (R, C, rock, bomb_ok, gold, supply, True)
    start = (start_cell, hand, lloc, 0)
    flags = [0.0] * 9
    exact = True
    for nxt, label in _succ(start, ctx):
        rest, ok = _cost_to_go(nxt, ctx, MAX_EXPAND)
        exact = exact and ok
        if rest is not None and 1 + rest == H:
            flags[label] = 1.0
    return tuple(flags), exact


# ------------------------------------------------------------- revise_state
def revise_state(s):
    """Return updated_s = 45 source dims + len(_NAMES) task dims."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = min(max(int(round(s[0])), 1), GRID)
    C = min(max(int(round(s[1])), 1), GRID)
    cells = R * C
    max_d = max(R + C - 2, 1)

    def cell_of(r, c):
        return r * C + c if (0 <= r < R and 0 <= c < C) else -1

    rock = 0
    bomb_ok = 0
    n_soft = 0
    n_hard = 0
    for r in range(R):
        for c in range(C):
            k = GRID * r + c                      # source stride is 4
            bit = 1 << (r * C + c)                # planner stride is C
            soft = s[13 + k] > 0.5
            hard = s[29 + k] > 0.5
            if soft or hard:
                rock |= bit
            if soft and not hard:
                bomb_ok |= bit
            n_soft += int(soft)
            n_hard += int(hard)

    robot = cell_of(int(round(s[2])), int(round(s[3])))
    holds_gold = bool(s[6] > 0.5)
    holds_laser = bool(s[9] > 0.5)
    holds_bomb = bool(s[12] > 0.5) and not holds_laser
    gold = -1 if holds_gold else cell_of(int(round(s[4])), int(round(s[5])))
    laser = cell_of(int(round(s[7])), int(round(s[8])))
    supply = cell_of(int(round(s[10])), int(round(s[11])))

    gold_exists = gold >= 0
    success = holds_gold
    failure = (not holds_gold) and (not gold_exists)
    hand = LASER if holds_laser else (BOMB if holds_bomb else EMPTY)
    lloc = -1 if holds_laser else laser
    on_floor = laser >= 0 and not holds_laser
    gold_closed = gold_exists and bool((rock >> gold) & 1)

    H = 0.0
    reachable = 1.0
    flags = (0.0,) * 9
    laser_needed = 0.0
    exact = 1.0

    if success:
        pass
    elif failure or robot < 0:
        H, reachable = H_CAP, 0.0
    else:
        H_raw, ok1 = _plan_cost(R, C, rock, bomb_ok, gold, supply, robot, hand, lloc, True)
        H_nl, ok2 = _plan_cost(R, C, rock, bomb_ok, gold, supply, robot, hand, lloc, False)
        exact = float(ok1 and ok2)
        if H_raw is None:
            H, reachable = H_CAP, 0.0
        else:
            H = min(float(H_raw), H_CAP)
            flags, ok3 = _first_flags(R, C, rock, bomb_ok, gold, supply, robot, hand, lloc, H_raw)
            exact = exact * float(ok3)
            laser_needed = float(H_nl is None or H_nl > H_raw)

    gold_dist = _manh(robot, gold, C) / max_d if (gold_exists and robot >= 0) else 0.0
    laser_dist = _manh(robot, laser, C) / max_d if (on_floor and robot >= 0) else 0.0
    supply_dist = _manh(robot, supply, C) / max_d if (supply >= 0 and robot >= 0) else 0.0

    feats = {
        "gold_exists": float(gold_exists),
        "gold_closed": float(gold_closed),
        "failure": float(failure),
        "success": float(success),
        "episode_over": float(success or failure),
        "reachable": reachable,
        "H_norm": H / H_CAP,
        "gold_dist": gold_dist,
        "hand_empty": float(hand == EMPTY and not success),
        "hand_laser": float(hand == LASER),
        "hand_bomb": float(hand == BOMB),
        "gold_adjacent": float(gold_exists and robot >= 0 and _manh(robot, gold, C) == 1),
        "laser_on_floor": float(on_floor),
        "laser_dist": laser_dist,
        "supply_dist": supply_dist,
        "laser_needed": laser_needed,
        "flag_move_N": flags[0], "flag_move_S": flags[1],
        "flag_move_W": flags[2], "flag_move_E": flags[3],
        "flag_dig_N": flags[4], "flag_dig_S": flags[5],
        "flag_dig_W": flags[6], "flag_dig_E": flags[7],
        "flag_hand": flags[8],
        "soft_frac": n_soft / cells,
        "hard_frac": n_hard / cells,
        "search_exact": exact,
    }
    extra = np.array([feats[name] for name in _NAMES], dtype=np.float64)
    return np.concatenate([base, extra])


# ------------------------------------------------------------ intrinsic_reward
def _phi(u):
    """Potential in reward units: success 0 (best), live -0.1*H, failure/unreachable lowest."""
    if u[F_SUCC] > 0.5:
        return 0.0
    if u[F_FAIL] > 0.5 or u[F_REACH] < 0.5:
        return DEAD_PHI
    return -STEP_COST * H_CAP * u[F_H]


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping F = GAMMA * Phi(s') - Phi(s).

    The harness must pass the previous updated state:
        r = intrinsic_reward(updated_s, prev_updated_s)
    On the first step of an episode pass the reset state as prev_updated_s.
    With prev_updated_s=None this returns 0.0, because a per-state value is not
    policy-invariant. It also returns 0.0 if either state's search exceeded the budget.
    """
    if prev_updated_s is None:
        return 0.0
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    if u[F_EXACT] < 0.5 or p[F_EXACT] < 0.5:
        return 0.0
    return float(GAMMA * _phi(u) - _phi(p))
