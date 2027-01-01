import heapq
from functools import lru_cache

import numpy as np

# ----------------------------------------------------------------- constants
GRID = 4                     # source rock layout: 4x4 block, row-major, stride 4
N_SRC = 45                   # updated_s[0:45] = source state, unchanged
N_EXTRA = 27                 # updated_s[45:72] = task features
N_TOTAL = N_SRC + N_EXTRA    # 72
STEP_COST = 0.1              # environment cost per action
GAMMA = 0.99                 # must equal the learner's discount factor
H_NORM = 80.0                # planner cap; also the normalisation of remaining actions
UNREACH_MARGIN = 10.0        # live but unreachable: below every reachable state
FAIL_MARGIN = 20.0           # gold destroyed: below every live state

EMPTY, LASER, BOMB, GOT = 0, 1, 2, 3       # hand contents; GOT = goal node
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # N, S, W, E
LAB_MOVE, LAB_DIG, LAB_HAND = 0, 4, 8      # first-action labels 0..8

# absolute indices of the extra features in updated_s
F_EXISTS, F_GOLD_ROCK, F_FAIL, F_SUCC, F_OVER = 45, 46, 47, 48, 49
F_REACH, F_HNORM, F_GDIST = 50, 51, 52
F_HAND_EMPTY, F_HOLD_LASER, F_HOLD_BOMB, F_ADJ = 53, 54, 55, 56
F_LASER_REQ, F_BOMB_REQ, F_LASER_DIST, F_SUPPLY_DIST = 57, 58, 59, 60
F_SOFT, F_HARD = 61, 62
F_FLAG0 = 63                 # 63..70: first move/dig N,S,W,E (flags 0..7)
F_FLAG_HAND = 71             # first action is pick / put / take bomb / take gold


# ------------------------------------------------------------------ planner
# Search node: (cell, hand, laser_cell, rock)
#   cell       robot cell index r*C + c
#   hand       EMPTY / LASER / BOMB / GOT
#   laser_cell cell index of a laser lying on the floor, -1 if held or absent
#   rock       bitmask of cells that still hold rock (a dig clears its bit)
# Every action costs 1 step, so the search is an exact shortest-path problem.

def _h(node, gold, C):
    """Admissible and consistent: each move changes Manhattan distance by 1,
    and taking the gold costs one step."""
    cell, hand = node[0], node[1]
    if hand == GOT:
        return 0.0
    gr, gc = divmod(gold, C)
    r, c = divmod(cell, C)
    return float(abs(r - gr) + abs(c - gc) + 1)


def _succ(node, ctx):
    """All single-step actions from node. Returns list of (next_node, label)."""
    C, gold, supply, soft_only, laser_ok, nbrs = ctx
    cell, hand, lloc, rock = node
    out = []

    # moves and digs toward the four neighbours
    for d, nb in nbrs[cell]:
        bit = 1 << nb
        if not (rock & bit):
            out.append(((nb, hand, lloc, rock), LAB_MOVE + d))              # walk
        elif hand == LASER and laser_ok and nb != gold:
            # laser removes any rock, but destroys gold if aimed at it
            out.append(((cell, hand, lloc, rock & ~bit), LAB_DIG + d))      # fire
        elif hand == BOMB and (soft_only & bit):
            # bomb removes soft rock only, leaves gold, and is consumed
            out.append(((cell, EMPTY, lloc, rock & ~bit), LAB_DIG + d))     # detonate

    # hand actions on the current cell
    if hand == EMPTY:
        if laser_ok and lloc == cell:
            out.append(((cell, LASER, -1, rock), LAB_HAND))                 # pick up laser
        if cell == supply:
            out.append(((cell, BOMB, lloc, rock), LAB_HAND))                # take bomb
        if cell == gold and not ((rock >> gold) & 1):
            out.append(((cell, GOT, lloc, rock), LAB_HAND))                 # take gold
    if hand == LASER:
        out.append(((cell, EMPTY, cell, rock), LAB_HAND))                   # put laser down
    return out


def _cost_to_go(start, ctx):
    """Exact minimum number of actions from start to holding the gold (A*).
    Returns None if the gold is unreachable or the cost exceeds H_NORM."""
    C, gold = ctx[0], ctx[1]
    best = {start: 0.0}
    heap = [(_h(start, gold, C), 0.0, start)]
    while heap:
        f, g, node = heapq.heappop(heap)
        if g > best[node]:
            continue                       # stale heap entry
        if node[1] == GOT:
            return g
        if f > H_NORM:                     # min f already over the cap
            return None
        for nxt, _ in _succ(node, ctx):
            ng = g + 1.0
            if ng < best.get(nxt, float("inf")):
                best[nxt] = ng
                heapq.heappush(heap, (ng + _h(nxt, gold, C), ng, nxt))
    return None


@lru_cache(maxsize=1 << 16)
def _plan(R, C, rock, soft_only, gold, supply, robot, hand, laser_cell, laser_ok):
    """Returns (H, flags). H is the exact remaining action count, or None.
    flags[k] = 1 if first-action label k begins some optimal plan."""
    nbrs = []
    for p in range(R * C):
        r, c = divmod(p, C)
        nbrs.append(tuple((d, (r + dr) * C + (c + dc))
                          for d, (dr, dc) in enumerate(DIRS)
                          if 0 <= r + dr < R and 0 <= c + dc < C))
    ctx = (C, gold, supply, soft_only, laser_ok, nbrs)
    start = (robot, hand, laser_cell, rock)

    H = _cost_to_go(start, ctx)
    flags = [0.0] * 9
    if H is None:
        return None, tuple(flags)
    # An action is optimal iff 1 + cost_to_go(next) == H.
    for nxt, label in _succ(start, ctx):
        rest = _cost_to_go(nxt, ctx)
        if rest is not None and abs(1.0 + rest - H) < 1e-9:
            flags[label] = 1.0
    return H, tuple(flags)


# -------------------------------------------------------------- revise_state
def revise_state(s):
    """Return updated_s = 45 source dims + 27 task dims (length 72)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = int(np.clip(np.rint(s[0]), 1, GRID))
    C = int(np.clip(np.rint(s[1]), 1, GRID))
    n_cells = R * C
    max_d = max(R + C - 2, 1)

    def cell_of(r, c):
        return r * C + c if (0 <= r < R and 0 <= c < C) else -1

    # rock bitmasks, cell index = r*C + c; source rock is indexed with stride GRID
    rock, soft_only = 0, 0
    n_soft = n_hard = 0
    for r in range(R):
        for c in range(C):
            k = GRID * r + c
            soft = s[13 + k] > 0.5
            hard = s[29 + k] > 0.5
            bit = 1 << (r * C + c)
            if soft or hard:
                rock |= bit
            if soft and not hard:
                soft_only |= bit
            n_soft += int(soft)
            n_hard += int(hard)

    rr, rc = int(np.rint(s[2])), int(np.rint(s[3]))
    robot = cell_of(rr, rc)
    holds_gold = bool(s[6] > 0.5)
    holds_laser = bool(s[9] > 0.5)
    holds_bomb = bool(s[12] > 0.5) and not holds_laser

    gold = -1 if holds_gold else cell_of(int(np.rint(s[4])), int(np.rint(s[5])))
    gold_exists = gold >= 0
    success = holds_gold
    failure = (not holds_gold) and gold < 0          # gold destroyed
    supply = cell_of(int(np.rint(s[10])), int(np.rint(s[11])))
    laser_floor = -1 if holds_laser else cell_of(int(np.rint(s[7])), int(np.rint(s[8])))
    hand = LASER if holds_laser else (BOMB if holds_bomb else EMPTY)

    # planner
    plan_H, flags, laser_req = None, (0.0,) * 9, 0.0
    if success:
        plan_H = 0.0
    elif (not failure) and robot >= 0 and gold_exists:
        plan_H, flags = _plan(R, C, rock, soft_only, gold, supply,
                              robot, hand, laser_floor, True)
        if plan_H is not None:
            # Is any plan still possible without laser fire or laser pickup?
            nolaser_H, _ = _plan(R, C, rock, soft_only, gold, supply,
                                 robot, hand, laser_floor, False)
            laser_req = 1.0 if (nolaser_H is None or nolaser_H > plan_H + 1e-9) else 0.0

    reachable = 1.0 if plan_H is not None else 0.0
    H_norm = 1.0 if plan_H is None else min(plan_H, H_NORM) / H_NORM

    # geometry (all continuous, in [0, 1])
    if gold_exists:
        gr, gc = divmod(gold, C)
        manh = abs(rr - gr) + abs(rc - gc)
    else:
        manh = 0
    gold_dist = manh / max_d if gold_exists else 0.0
    gold_rock = float(gold_exists and bool((rock >> gold) & 1))

    laser_dist = 0.0
    if laser_floor >= 0:
        lr, lc = divmod(laser_floor, C)
        laser_dist = (abs(rr - lr) + abs(rc - lc)) / max_d

    supply_dist = 0.0
    if supply >= 0 and not holds_bomb:
        sr, sc = divmod(supply, C)
        supply_dist = (abs(rr - sr) + abs(rc - sc)) / max_d

    extra = np.array([
        float(gold_exists),                                   # 45
        gold_rock,                                            # 46 gold cell still rock
        float(failure),                                       # 47 gold destroyed
        float(success),                                       # 48 gold held
        float(success or failure),                            # 49 episode over
        reachable,                                            # 50 plan exists
        H_norm,                                               # 51 remaining actions / H_NORM
        gold_dist,                                            # 52 Manhattan robot->gold
        float(hand == EMPTY and not success),                 # 53 hand empty
        float(holds_laser),                                   # 54
        float(holds_bomb),                                    # 55
        float(gold_exists and manh == 1),                     # 56 adjacent to gold
        laser_req,                                            # 57 optimal plan needs laser
        float(gold_exists and gold_rock and not holds_bomb),  # 58 bomb needed for gold
        laser_dist,                                           # 59
        supply_dist,                                          # 60
        n_soft / n_cells,                                     # 61
        n_hard / n_cells,                                     # 62
        *flags[0:8],                                          # 63..70 move/dig N,S,W,E
        flags[8],                                             # 71 hand action
    ], dtype=np.float64)
    assert extra.shape[0] == N_EXTRA
    return np.concatenate([base, extra])


# ------------------------------------------------------------ intrinsic_reward
def _phi(u):
    """Potential in reward units, ordered: success > reachable live states
    (-0.1*H, with H in [0, H_NORM]) > unreachable > gold destroyed."""
    if u[F_SUCC] > 0.5:
        return 0.0
    if u[F_FAIL] > 0.5:
        return -STEP_COST * (H_NORM + FAIL_MARGIN)
    if u[F_REACH] < 0.5:
        return -STEP_COST * (H_NORM + UNREACH_MARGIN)
    return -STEP_COST * u[F_HNORM] * H_NORM


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping: r = GAMMA * Phi(s') - Phi(s).

    The harness must pass the previous updated state, and the reset state on
    the first call. With prev_updated_s=None this returns 0.0. A per-state
    value (no previous state) is not policy-invariant and was harmful in
    earlier iterations.
    """
    if prev_updated_s is None:
        return 0.0
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _phi(u) - _phi(p))
