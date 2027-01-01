import heapq
from functools import lru_cache

import numpy as np

# ----------------------------------------------------------------- constants
GRID = 4                  # source rock layout: 4x4 block, row-major, stride 4
N_SRC = 45                # updated_s[0:45] = source state, unchanged
N_EXTRA = 25              # updated_s[45:70] = task features
STEP_COST = 0.1           # environment cost of every action
GAMMA = 0.99              # must equal the learner's discount factor
H_CAP = 60.0              # plans longer than this are treated as unreachable
FAIL_MARGIN = 10.0        # failure potential sits this far below H_CAP (in steps)
ALLOW_WASTED_DETONATION = True  # ASSUMPTION: a held bomb may be set off at any adjacent cell

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))          # N, S, W, E
HAND_EMPTY, HAND_LASER, HAND_BOMB, HAND_GOLD = 0, 1, 2, 3
LABEL_MOVE, LABEL_DIG, LABEL_HAND = 0, 4, 8        # first-action labels: move 0-3, dig 4-7, hand 8

# indices of the extra features in updated_s
E_EXISTS, E_GOLD_ROCK, E_FAIL, E_SUCC, E_OVER = 45, 46, 47, 48, 49
E_REACH, E_H, E_GDIST = 50, 51, 52
E_HAND_EMPTY, E_HOLD_LASER, E_HOLD_BOMB, E_ADJ = 53, 54, 55, 56
E_HARD_FRAC, E_SOFT_FRAC, E_LASER_DIST, E_SUPPLY_DIST = 57, 58, 59, 60
E_FIRST_MOVE = 61         # 61..64: first optimal action is move N, S, W, E
E_FIRST_DIG = 65          # 65..68: first optimal action is dig N, S, W, E
E_FIRST_HAND = 69         # 69: first optimal action is pick / put / take bomb / take gold


# ------------------------------------------------------------------ planner
# Every primitive action costs 1: a move, a dig (fire or detonate, no movement),
# or a hand action. Entering a rock cell therefore costs 2 (dig + move).
# Node = (cell, hand, laser_cell, rock)
#   cell        robot cell index r*C + c
#   hand        HAND_EMPTY / HAND_LASER / HAND_BOMB / HAND_GOLD (goal)
#   laser_cell  cell index of a laser lying on the floor, -1 if held or absent
#   rock        bitmask of cells that still contain rock (dug cells are cleared)
# ctx = (R, C, bomb_ok, gold, supply); bomb_ok is the bitmask of soft-only rock.

def _h(node, ctx):
    """Admissible and consistent: Manhattan distance to the gold cell,
    +1 if the gold cell still has rock (one dig is needed), +1 for the pickup."""
    cell, hand, _, rock = node
    if hand == HAND_GOLD:
        return 0
    R, C, _, gold, _ = ctx
    r, c = divmod(cell, C)
    gr, gc = divmod(gold, C)
    h = abs(r - gr) + abs(c - gc) + 1
    if (rock >> gold) & 1:
        h += 1
    return h


def _succ(node, ctx):
    """All single primitive actions from node. Returns list of (next_node, label)."""
    R, C, bomb_ok, gold, supply = ctx
    cell, hand, lloc, rock = node
    r, c = divmod(cell, C)
    out = []

    for d, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        nb = nr * C + nc
        bit = 1 << nb

        # move into an open cell
        if not (rock & bit):
            out.append(((nb, hand, lloc, rock), LABEL_MOVE + d))
        # laser clears any rock except the gold cell (firing at gold destroys it)
        elif hand == HAND_LASER and nb != gold:
            out.append(((cell, hand, lloc, rock & ~bit), LABEL_DIG + d))

        # bomb: clears soft rock (gold included); otherwise a wasted detonation
        if hand == HAND_BOMB:
            if (rock & bit) and (bomb_ok & bit):
                out.append(((cell, HAND_EMPTY, lloc, rock & ~bit), LABEL_DIG + d))
            elif ALLOW_WASTED_DETONATION:
                out.append(((cell, HAND_EMPTY, lloc, rock), LABEL_DIG + d))

    # hand actions
    if hand == HAND_EMPTY:
        if lloc == cell:                                        # pick up laser
            out.append(((cell, HAND_LASER, -1, rock), LABEL_HAND))
        if cell == supply:                                      # take a bomb
            out.append(((cell, HAND_BOMB, lloc, rock), LABEL_HAND))
        if cell == gold and not (rock & (1 << cell)):           # pick up gold: goal
            out.append(((cell, HAND_GOLD, lloc, rock), LABEL_HAND))
    elif hand == HAND_LASER:                                    # put laser down here
        out.append(((cell, HAND_EMPTY, cell, rock), LABEL_HAND))
    return out


def _cost_to_go(start, ctx, bound):
    """Exact minimum number of actions from start to holding the gold (A*).
    Returns None if the cost exceeds bound or the gold is unreachable."""
    g = {start: 0}
    heap = [(_h(start, ctx), 0, start)]
    while heap:
        f, gn, node = heapq.heappop(heap)
        if gn > g[node]:
            continue
        if f > bound:
            return None
        if node[1] == HAND_GOLD:
            return gn
        for nxt, _ in _succ(node, ctx):
            ng = gn + 1
            if ng < g.get(nxt, float("inf")):
                hn = _h(nxt, ctx)
                if ng + hn <= bound:
                    g[nxt] = ng
                    heapq.heappush(heap, (ng + hn, ng, nxt))
    return None


@lru_cache(maxsize=1 << 15)
def _plan(R, C, rock, bomb_ok, gold, supply, robot, hand, laser):
    """Returns (H, flags). H is the exact remaining actions (None if unreachable).
    flags[label] = 1 if that first action begins some optimal plan."""
    ctx = (R, C, bomb_ok, gold, supply)
    start = (robot, hand, laser, rock)
    H = _cost_to_go(start, ctx, H_CAP)
    flags = [0.0] * 9
    if H is None:
        return None, tuple(flags)
    for nxt, label in _succ(start, ctx):
        # Optimal first action iff 1 + cost_to_go(nxt) == H.
        # Consistency means cost_to_go(nxt) >= H - 1, so a bound of H - 1 is exact.
        if 1 + _h(nxt, ctx) > H:
            continue
        if _cost_to_go(nxt, ctx, H - 1) is not None:
            flags[label] = 1.0
    return float(H), tuple(flags)


# -------------------------------------------------------------- revise_state
def revise_state(s):
    """Return updated_s = 45 source dims + 25 task dims (length 70)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = int(np.clip(np.rint(s[0]), 1, GRID))
    C = int(np.clip(np.rint(s[1]), 1, GRID))
    cells = R * C

    def flat(r, c):
        return r * C + c if (0 <= r < R and 0 <= c < C) else -1

    rock, bomb_ok, n_soft, n_hard = 0, 0, 0, 0
    for r in range(R):
        for c in range(C):
            k = GRID * r + c
            bit = 1 << (r * C + c)
            if s[29 + k] > 0.5:                 # hard rock: laser only
                rock |= bit
                n_hard += 1
            elif s[13 + k] > 0.5:               # soft rock: laser or bomb
                rock |= bit
                bomb_ok |= bit
                n_soft += 1

    rr = int(np.clip(np.rint(s[2]), 0, R - 1))
    rc = int(np.clip(np.rint(s[3]), 0, C - 1))
    robot = rr * C + rc

    holds_gold = s[6] > 0.5
    holds_laser = s[9] > 0.5
    holds_bomb = s[12] > 0.5
    hand = HAND_LASER if holds_laser else (HAND_BOMB if holds_bomb else HAND_EMPTY)

    gold = flat(int(np.rint(s[4])), int(np.rint(s[5])))
    supply = flat(int(np.rint(s[10])), int(np.rint(s[11])))
    laser = -1 if holds_laser else flat(int(np.rint(s[7])), int(np.rint(s[8])))

    success = holds_gold
    gold_exists = (not holds_gold) and gold >= 0
    failure = (not holds_gold) and gold < 0          # gold destroyed
    gold_rock = bool(gold_exists and (rock >> gold) & 1)

    max_d = max(R + C - 2, 1)
    if gold_exists:
        gr, gc = divmod(gold, C)
        manh = abs(rr - gr) + abs(rc - gc)
    else:
        manh = 0

    H, reach, flags = 0.0, 1.0, (0.0,) * 9
    if success:
        H = 0.0
    elif failure:
        H, reach = 1.0 * H_CAP, 0.0
    elif gold_exists:
        plan_H, flags = _plan(R, C, rock, bomb_ok, gold, supply, robot, hand, laser)
        if plan_H is None:
            H, reach, flags = H_CAP, 0.0, (0.0,) * 9
        else:
            H = plan_H

    if laser >= 0 and not holds_laser:
        lr, lc = divmod(laser, C)
        laser_dist = (abs(rr - lr) + abs(rc - lc)) / max_d
    else:
        laser_dist = 0.0

    if supply >= 0 and not holds_bomb:
        sr, sc = divmod(supply, C)
        supply_dist = (abs(rr - sr) + abs(rc - sc)) / max_d
    else:
        supply_dist = 0.0

    extra = np.array([
        float(gold_exists),                                   # 45
        float(gold_rock),                                     # 46
        float(failure),                                       # 47
        float(success),                                       # 48
        float(success or failure),                            # 49
        reach,                                                # 50
        H / H_CAP,                                            # 51 remaining actions / cap
        manh / max_d,                                         # 52
        float(hand == HAND_EMPTY and not holds_gold),         # 53
        float(holds_laser),                                   # 54
        float(holds_bomb),                                    # 55
        float(gold_exists and manh == 1),                     # 56
        n_hard / cells,                                       # 57
        n_soft / cells,                                       # 58
        laser_dist,                                           # 59
        supply_dist,                                          # 60
        *flags[0:4],                                          # 61-64 first move N,S,W,E
        *flags[4:8],                                          # 65-68 first dig N,S,W,E
        flags[8],                                             # 69 first hand action
    ], dtype=np.float64)
    assert extra.shape[0] == N_EXTRA
    return np.concatenate([base, extra])


# ------------------------------------------------------------ intrinsic_reward
def _phi(u):
    """Potential in reward units.
    Success = 0 (best). Live = -STEP_COST * H (H in steps).
    Failure or unreachable = -STEP_COST * (H_CAP + FAIL_MARGIN), below every live state."""
    if u[E_SUCC] > 0.5:
        return 0.0
    if u[E_FAIL] > 0.5 or u[E_REACH] < 0.5:
        return -STEP_COST * (H_CAP + FAIL_MARGIN)
    return -STEP_COST * u[E_H] * H_CAP


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping F = GAMMA * Phi(s') - Phi(s).

    Call every step as r = intrinsic_reward(updated_s, prev_updated_s), then set
    prev_updated_s = updated_s. At episode reset, set prev_updated_s to the
    updated initial state. Without prev_updated_s it returns 0.0, because a
    per-state value is not policy-invariant.
    """
    if prev_updated_s is None:
        return 0.0
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _phi(u) - _phi(p))
