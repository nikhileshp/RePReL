import heapq
import itertools
import math
from functools import lru_cache

import numpy as np

# ----------------------------------------------------------------- constants
N_SRC = 45              # updated_s[0:45] = source state, unchanged
GRID = 4                # source rock layout: row-major, 4 columns wide
                        #   soft rock at s[13 + 4r + c], hard rock at s[29 + 4r + c]
N_EXTRA = 26            # updated_s[45:71] = task features
STEP_COST = 0.1         # environment cost of one action
GAMMA = 0.99            # must equal the learner's discount factor
H_CAP = 60.0            # normalisation for the remaining-action estimate
FAIL_EXTRA = 10.0       # failure potential sits this many steps below H_CAP
MAX_EXPAND = 200000     # node budget for one exact search

# hand contents; GOAL is the terminal node "gold held"
EMPTY, LASER, BOMB, GOAL = 0, 1, 2, 3
# action labels used for the first-step flags
#   0..3 move N,S,W,E      4..7 fire/detonate N,S,W,E      8 pick/put/take bomb/take gold
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# updated_s feature layout (index : meaning)
#   45 gold exists (on map, not held)     46 gold cell still rock
#   47 failure (gold destroyed)           48 success (gold held)
#   49 episode over                       50 plan found exactly
#   51 remaining actions / H_CAP          52 planner exact (1) or lower bound (0)
#   53 Manhattan(robot, gold)/(R+C-2)     54 hand empty
#   55 holds laser                        56 holds bomb
#   57 dist to loose laser / (R+C-2)      58 dist to bomb supply / (R+C-2)
#   59 soft rock fraction                 60 hard rock fraction
#   61-64 optimal first move N,S,W,E      65-68 optimal first fire/detonate N,S,W,E
#   69 optimal first tool action          70 gold adjacent to robot


# ------------------------------------------------------------------ planner
# Search node: (pos, hand, lloc, rock)
#   pos   : robot cell id r*C + c
#   hand  : EMPTY / LASER / BOMB / GOAL
#   lloc  : cell id of a laser lying on the floor, -1 if held or absent
#   rock  : bitmask of cells that still hold rock (dug cells are cleared for good)
# Context: ctx = (R, C, gold, supply, soft)
#   soft  : bitmask of cells with soft rock only (bomb-clearable)
# Every action costs exactly 1: move, fire, detonate, pick, put, take bomb, take gold.

def _succ(node, ctx):
    R, C, gold, supply, soft = ctx
    pos, hand, lloc, rock = node
    r, c = divmod(pos, C)
    out = []
    for d, (dr, dc) in enumerate(_DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        nb = nr * C + nc
        bit = 1 << nb
        if not (rock & bit):                                   # open cell: walk
            out.append(((nb, hand, lloc, rock), d))
        elif hand == LASER and nb != gold:                     # fire: clears any rock, never the gold
            out.append(((pos, hand, lloc, rock & ~bit), 4 + d))
        elif hand == BOMB and (soft & bit):                    # detonate: soft rock only, bomb consumed
            out.append(((pos, EMPTY, lloc, rock & ~bit), 4 + d))

    if hand == EMPTY:
        if lloc == pos:                                        # pick up laser
            out.append(((pos, LASER, -1, rock), 8))
        if pos == supply:                                      # take bomb
            out.append(((pos, BOMB, lloc, rock), 8))
        if pos == gold and not ((rock >> pos) & 1):            # take gold (cell must be open)
            out.append(((pos, GOAL, lloc, rock), 8))
    elif hand == LASER:                                        # put laser down here
        out.append(((pos, EMPTY, pos, rock), 8))
    return out


def _h(node, ctx):
    """Admissible and consistent lower bound on remaining actions."""
    R, C, gold, supply, soft = ctx
    pos, hand, lloc, rock = node
    if hand == GOAL:
        return 0
    pr, pc = divmod(pos, C)
    gr, gc = divmod(gold, C)
    manh = abs(pr - gr) + abs(pc - gc)
    laser_put = 1 if hand == LASER else 0       # hand must be emptied first
    if (rock >> gold) & 1:                      # gold still rock: needs a bomb
        if hand == BOMB:
            return manh + 2                     # walk to neighbour, detonate, step in, take
        if supply < 0:
            return math.inf                     # no bomb can ever be obtained
        sr, sc = divmod(supply, C)
        ms = abs(pr - sr) + abs(pc - sc)        # walk to supply
        mg = abs(sr - gr) + abs(sc - gc)        # supply to gold
        # take bomb (1) + walk to neighbour (mg-1) + detonate + step in + take (3)
        return ms + mg + 3 + laser_put
    return manh + 1 + laser_put                 # open gold: walk, then take


def _astar(start, ctx, max_expand):
    """Exact min actions from start to holding the gold.
    Returns (cost, True) with cost None if the gold is provably unreachable,
    or (None, False) if the node budget ran out."""
    g = {start: 0}
    tie = itertools.count()
    heap = [(_h(start, ctx), 0, next(tie), start)]
    closed = set()
    expanded = 0
    while heap:
        _, gv, _, node = heapq.heappop(heap)
        if node in closed or gv != g[node]:
            continue
        if node[1] == GOAL:
            return gv, True
        closed.add(node)
        expanded += 1
        if expanded > max_expand:
            return None, False
        for nxt, _ in _succ(node, ctx):
            ng = gv + 1
            if ng < g.get(nxt, math.inf):
                g[nxt] = ng
                heapq.heappush(heap, (ng + _h(nxt, ctx), ng, next(tie), nxt))
    return None, True


@lru_cache(maxsize=1 << 16)
def _plan(R, C, gold, supply, soft, start):
    """Returns (H, exact, flags).
    H      : exact remaining actions, math.inf if provably unreachable,
             or an admissible lower bound if exact is False.
    exact  : False if the node budget ran out somewhere.
    flags  : 9 values, 1.0 for each first action that begins some optimal plan."""
    ctx = (R, C, gold, supply, soft)
    d0, ok = _astar(start, ctx, MAX_EXPAND)
    if not ok:
        return float(_h(start, ctx)), False, (0.0,) * 9
    if d0 is None:
        return math.inf, True, (0.0,) * 9

    exact = True
    flags = [0.0] * 9
    for nxt, label in _succ(start, ctx):
        d, ok2 = _astar(nxt, ctx, MAX_EXPAND)
        if not ok2:
            exact = False
            continue
        if d is not None and d + 1 == d0:      # this action keeps an optimal plan
            flags[label] = 1.0
    return float(d0), exact, tuple(flags)


# -------------------------------------------------------------- revise_state
def revise_state(s):
    """Return updated_s = 45 source dims + 26 task dims (length 71)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = int(np.clip(np.rint(s[0]), 1, GRID))
    C = int(np.clip(np.rint(s[1]), 1, GRID))

    def cell(r, c):
        return r * C + c if (0 <= r < R and 0 <= c < C) else -1

    rr = int(np.clip(np.rint(s[2]), 0, R - 1))
    rc = int(np.clip(np.rint(s[3]), 0, C - 1))
    gr, gc = int(np.rint(s[4])), int(np.rint(s[5]))
    lr, lc = int(np.rint(s[7])), int(np.rint(s[8]))
    br, bc = int(np.rint(s[10])), int(np.rint(s[11]))

    soft = hard = 0
    for r in range(R):
        for c in range(C):
            k = GRID * r + c
            bit = 1 << (r * C + c)
            if s[29 + k] > 0.5:
                hard |= bit
            elif s[13 + k] > 0.5:
                soft |= bit
    rock = soft | hard

    holds_gold = bool(s[6] > 0.5)
    holds_laser = bool(s[9] > 0.5)
    holds_bomb = bool(s[12] > 0.5) and not holds_laser

    robot = cell(rr, rc)
    gold = cell(gr, gc)
    gold_exists = (not holds_gold) and gold >= 0
    success = holds_gold
    failed = (not holds_gold) and gold < 0          # gold destroyed (coords off-map)
    supply = cell(br, bc)
    laser_cell = cell(lr, lc)
    hand = LASER if holds_laser else (BOMB if holds_bomb else EMPTY)
    lloc = -1 if holds_laser else laser_cell
    gold_closed = gold_exists and bool((rock >> gold) & 1)
    manh_gold = abs(rr - gr) + abs(rc - gc) if gold_exists else 0

    H_raw, exact, flags = math.inf, True, (0.0,) * 9
    if success:
        H_raw = 0.0
    elif gold_exists:
        H_raw, exact, flags = _plan(R, C, gold, supply, soft,
                                    (robot, hand, lloc, rock))

    reachable = 1.0 if (success or (gold_exists and exact and math.isfinite(H_raw))) else 0.0
    H_norm = 0.0 if success else min(H_raw, H_CAP) / H_CAP

    max_d = max(R + C - 2, 1)
    gdist = manh_gold / max_d if gold_exists else 0.0
    laser_dist = (abs(rr - lr) + abs(rc - lc)) / max_d \
        if (not holds_laser and laser_cell >= 0) else 0.0
    supply_dist = (abs(rr - br) + abs(rc - bc)) / max_d \
        if (not holds_bomb and supply >= 0) else 0.0
    hand_empty = float(hand == EMPTY and not success)

    extra = np.array([
        float(gold_exists),                     # 45
        float(gold_closed),                     # 46
        float(failed),                          # 47
        float(success),                         # 48
        float(success or failed),               # 49
        reachable,                              # 50
        H_norm,                                 # 51
        1.0 if exact else 0.0,                  # 52
        gdist,                                  # 53
        hand_empty,                             # 54
        float(holds_laser),                     # 55
        float(holds_bomb),                      # 56
        laser_dist,                             # 57
        supply_dist,                            # 58
        bin(soft).count("1") / float(R * C),    # 59
        bin(hard).count("1") / float(R * C),    # 60
        *flags[0:4],                            # 61-64 move N,S,W,E
        *flags[4:8],                            # 65-68 fire/detonate N,S,W,E
        flags[8],                               # 69 tool action
        float(gold_exists and manh_gold == 1),  # 70
    ], dtype=np.float64)

    assert extra.shape[0] == N_EXTRA
    return np.concatenate([base, extra])


# ------------------------------------------------------------- intrinsic_reward
def _phi(u):
    """Potential in reward units: success 0, live -STEP_COST*H, failure below every live state."""
    if u[48] > 0.5:
        return 0.0
    if u[47] > 0.5:
        return -STEP_COST * (H_CAP + FAIL_EXTRA)
    return -STEP_COST * u[51] * H_CAP


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping F = GAMMA * Phi(s') - Phi(s).

    Call as r = intrinsic_reward(updated_s, prev_updated_s) on every transition.
    At episode reset, pass the reset state's updated_s as prev_updated_s on the first step.
    With prev_updated_s=None this returns 0.0: a per-state value is not policy-invariant."""
    if prev_updated_s is None:
        return 0.0
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _phi(u) - _phi(p))
