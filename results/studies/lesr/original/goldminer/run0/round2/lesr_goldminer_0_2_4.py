import heapq
import itertools
from functools import lru_cache

import numpy as np

# ----------------------------------------------------------------- constants
GRID = 4                  # source rock layout: 4x4 block, row-major, stride 4
N_SRC = 45                # updated_s[0:45] = source state, unchanged
N_EXTRA = 31              # updated_s[45:76] = task features
N_LABELS = 13             # first-action flags (see index table below)
STEP_COST = 0.1           # environment cost per action
GAMMA = 0.99              # MUST equal the learner's discount factor
H_CAP = 60.0              # cap and normalisation for remaining actions
UNREACH_EXTRA = 5.0       # live but unreachable: H_CAP + 5 steps below zero
FAIL_EXTRA = 10.0         # gold destroyed: H_CAP + 10 steps below zero (lowest)
MAX_EXPAND = 300000       # node budget per exact search (should never bind on 4x4)
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E

EMPTY, LASER, BOMB, GOLD = 0, 1, 2, 3       # hand contents; GOLD = goal node
LAB_MOVE, LAB_LASER, LAB_BOMB, LAB_HAND = 0, 4, 8, 12  # first-action label bases

# updated_s index map for the extra features
I_GOLD_EXISTS = 45   # gold on map and not held
I_GOLD_BURIED = 46   # gold cell still soft rock (needs a bomb)
I_FAILURE = 47       # gold destroyed (terminal, worst)
I_SUCCESS = 48       # gold held (terminal, best)
I_OVER = 49          # success or failure
I_REACHABLE = 50     # exact plan exists within H_CAP
I_H = 51             # remaining actions / H_CAP (1.0 if no plan)
I_GOLD_DIST = 52     # Manhattan(robot, gold) / (R+C-2)
I_HAND_EMPTY = 53
I_HOLDS_LASER = 54
I_HOLDS_BOMB = 55
I_ADJACENT = 56      # robot next to gold
I_NEEDS_LASER = 57   # optimal plan needs the laser (no-laser plan is worse or impossible)
I_LASER_DIST = 58    # Manhattan(robot, laser) / (R+C-2), 0 if held or absent
I_SUPPLY_DIST = 59   # Manhattan(robot, bomb supply) / (R+C-2), 0 if holding a bomb
I_SOFT_LEFT = 60     # remaining soft rock cells / 16
I_HARD_LEFT = 61     # remaining hard rock cells / 16
I_EXACT = 62         # 1 if the planner searched exhaustively (budget not hit)
I_FLAG0 = 63         # 63-66 move N,S,W,E | 67-70 laser fire N,S,W,E
                     # 71-74 bomb detonate N,S,W,E | 75 pick/put/take/pick-gold


# ----------------------------------------------------------------- planner
# Node  = (cell, hand, laser_cell, opened)
#   cell        robot cell index r*C + c
#   hand        EMPTY / LASER / BOMB / GOLD (GOLD = goal, gold held)
#   laser_cell  cell index of a loose laser on the floor, -1 if held or absent
#   opened      bitmask of cells whose rock was removed earlier in this plan
# Env   = (R, C, rock, bomb_ok, gold_cell, supply_cell, allow_laser)
#   rock     bitmask of initial rock cells (soft or hard)
#   bomb_ok  bitmask of soft-only cells (bomb can clear these; hard rock excluded)
#   gold_cell, supply_cell: cell index, -1 if absent
# Every action costs 1: move, fire, detonate, pick up/put down, take gold.

def _successors(node, env):
    R, C, rock, bomb_ok, gold, supply, allow_laser = env
    cell, hand, lloc, opened = node
    r, c = divmod(cell, C)
    rock_now = rock & ~opened
    out = []

    for d, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        nb = nr * C + nc
        bit = 1 << nb
        if not (rock_now & bit):                                   # open: walk in
            out.append(((nb, hand, lloc, opened), LAB_MOVE + d))
        elif hand == LASER and allow_laser and nb != gold:         # fire: laser never hits gold
            out.append(((cell, hand, lloc, opened | bit), LAB_LASER + d))
        elif hand == BOMB and (bomb_ok & bit):                     # detonate: bomb consumed
            out.append(((cell, EMPTY, lloc, opened | bit), LAB_BOMB + d))

    if hand == EMPTY:
        if lloc == cell:
            out.append(((cell, LASER, -1, opened), LAB_HAND))      # pick up laser
        if cell == supply:
            out.append(((cell, BOMB, lloc, opened), LAB_HAND))     # take a bomb
        if cell == gold and not (rock_now & (1 << cell)):
            out.append(((cell, GOLD, lloc, opened), LAB_HAND))     # pick up gold: goal
    elif hand == LASER:
        out.append(((cell, EMPTY, cell, opened), LAB_HAND))        # put laser down here
    return out


def _h(node, env):
    """Admissible, consistent lower bound on remaining actions."""
    if node[1] == GOLD:
        return 0.0
    R, C, rock, _, gold, _, _ = env
    r, c = divmod(node[0], C)
    gr, gc = divmod(gold, C)
    m = abs(r - gr) + abs(c - gc)
    gold_rock = ((rock & ~node[3]) >> gold) & 1
    return float(m + (2 if gold_rock else 1))


def _cost_to_go(start, env):
    """Exact min number of actions from start to holding the gold.
    Returns (cost, exact). cost is None if unreachable within H_CAP.
    exact is False only if the node budget was hit."""
    tie = itertools.count()
    best = {start: 0.0}
    heap = [(_h(start, env), 0.0, next(tie), start)]
    expanded = 0
    while heap:
        _, g, _, node = heapq.heappop(heap)
        if g > best[node]:
            continue
        if node[1] == GOLD:
            return g, True
        expanded += 1
        if expanded > MAX_EXPAND:
            return None, False
        ng = g + 1.0
        for nxt, _label in _successors(node, env):
            if ng < best.get(nxt, np.inf):
                f = ng + _h(nxt, env)
                if f > H_CAP:                 # prune: cannot beat the cap
                    continue
                best[nxt] = ng
                heapq.heappush(heap, (f, ng, next(tie), nxt))
    return None, True


@lru_cache(maxsize=1 << 15)
def _plan(env, start):
    """Returns (H, flags, H_no_laser, exact).
    H is None if unreachable within H_CAP.
    flags: tuple of N_LABELS floats, 1 if that first action starts an optimal plan.
    H_no_laser: optimal cost if the laser may not be used (None if impossible)."""
    H, exact = _cost_to_go(start, env)
    flags = [0.0] * N_LABELS
    if H is not None:
        for nxt, label in _successors(start, env):
            if nxt[1] == GOLD:
                rest, ok = 0.0, True
            else:
                rest, ok = _cost_to_go(nxt, env)
            exact = exact and ok
            if rest is not None and abs(1.0 + rest - H) < 1e-9:
                flags[label] = 1.0
    env_nl = env[:-1] + (False,)
    H_nl, _ = _cost_to_go(start, env_nl)
    return H, tuple(flags), H_nl, exact


# ----------------------------------------------------------------- revise_state
def revise_state(s):
    """Return updated_s = 45 source dims + 31 task dims (length 76)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = int(np.clip(np.rint(s[0]), 1, GRID))
    C = int(np.clip(np.rint(s[1]), 1, GRID))
    cells = R * C

    def cell_of(r, c):
        r, c = int(np.rint(r)), int(np.rint(c))
        return r * C + c if (0 <= r < R and 0 <= c < C) else -1

    rock, bomb_ok = 0, 0
    soft_cnt, hard_cnt = 0, 0
    for r in range(R):
        for c in range(C):
            k = GRID * r + c
            bit = 1 << (r * C + c)
            if s[29 + k] > 0.5:                 # hard (takes priority)
                rock |= bit
                hard_cnt += 1
            elif s[13 + k] > 0.5:               # soft
                rock |= bit
                bomb_ok |= bit
                soft_cnt += 1

    robot = cell_of(s[2], s[3])
    holds_gold = bool(s[6] > 0.5)
    holds_laser = bool(s[9] > 0.5)
    holds_bomb = bool(s[12] > 0.5) and not holds_laser
    supply = cell_of(s[10], s[11])
    laser_cell = cell_of(s[7], s[8])
    gold_cell = -1 if holds_gold else cell_of(s[4], s[5])

    success = holds_gold
    gold_exists = (not holds_gold) and gold_cell >= 0
    failure = (not holds_gold) and gold_cell < 0          # gold destroyed
    hand = LASER if holds_laser else (BOMB if holds_bomb else EMPTY)
    lloc = -1 if holds_laser else laser_cell
    hand_empty = not (holds_laser or holds_bomb or holds_gold)

    H, flags, H_nl, exact = None, (0.0,) * N_LABELS, None, True
    if success:
        H = 0.0
    elif gold_exists and robot >= 0:
        env = (R, C, rock, bomb_ok, gold_cell, supply, True)
        start = (robot, hand, lloc, 0)
        H, flags, H_nl, exact = _plan(env, start)

    reachable = 1.0 if (success or H is not None) else 0.0
    h_norm = 0.0 if success else ((H / H_CAP) if H is not None else 1.0)
    needs_laser = 0.0
    if H is not None and H > 0.0 and (H_nl is None or H_nl > H):
        needs_laser = 1.0

    max_d = float(max(R + C - 2, 1))

    def manh(a, b):
        ra, ca = divmod(a, C)
        rb, cb = divmod(b, C)
        return float(abs(ra - rb) + abs(ca - cb))

    have_robot = robot >= 0
    gold_dist = manh(robot, gold_cell) / max_d if (gold_exists and have_robot) else 0.0
    adjacent = float(gold_exists and have_robot and manh(robot, gold_cell) == 1.0)
    gold_buried = float(gold_exists and bool((bomb_ok >> gold_cell) & 1))
    laser_dist = manh(robot, lloc) / max_d if (lloc >= 0 and have_robot) else 0.0
    supply_dist = (manh(robot, supply) / max_d
                   if (supply >= 0 and not holds_bomb and have_robot) else 0.0)

    extra = [
        float(gold_exists),                                  # 45
        gold_buried,                                         # 46
        float(failure),                                      # 47
        float(success),                                      # 48
        float(success or failure),                           # 49
        reachable,                                           # 50
        h_norm,                                              # 51
        gold_dist,                                           # 52
        float(hand_empty),                                   # 53
        float(holds_laser),                                  # 54
        float(holds_bomb),                                   # 55
        adjacent,                                            # 56
        needs_laser,                                         # 57
        laser_dist,                                          # 58
        supply_dist,                                         # 59
        soft_cnt / 16.0,                                     # 60
        hard_cnt / 16.0,                                     # 61
        float(exact),                                        # 62
    ]
    extra += list(flags)                                     # 63..75
    extra = np.asarray(extra, dtype=np.float64)
    assert extra.shape[0] == N_EXTRA
    return np.concatenate([base, extra])


# ----------------------------------------------------------------- intrinsic_reward
def _phi(u):
    """Potential in reward units: success 0 > reachable live -0.1*H
    > unreachable > destroyed gold (lowest)."""
    if u[6] > 0.5 or u[I_SUCCESS] > 0.5:
        return 0.0
    if u[I_FAILURE] > 0.5:
        return -STEP_COST * (H_CAP + FAIL_EXTRA)
    if u[I_REACHABLE] < 0.5:
        return -STEP_COST * (H_CAP + UNREACH_EXTRA)
    return -STEP_COST * H_CAP * u[I_H]


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping: r = GAMMA * Phi(s') - Phi(s).

    Call on every transition with the previous updated state:
        u = revise_state(s_next)
        r_int = intrinsic_reward(u, prev_u)
        prev_u = u
    Pass the reset state (revise_state(s_reset)) as prev_updated_s on the first step.
    With prev_updated_s=None this returns 0.0. A per-state value is not
    policy-invariant, so the shaping is switched off instead.
    """
    if prev_updated_s is None:
        return 0.0
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _phi(u) - _phi(p))
