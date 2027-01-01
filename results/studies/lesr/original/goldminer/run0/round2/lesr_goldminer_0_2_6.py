from functools import lru_cache

import numpy as np

# ------------------------------------------------------------------ constants
N_SRC = 45              # updated_s[0:45] = source state, unchanged
GRID = 4                # source rock layout: 4x4 block, row-major, stride 4
N_EXTRA = 26            # updated_s[45:71] = task features
N_TOTAL = N_SRC + N_EXTRA

STEP_COST = 0.1         # environment cost per action
H_CAP = 60.0            # cap and normalisation for the remaining-action estimate
FAIL_EXTRA = 10.0       # failure potential sits FAIL_EXTRA steps below H_CAP
MAX_NODES = 100000      # exact-search budget per call
GAMMA = 0.99            # discount, used only in the optional two-state mode
SHAPING_SCALE = 1.0     # global scale of the intrinsic reward

HAND_EMPTY, HAND_LASER, HAND_BOMB = 0, 1, 2
LAB_MOVE = 0            # labels 0..3: move N, S, W, E
LAB_DIG = 4             # labels 4..7: laser fire / bomb detonate N, S, W, E
LAB_HAND = 8            # labels 8: pick laser, take bomb, put laser down,
                        #           waste bomb, pick up gold
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E
NO_CELL = -1
GOAL_NODE = (-2, -2, -2, -2)                 # sentinel: gold held

# extra feature indices in updated_s
F_EXISTS = 45       # gold on map and not held
F_BURIED = 46       # gold cell still holds rock (needs a bomb)
F_FAILED = 47       # gold destroyed (terminal, bad)
F_SUCCESS = 48      # gold held (terminal, good)
F_OVER = 49         # success or failure
F_HAND_EMPTY = 50
F_HOLD_LASER = 51
F_HOLD_BOMB = 52
F_REACH = 53        # a plan exists within H_CAP
F_EXACT = 54        # 1 = exact search, 0 = budget fallback estimate
F_H = 55            # remaining actions / H_CAP (0 on success, 1 if unreachable)
F_GOLD_DIST = 56    # Manhattan(robot, gold) / (R+C-2)
F_LASER_DIST = 57   # Manhattan(robot, laser) / (R+C-2), 0 if held or absent
F_SUPPLY_DIST = 58  # Manhattan(robot, bomb supply) / (R+C-2), 0 if holding bomb
F_ADJ = 59          # robot adjacent to gold
F_SOFT_FRAC = 60    # soft rock cells / (R*C)
F_HARD_FRAC = 61    # hard rock cells / (R*C)
F_FLAG_MOVE = 62    # 62..65: first action is move N, S, W, E on an optimal plan
F_FLAG_DIG = 66     # 66..69: first action is dig N, S, W, E on an optimal plan
F_FLAG_HAND = 70    # 70: first action is a hand action on an optimal plan


# ------------------------------------------------------------------ planner
def _succ(node, R, C, gold, supply, soft_bits):
    """One-action successors of node = (cell, hand, laser_cell, rock_mask).
    Returns a list of (label, next_node). Every action costs 1 step."""
    cell, hand, lloc, rock = node
    r, c = divmod(cell, C)
    out = []
    n_nb = 0
    has_soft_nb = False

    for a, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        n_nb += 1
        nb = nr * C + nc
        bit = 1 << nb
        if not (rock & bit):                                   # open cell: move
            out.append((LAB_MOVE + a, (nb, hand, lloc, rock)))
        elif hand == HAND_LASER and nb != gold:                # laser: any rock, never gold
            out.append((LAB_DIG + a, (cell, hand, lloc, rock & ~bit)))
        elif hand == HAND_BOMB and (soft_bits & bit):          # bomb: soft rock only
            out.append((LAB_DIG + a, (cell, HAND_EMPTY, lloc, rock & ~bit)))
        if rock & bit and soft_bits & bit:
            has_soft_nb = True

    # Wasting a bomb into a non-soft neighbour is only needed when no soft
    # neighbour exists (digging a soft neighbour dominates it, since removing
    # rock never hurts). ASSUMPTION: the environment allows this detonation.
    if hand == HAND_BOMB and n_nb > 0 and not has_soft_nb:
        out.append((LAB_HAND, (cell, HAND_EMPTY, lloc, rock)))

    if hand == HAND_EMPTY:
        if lloc == cell:                                       # pick up laser
            out.append((LAB_HAND, (cell, HAND_LASER, NO_CELL, rock)))
        if cell == supply:                                     # take bomb
            out.append((LAB_HAND, (cell, HAND_BOMB, lloc, rock)))
        if cell == gold and not (rock & (1 << cell)):          # pick up gold
            out.append((LAB_HAND, GOAL_NODE))
    elif hand == HAND_LASER:                                   # put laser down here
        out.append((LAB_HAND, (cell, HAND_EMPTY, cell, rock)))
    return out


@lru_cache(maxsize=1 << 15)
def _plan(R, C, rock, soft_bits, gold, supply, robot, hand, lloc):
    """Exact fewest-action plan to hold the gold (breadth-first search).

    Returns (H, label_mask, status):
      H          number of actions, or None
      label_mask bitmask over labels 0..8 of first actions that start an optimal plan
      status     'ok', 'unreachable' or 'budget'
    Level sets are exact: every predecessor of a node at depth d lies at depth d-1,
    so the first-action labels of a node are the union over its parents.
    """
    start = (robot, hand, lloc, rock)
    level = {start: 0}
    labels = {start: 0}
    frontier = [start]
    depth = 0
    while frontier:
        nxt_frontier = []
        for node in frontier:
            base = labels[node]
            for lab, child in _succ(node, R, C, gold, supply, soft_bits):
                contrib = (1 << lab) if depth == 0 else base
                seen = level.get(child)
                if seen is None:
                    level[child] = depth + 1
                    labels[child] = contrib
                    nxt_frontier.append(child)
                elif seen == depth + 1:
                    labels[child] |= contrib
            if len(level) > MAX_NODES:
                return None, 0, "budget"
        depth += 1
        if GOAL_NODE in level:
            return depth, labels[GOAL_NODE], "ok"
        frontier = nxt_frontier
    return None, 0, "unreachable"


# ------------------------------------------------------------------ revise_state
def revise_state(s):
    """Return updated_s = 45 source dims + 26 task dims (length 71)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = min(max(int(round(s[0])), 1), GRID)
    C = min(max(int(round(s[1])), 1), GRID)
    cells = R * C

    def inside(r, c):
        return 0 <= r < R and 0 <= c < C

    def cell_of(r, c):
        return r * C + c if inside(r, c) else NO_CELL

    soft_bits, hard_bits = 0, 0
    for r in range(R):
        for c in range(C):
            k = GRID * r + c
            bit = 1 << (r * C + c)
            if s[13 + k] > 0.5:
                soft_bits |= bit
            if s[29 + k] > 0.5:
                hard_bits |= bit
    soft_bits &= ~hard_bits            # a cell with both flags is treated as hard
    rock = soft_bits | hard_bits

    rr, rc = int(round(s[2])), int(round(s[3]))
    gr, gc = int(round(s[4])), int(round(s[5]))
    lr, lc = int(round(s[7])), int(round(s[8]))
    br, bc = int(round(s[10])), int(round(s[11]))

    holds_gold = bool(s[6] > 0.5)
    holds_laser = bool(s[9] > 0.5)
    holds_bomb = bool(s[12] > 0.5) and not holds_laser

    robot = cell_of(rr, rc)
    gold = NO_CELL if holds_gold else cell_of(gr, gc)
    gold_exists = (not holds_gold) and gold != NO_CELL
    success = holds_gold
    failed = (not holds_gold) and (not gold_exists)     # gold destroyed (-1 coords)
    supply = cell_of(br, bc)
    laser_on_floor = (not holds_laser) and cell_of(lr, lc) != NO_CELL
    lloc = cell_of(lr, lc) if laser_on_floor else NO_CELL
    hand = HAND_LASER if holds_laser else (HAND_BOMB if holds_bomb else HAND_EMPTY)

    gold_buried = bool(gold_exists and (rock & (1 << gold)))

    H_norm, reachable, exact = 1.0, 0.0, 1.0
    flags = [0.0] * 9
    if success:
        H_norm, reachable = 0.0, 1.0
    elif failed or robot == NO_CELL:
        pass                                             # unreachable, H = H_CAP
    else:
        H_raw, label_mask, status = _plan(R, C, rock, soft_bits, gold, supply,
                                          robot, hand, lloc)
        if status == "ok":
            H_norm = min(H_raw, H_CAP) / H_CAP
            reachable = 1.0
            flags = [float((label_mask >> k) & 1) for k in range(9)]
        elif status == "budget":
            # Fallback only: not exact, flagged by F_EXACT = 0, no flags.
            manh = abs(rr - gr) + abs(rc - gc)
            H_norm = min(manh + 2.0, H_CAP) / H_CAP
            reachable, exact = 1.0, 0.0

    max_d = max(R + C - 2, 1)
    dgold = abs(rr - gr) + abs(rc - gc)
    gold_dist = dgold / max_d if gold_exists else 0.0
    laser_dist = (abs(rr - lr) + abs(rc - lc)) / max_d if laser_on_floor else 0.0
    supply_dist = ((abs(rr - br) + abs(rc - bc)) / max_d
                   if (supply != NO_CELL and not holds_bomb) else 0.0)

    extra = np.array([
        float(gold_exists),                          # 45
        float(gold_buried),                          # 46
        float(failed),                               # 47
        float(success),                              # 48
        float(success or failed),                    # 49
        float(hand == HAND_EMPTY and not holds_gold),  # 50
        float(holds_laser),                          # 51
        float(holds_bomb),                           # 52
        reachable,                                   # 53
        exact,                                       # 54
        H_norm,                                      # 55
        gold_dist,                                   # 56
        laser_dist,                                  # 57
        supply_dist,                                 # 58
        float(gold_exists and dgold == 1),           # 59
        bin(soft_bits).count("1") / cells,           # 60
        bin(hard_bits).count("1") / cells,           # 61
        *flags[0:4],                                 # 62..65
        *flags[4:8],                                 # 66..69
        flags[8],                                    # 70
    ], dtype=np.float64)

    out = np.concatenate([base, extra])
    assert out.shape[0] == N_TOTAL
    return out


# ------------------------------------------------------------------ intrinsic_reward
def _potential(u):
    """Phi in reward units: success 0 (best), live -0.1*H, failure lowest."""
    if u[F_SUCCESS] > 0.5:
        return 0.0
    if u[F_FAILED] > 0.5:
        return -STEP_COST * (H_CAP + FAIL_EXTRA)
    return -STEP_COST * H_CAP * float(u[F_H])


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Intrinsic reward from the updated state.

    Default (prev_updated_s=None): r = SHAPING_SCALE * Phi(s). This matches the
    call r = intrinsic_reward(updated_s). It is not policy-invariant.

    Recommended if the harness can pass the previous updated state:
    r = SHAPING_SCALE * (GAMMA * Phi(s') - Phi(s)), which is policy-invariant
    potential-based shaping. At reset, pass the reset updated state as prev.
    """
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < N_TOTAL:
        raise ValueError(f"updated_s must have {N_TOTAL} entries, got {u.shape[0]}")
    phi = _potential(u)
    if prev_updated_s is None:
        return float(SHAPING_SCALE * phi)
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(SHAPING_SCALE * (GAMMA * phi - _potential(p)))
