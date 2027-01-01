import numpy as np
from collections import deque
from functools import lru_cache

# ----------------------------------------------------------------- constants
SRC_DIM = 45                 # updated_s[0:45] = source state, unchanged
GRID = 4                     # source rock layout: row-major, 4 columns wide
SOFT0, HARD0 = 13, 29        # offsets of the soft / hard rock blocks in s
STEP_COST = 0.1              # environment cost of every action
H_CAP = 100.0                # cap on the remaining-step estimate (steps)
GAMMA = 0.99                 # must match the learner's discount factor
MAX_NODES = 60000            # exact-search budget per call; beyond it, fallback
N_EXTRA = 23                 # updated_s has 45 + 23 = 68 dims

HAND_EMPTY, HAND_LASER, HAND_BOMB, HAND_GOLD = 0, 1, 2, 3
GOAL = (-1, HAND_GOLD, -1, 0)                # sentinel node: gold held
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))    # N, S, W, E
# action codes used by the planner: 0-3 move N/S/W/E, 4-7 fire/detonate N/S/W/E,
# 8 pick up / put down / take bomb / pick up gold
ACT_INTERACT = 8


# ----------------------------------------------------------------- helpers
def _popcount(x):
    return bin(x).count("1")


def _rock_bits(s, R, C):
    """Bitmasks (cell index k = r*C + c) of soft rock and hard rock."""
    soft_bits = 0
    hard_bits = 0
    for r in range(R):
        for c in range(C):
            k = r * C + c
            if s[SOFT0 + GRID * r + c] > 0.5:
                soft_bits |= 1 << k
            if s[HARD0 + GRID * r + c] > 0.5:
                hard_bits |= 1 << k
    return soft_bits, hard_bits


def _successors(node, R, C, rock_bits, soft_bits, gold, supply, allow_laser):
    """All one-step actions from node = (cell, hand, laser_cell, opened_mask).

    laser_cell is -1 when the laser is held or absent.
    opened_mask holds the cells whose rock was removed earlier in the plan.
    Returns a list of (next_node, action_code).
    """
    k, hand, lloc, opened = node
    r, c = divmod(k, C)
    out = []

    def is_open(idx):
        bit = 1 << idx
        return (not (rock_bits & bit)) or bool(opened & bit)

    # moves and digging toward the four neighbours
    for d, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        nk = nr * C + nc
        bit = 1 << nk
        if is_open(nk):
            out.append(((nk, hand, lloc, opened), d))                    # move
        elif hand == HAND_LASER and allow_laser and nk != gold:
            # laser removes any rock; never fired at the gold (that destroys it)
            out.append(((k, hand, lloc, opened | bit), 4 + d))           # fire
        elif hand == HAND_BOMB and (soft_bits & bit):
            # bomb removes soft rock only, is consumed, and leaves the gold
            out.append(((k, HAND_EMPTY, lloc, opened | bit), 4 + d))     # detonate

    # interaction actions, one step each
    if hand == HAND_EMPTY:
        if allow_laser and lloc == k:
            out.append(((k, HAND_LASER, -1, opened), ACT_INTERACT))      # pick laser
        if k == supply:
            out.append(((k, HAND_BOMB, lloc, opened), ACT_INTERACT))     # take bomb
        if k == gold and is_open(k):
            out.append((GOAL, ACT_INTERACT))                             # pick gold
    elif hand == HAND_LASER:
        out.append(((k, HAND_EMPTY, k, opened), ACT_INTERACT))           # put laser down

    return out


@lru_cache(maxsize=65536)
def _plan(R, C, rock_bits, soft_bits, gold, supply, start, allow_laser):
    """Exact shortest plan from start to holding the gold (every action costs 1).

    Returns (H, optimal_first_actions, exact):
      H       float number of actions, or None if the gold is unreachable
      flags   frozenset of first-action codes that lie on some optimal plan
      exact   False if the node budget was exceeded (H is then None)
    """
    level = {start: 0}
    parents = {}                  # node -> list of (parent, action) on shortest paths
    queue = deque([start])
    goal_level = None

    while queue:
        node = queue.popleft()
        lv = level[node]
        if goal_level is not None and lv >= goal_level:
            break
        if len(level) > MAX_NODES:
            return None, frozenset(), False
        for nxt, act in _successors(node, R, C, rock_bits, soft_bits,
                                    gold, supply, allow_laser):
            known = level.get(nxt)
            if known is None:
                level[nxt] = lv + 1
                parents[nxt] = [(node, act)]
                queue.append(nxt)
                if nxt == GOAL:
                    goal_level = lv + 1
            elif known == lv + 1:
                parents[nxt].append((node, act))

    if goal_level is None:
        return None, frozenset(), True

    # Nodes that lie on some shortest path to the goal: walk tight parent links back.
    marked = {GOAL}
    stack = [GOAL]
    while stack:
        v = stack.pop()
        for p, _ in parents.get(v, ()):
            if p not in marked:
                marked.add(p)
                stack.append(p)

    flags = set()
    for v in marked:
        for p, act in parents.get(v, ()):
            if p == start:
                flags.add(act)
    return float(goal_level), frozenset(flags), True


def _fallback_steps(R, C, robot_k, gold_idx):
    """Rough estimate used only when the exact search exceeds its budget."""
    rr, rc = divmod(robot_k, C)
    gr, gc = divmod(gold_idx, C)
    return 2.0 * (abs(rr - gr) + abs(rc - gc)) + 3.0


# ------------------------------------------------------------- revise_state
def revise_state(s):
    """Return updated_s = [45 source dims] + [23 task dims] (68 dims total).

    Extra dims (index: meaning):
      45 gold exists (on map, not held)          46 gold cell still rock
      47 failure (gold destroyed)                48 success (gold held)
      49 episode over                            50 remaining steps / H_CAP
      51 gold reachable                          52 Manhattan(robot, gold) / (R+C-2)
      53 hand empty                              54 laser needed by every optimal plan
      55-58 optimal move N, S, W, E              59-62 optimal fire/detonate N, S, W, E
      63 optimal pick/put/take/pick-gold        64 gold adjacent to robot
      65 soft rock fraction                      66 hard rock fraction
      67 exact planner used (1) or fallback (0)
    """
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:SRC_DIM].copy()

    R = min(max(int(round(s[0])), 1), GRID)
    C = min(max(int(round(s[1])), 1), GRID)
    rr, rc = int(round(s[2])), int(round(s[3]))
    gr, gc = int(round(s[4])), int(round(s[5]))
    holds_gold = s[6] > 0.5
    lr, lc = int(round(s[7])), int(round(s[8]))
    holds_laser = s[9] > 0.5
    br, bc = int(round(s[10])), int(round(s[11]))
    holds_bomb = s[12] > 0.5

    def on_map(r, c):
        return 0 <= r < R and 0 <= c < C

    soft_bits, hard_bits = _rock_bits(s, R, C)
    rock_bits = soft_bits | hard_bits
    cells = R * C

    gold_on_map = on_map(gr, gc)
    gold_exists = gold_on_map and not holds_gold
    success = holds_gold
    failure = (not holds_gold) and (not gold_on_map)
    gold_idx = gr * C + gc if gold_exists else -1
    gold_in_rock = bool(gold_exists and (rock_bits >> gold_idx) & 1)

    supply = br * C + bc if on_map(br, bc) else -1
    hand = HAND_LASER if holds_laser else (HAND_BOMB if holds_bomb else HAND_EMPTY)
    lloc = lr * C + lc if (not holds_laser and on_map(lr, lc)) else -1
    start = (rr * C + rc, hand, lloc, 0)

    H, reachable, exact, laser_needed = 0.0, 1.0, 1.0, 0.0
    flags = frozenset()

    if success:
        H = 0.0
    elif failure:
        H, reachable = H_CAP, 0.0
    else:
        H_raw, flags, exact_ok = _plan(R, C, rock_bits, soft_bits, gold_idx,
                                       supply, start, True)
        if not exact_ok:
            H = min(_fallback_steps(R, C, start[0], gold_idx), H_CAP)
            exact = 0.0
            flags = frozenset()
        elif H_raw is None:
            H, reachable = H_CAP, 0.0
        else:
            H = min(H_raw, H_CAP)
            # Is the laser needed? Re-plan with fire and laser pickup disabled.
            H_nl, _, nl_exact = _plan(R, C, rock_bits, soft_bits, gold_idx,
                                      supply, start, False)
            if nl_exact:
                laser_needed = 1.0 if (H_nl is None or H_nl > H_raw) else 0.0

    max_d = max(R + C - 2, 1)
    manh = abs(rr - gr) + abs(rc - gc) if gold_exists else 0
    dist_gold = manh / max_d if gold_exists else 0.0
    gold_adjacent = float(gold_exists and manh == 1)
    hand_empty = float(hand == HAND_EMPTY and not holds_gold)

    act = [0.0] * 9
    for code in flags:
        act[code] = 1.0

    extra = np.array([
        float(gold_exists),                 # 45
        float(gold_in_rock),                # 46
        float(failure),                     # 47
        float(success),                     # 48
        float(success or failure),          # 49
        H / H_CAP,                          # 50
        reachable,                          # 51
        dist_gold,                          # 52
        hand_empty,                         # 53
        laser_needed,                       # 54
        *act[0:4],                          # 55-58
        *act[4:8],                          # 59-62
        act[8],                             # 63
        gold_adjacent,                      # 64
        _popcount(soft_bits) / cells,       # 65
        _popcount(hard_bits) / cells,       # 66
        exact,                              # 67
    ], dtype=np.float64)

    assert extra.shape[0] == N_EXTRA
    return np.concatenate([base, extra])


# ----------------------------------------------------------- intrinsic_reward
def _potential(u):
    """Phi(s) in reward units. Success is highest, failure is lowest."""
    if u[48] > 0.5:                              # gold held: best
        return 0.0
    if u[47] > 0.5:                              # gold destroyed: below any live state
        return -STEP_COST * (H_CAP + 1.0)
    return -STEP_COST * u[50] * H_CAP            # -0.1 * estimated remaining steps


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping F = gamma * Phi(s') - Phi(s).

    Pass the previous updated_s (the reset state on the first step).
    Without it, return 0 rather than a raw state value, which is not policy-invariant.
    """
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if prev_updated_s is None:
        return 0.0
    prev = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _potential(u) - _potential(prev))
