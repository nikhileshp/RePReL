import numpy as np

# ============================================================================
# Source layout (227-dim spec). A 6x6 block is row-major: cell (r, c) -> base + 6*r + c
# ============================================================================
SRC_DIM = 227
GRID = 6
ROCK_BASE = 11
TREE_BASE = 47
CHOP_BASE = 83
STICK_BASE = 119
WHEAT_BASE = 155
BREAD_BASE = 191

# ============================================================================
# Rule assumptions and constants (verify against the environment)
# ============================================================================
CLEAR_MOVES_AGENT = True   # True: agent steps into a rock/tree cell it cleared.
                           # False: agent stays on its cell after clearing.
STEP_COST = 0.1            # environment cost per action (move, pick up, drop)
MAX_NODES = 30000          # exact-search cap; beyond it use the Manhattan fallback
CACHE_LIMIT = 100000       # planner cache entries before reset
REMAIN_CAP = 100.0         # cap and normaliser for remaining steps
UNREACH_STEPS = 100.0      # potential distance used for states with no route
GAMMA = 0.99

# ============================================================================
# Planner constants
# ============================================================================
HAND_NONE, HAND_HAM, HAND_AXE, HAND_STK = 0, 1, 2, 3
HELD = GRID * GRID         # 36: item is in the agent's hand
NO_LOC = -1               # item does not exist on the map
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E

# ============================================================================
# Extra features appended after the source state: updated_s[227 + k]
# ============================================================================
SRC_STICK0 = STICK_BASE
N_EXTRA = 27
X_AGENT_ROW = SRC_DIM + 0
X_AGENT_COL = SRC_DIM + 1
X_HAND_EMPTY = SRC_DIM + 2
X_HOLD_HAMMER = SRC_DIM + 3
X_HOLD_AXE = SRC_DIM + 4
X_HOLD_STICKS = SRC_DIM + 5
X_HAMMER_ON_GROUND = SRC_DIM + 6
X_AXE_ON_GROUND = SRC_DIM + 7
X_ON_HAMMER = SRC_DIM + 8
X_ON_AXE = SRC_DIM + 9
X_ON_SITCKS = SRC_DIM + 10
X_GOAL_READY = SRC_DIM + 11
X_REACHABLE = SRC_DIM + 12
X_EXACT = SRC_DIM + 13
X_REMAIN = SRC_DIM + 14         # min(steps, REMAIN_CAP) / REMAIN_CAP; 1.0 if no route
X_HAMMER_MANH = SRC_DIM + 15
X_STICKS_MANH = SRC_DIM + 16
X_HAMMER_TO_STICKS = SRC_DIM + 17
X_N_STICKS = SRC_DIM + 18
X_ROCK_FRAC = SRC_DIM + 19
X_TREE_FRAC = SRC_DIM + 20
X_CAN_N = SRC_DIM + 21
X_CAN_S = SRC_DIM + 22
X_CAN_W = SRC_DIM + 23
X_CAN_E = SRC_DIM + 24
X_ADJ_ROCK_NO_HAMMER = SRC_DIM + 25
X_ADJ_TREE_NO_AXE = SRC_DIM + 26


# ============================================================================
# Helpers
# ============================================================================
def _bits(s, base, R, C):
    """Bitmask over cells (bit index 6*r + c) for one 6x6 block, limited to R x C."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[base + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _on_ground(loc):
    return 0 <= loc < HELD


def _manh(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _successors(st, R, C, static):
    """Yield (next_state, is_goal) for every legal action from state st.

    State: (pos, hand, hammer_loc, axe_loc, rock, tree, chopped, sticks)
      pos        cell index of agent
      hand       HAND_NONE / HAND_HAM / HAND_AXE / HAND_STK
      hammer_loc cell index, HELD, or NO_LOC
      axe_loc    cell index, HELD, or NO_LOC
      rock, tree, chopped, sticks: bitmasks
    static: bitmask of wheat/bread cells (never removed, block drops)
    """
    p, h, hm, ax, rk, tr, ch, sk = st
    r, c = divmod(p, GRID)

    # 1) moves, including clearing rocks (hammer) and trees (axe)
    for dr, dc in _DIRS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = GRID * nr + nc
        b = 1 << q
        dest = q if CLEAR_MOVES_AGENT else p
        if rk & b:                                   # rock: needs hammer
            if h == HAND_HAM:
                yield (dest, h, hm, ax, rk & ~b, tr, ch, sk), False
        elif tr & b:                                 # tree: needs axe
            if h == HAND_AXE:
                yield (dest, h, hm, ax, rk, tr & ~b, ch | b, sk), False
        elif h == HAND_HAM and (sk & b):            # step onto sticks with hammer
            yield None, True
        else:
            yield (q, h, hm, ax, rk, tr, ch, sk), False

    # 2) pick up on own cell with empty hand
    bp = 1 << p
    if h == HAND_NONE:
        if hm == p:
            yield (p, HAND_HAM, HELD, ax, rk, tr, ch, sk), False
        if ax == p:
            yield (p, HAND_AXE, hm, HELD, rk, tr, ch, sk), False
        if sk & bp:
            yield (p, HAND_STK, hm, ax, rk, tr, ch, sk & ~bp), False
    else:
        # 3) drop on an otherwise empty own cell
        occupied = bool((rk | tr | ch | sk | static) & bp) or hm == p or ax == p
        if not occupied:
            if h == HAND_HAM:
                yield (p, HAND_NONE, p, ax, rk, tr, ch, sk), False
            elif h == HAND_AXE:
                yield (p, HAND_NONE, hm, p, rk, tr, ch, sk), False
            else:
                yield (p, HAND_NONE, hm, ax, rk, tr, ch, sk | bp), False


def _exact_plan(R, C, pos, hand, hl, al, rock, tree, chop, sticks, static):
    """Exact unit-cost BFS over the full task state.
    Returns (steps, exact):
      steps >= 0, exact=True  -> minimum number of actions to the house
      steps == -1, exact=True -> goal unreachable from this state
      steps == -1, exact=False-> node cap hit, result unknown
    """
    if hand == HAND_HAM and (sticks >> pos) & 1:
        return 0, True

    start = (pos, hand, hl, al, rock, tree, chop, sticks)
    seen = {start}
    frontier = [start]
    depth = 0
    while frontier:
        nxt = []
        for st in frontier:
            for succ, is_goal in _successors(st, R, C, static):
                if is_goal:
                    return depth + 1, True
                if succ in seen:
                    continue
                if len(seen) >= MAX_NODES:
                    return -1, False
                seen.add(succ)
                nxt.append(succ)
        frontier = nxt
        depth += 1
    return -1, True


_PLAN_CACHE = {}


def _plan_cached(R, C, pos, hand, hl, al, rock, tree, chop, sticks, static):
    key = (R, C, pos, hand, hl, al, rock, tree, chop, sticks, static)
    hit = _PLAN_CACHE.get(key)
    if hit is not None:
        return hit
    res = _exact_plan(R, C, pos, hand, hl, al, rock, tree, chop, sticks, static)
    if len(_PLAN_CACHE) >= CACHE_LIMIT:
        _PLAN_CACHE.clear()
    _PLAN_CACHE[key] = res
    return res


def _fallback(ar, ac, hand, hl, stick_cells):
    """Manhattan lower-bound-style estimate, used only when the exact search is capped.
    Returns None if no route can be estimated."""
    if not stick_cells:
        return None
    here = (ar, ac)
    if hand == HAND_HAM:
        return min(_manh(here, c) for c in stick_cells)
    if not _on_ground(hl):
        return None
    hcell = divmod(hl, GRID)
    drop = 0 if hand == HAND_NONE else 1
    return (drop + _manh(here, hcell) + 1
            + min(_manh(hcell, c) for c in stick_cells))


# ============================================================================
# revise_state
# ============================================================================
def revise_state(s):
    """Return updated_s = concat(source 227 dims, 27 task features) as float32."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(round(s[0]), 1, GRID))
    C = int(np.clip(round(s[1]), 1, GRID))
    ar = int(np.clip(round(s[2]), 0, R - 1))
    ac = int(np.clip(round(s[3]), 0, C - 1))
    pos = GRID * ar + ac
    span = max(R + C - 2, 1)

    # --- inventory ---
    if s[6] > 0.5:
        hand = HAND_HAM
    elif s[9] > 0.5:
        hand = HAND_AXE
    elif s[10] > 0.5:
        hand = HAND_STK
    else:
        hand = HAND_NONE
    hand_empty = hand == HAND_NONE

    def _loc(r, c):
        r, c = int(round(r)), int(round(c))
        return GRID * r + c if (0 <= r < R and 0 <= c < C) else NO_LOC

    hl = HELD if hand == HAND_HAM else _loc(s[4], s[5])
    al = HELD if hand == HAND_AXE else _loc(s[7], s[8])
    hammer_on_ground = _on_ground(hl)
    axe_on_ground = _on_ground(al)

    # --- map masks ---
    rock = _bits(s, ROCK_BASE, R, C)
    tree = _bits(s, TREE_BASE, R, C)
    chop = _bits(s, CHOP_BASE, R, C)
    sticks = _bits(s, STICK_BASE, R, C)
    static = _bits(s, WHEAT_BASE, R, C) | _bits(s, BREAD_BASE, R, C)
    stick_cells = [(r, c) for r in range(R) for c in range(C)
                   if (sticks >> (GRID * r + c)) & 1]
    n_rock = bin(rock).count("1")
    n_tree = bin(tree).count("1")

    on_sticks = bool((sticks >> pos) & 1)
    goal = (hand == HAND_HAM) and on_sticks

    # --- remaining steps to the house ---
    if goal:
        d, exact = 0, True
    else:
        steps, exact = _plan_cached(R, C, pos, hand, hl, al,
                                    rock, tree, chop, sticks, static)
        if exact:
            d = steps if steps >= 0 else None
        else:
            d = _fallback(ar, ac, hand, hl, stick_cells)

    reachable = d is not None
    remaining = 1.0 if d is None else min(float(d), REMAIN_CAP) / REMAIN_CAP

    # --- geometry features ---
    here = (ar, ac)
    if hammer_on_ground:
        hcell = divmod(hl, GRID)
        ham_manh = _manh(here, hcell) / span
        ham2s = (min(_manh(hcell, c) for c in stick_cells) / span) if stick_cells else 1.0
    else:
        ham_manh = 0.0
        ham2s = 0.0
    sticks_manh = (min(_manh(here, c) for c in stick_cells) / span) if stick_cells else 1.0

    can_move = []
    adj_rock_no_hammer = 0.0
    adj_tree_no_axe = 0.0
    for dr, dc in _DIRS:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            b = 1 << (GRID * nr + nc)
            is_rock = bool(rock & b)
            is_tree = bool(tree & b)
            ok = (not is_rock or hand == HAND_HAM) and (not is_tree or hand == HAND_AXE)
            if is_rock and hand != HAND_HAM:
                adj_rock_no_hammer = 1.0
            if is_tree and hand != HAND_AXE:
                adj_tree_no_axe = 1.0
        else:
            ok = False
        can_move.append(float(ok))

    extra = np.array([
        ar / (R - 1) if R > 1 else 0.0,            # 0  agent row norm
        ac / (C - 1) if C > 1 else 0.0,            # 1  agent col norm
        float(hand_empty),                         # 2
        float(hand == HAND_HAM),                   # 3
        float(hand == HAND_AXE),                   # 4
        float(hand == HAND_STK),                   # 5
        float(hammer_on_ground),                   # 6
        float(axe_on_ground),                      # 7
        float(hammer_on_ground and hl == pos),     # 8
        float(axe_on_ground and al == pos),        # 9
        float(on_sticks),                          # 10
        float(goal),                               # 11
        float(reachable),                          # 12
        float(exact),                              # 13
        remaining,                                 # 14
        ham_manh,                                  # 15
        sticks_manh,                               # 16
        ham2s,                                     # 17
        len(stick_cells) / (GRID * GRID),          # 18
        n_rock / (GRID * GRID),                    # 19
        n_tree / (GRID * GRID),                    # 20
        *can_move,                                 # 21-24
        adj_rock_no_hammer,                        # 25
        adj_tree_no_axe,                           # 26
    ], dtype=np.float64)

    assert extra.shape[0] == N_EXTRA
    return np.concatenate([s, extra]).astype(np.float32)


# ============================================================================
# intrinsic_reward
# ============================================================================
def _potential(updated_s):
    """Phi(s) = -STEP_COST * (remaining steps). Phi = 0 at the house, bounded below by
    -STEP_COST * REMAIN_CAP when the goal is unreachable or farther than the cap."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("updated_s must come from revise_state")

    ar = int(np.clip(round(u[2]), 0, GRID - 1))
    ac = int(np.clip(round(u[3]), 0, GRID - 1))
    if u[6] > 0.5 and u[SRC_STICK0 + GRID * ar + ac] > 0.5:   # holding hammer on sticks
        return 0.0
    if u[X_REACHABLE] < 0.5:
        return -STEP_COST * UNREACH_STEPS
    return -STEP_COST * float(u[X_REMAIN]) * REMAIN_CAP


def intrinsic_reward(updated_s, prev_updated_s=None, gamma=GAMMA):
    """Intrinsic reward for the task.

    With prev_updated_s (recommended): policy-invariant potential shaping
        F(s, s') = gamma * Phi(s') - Phi(s)
    which preserves the optimal policy of the environment.

    Without prev_updated_s: returns the potential Phi(updated_s) itself.
    Using that value directly as a per-step reward is NOT policy-invariant.
    """
    phi_next = _potential(updated_s)
    if prev_updated_s is None:
        return float(phi_next)
    return float(gamma * phi_next - _potential(prev_updated_s))
