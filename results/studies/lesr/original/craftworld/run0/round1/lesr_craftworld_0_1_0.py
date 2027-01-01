import numpy as np
from collections import deque

# ============================ source layout (227-dim spec) ============================
SRC_DIM = 227
GRID = 6                                    # max side; every per-cell block is row-major 6x6
CELLS = GRID * GRID
ROCK_BASE, TREE_BASE, CHOP_BASE = 11, 47, 83
STICK_BASE, WHEAT_BASE, BREAD_BASE = 119, 155, 191
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E

# ============================ task constants ============================
STEP_COST = 0.1              # env cost per move; the potential is expressed in these units
PLAN_NORM = 300.0            # normaliser for plan length in steps (longer plans are clipped)
CLEAR_ENTERS_CELL = True     # assumption: a rock/tree cleared by a tool is entered in that same step
PLAN_NODE_CAP = 40000        # exact-search budget per planner call
PLAN_CACHE_MAX = 100000      # planner results are memoised; cache is cleared when full

H_NONE, H_HAM, H_AXE, H_STK = 0, 1, 2, 3    # what the hand holds
LOC_HELD, LOC_ABSENT = -1, -2               # item location codes (cell index otherwise)

# ============================ appended features (updated_s[227:]) ============================
EXTRA_NAMES = [
    "map_rows_norm", "map_cols_norm",                              # 227-228
    "agent_row_norm", "agent_col_norm",                            # 229-230
    "hand_empty", "holds_hammer", "holds_axe", "holds_sticks",     # 231-234
    "hammer_on_map", "axe_on_map",                                 # 235-236
    "at_goal",                                                     # 237
    "plan_reachable", "plan_exact", "plan_steps_norm",             # 238-240
    "can_enter_N", "can_enter_S", "can_enter_W", "can_enter_E",    # 241-244
    "blocked_N", "blocked_S", "blocked_W", "blocked_E",            # 245-248
    "manh_hammer_norm", "manh_axe_norm", "manh_sticks_norm",       # 249-251
    "rock_frac", "tree_frac", "sticks_frac",                       # 252-254
]
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}
N_EXTRA = len(EXTRA_NAMES)                  # 28
N_UPDATED = SRC_DIM + N_EXTRA               # 255

_PLAN_CACHE = {}


# ============================ helpers ============================
def _mask(s, base, R, C):
    """Bitmask over the R x C map (bit index = GRID*r + c) from a 6x6 source block."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[base + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _popcount(m):
    return bin(m).count("1")


def _item_loc(held, r_val, c_val, R, C):
    if held:
        return LOC_HELD
    r, c = int(round(float(r_val))), int(round(float(c_val)))
    if 0 <= r < R and 0 <= c < C:
        return GRID * r + c
    return LOC_ABSENT


def _successors(st, R, C, static_block):
    """All states reachable in one action from st.
    st = (pos, hand, ham, axe, sticks, rock, tree, chop)."""
    pos, hand, ham, axe, sticks, rock, tree, chop = st
    r, c = divmod(pos, GRID)
    out = []

    # 1) move to a neighbour; rock needs hammer, tree needs axe (clears it)
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = GRID * nr + nc
        qb = 1 << q
        if rock & qb:
            if hand != H_HAM:
                continue
            out.append((q if CLEAR_ENTERS_CELL else pos, hand, ham, axe, sticks,
                        rock & ~qb, tree, chop))
        elif tree & qb:
            if hand != H_AXE:
                continue
            out.append((q if CLEAR_ENTERS_CELL else pos, hand, ham, axe, sticks,
                        rock, tree & ~qb, chop | qb))
        else:
            out.append((q, hand, ham, axe, sticks, rock, tree, chop))

    pb = 1 << pos
    # 2) pick up on own cell with empty hand
    if hand == H_NONE:
        if ham == pos:
            out.append((pos, H_HAM, LOC_HELD, axe, sticks, rock, tree, chop))
        if axe == pos:
            out.append((pos, H_AXE, ham, LOC_HELD, sticks, rock, tree, chop))
        if sticks & pb:
            out.append((pos, H_STK, ham, axe, sticks & ~pb, rock, tree, chop))
    # 3) drop on own cell if it is otherwise empty
    else:
        blocked = rock | tree | chop | static_block | sticks
        if not (blocked & pb) and ham != pos and axe != pos:
            if hand == H_HAM:
                out.append((pos, H_NONE, pos, axe, sticks, rock, tree, chop))
            elif hand == H_AXE:
                out.append((pos, H_NONE, ham, pos, sticks, rock, tree, chop))
            else:
                out.append((pos, H_NONE, ham, axe, sticks | pb, rock, tree, chop))
    return out


def _plan(R, C, start, static_block):
    """Exact fewest-action plan from the full task state to the house.
    Returns (steps, exact): steps = -1 if unreachable, None if the node cap was hit."""
    pos, hand, sticks = start[0], start[1], start[4]
    if hand == H_HAM and (sticks >> pos) & 1:
        return 0, True
    dist = {start: 0}
    frontier = deque([start])
    while frontier:
        st = frontier.popleft()
        d = dist[st]
        for nxt in _successors(st, R, C, static_block):
            # house: holding the hammer while standing on a sticks cell
            if nxt[1] == H_HAM and (nxt[4] >> nxt[0]) & 1:
                return d + 1, True
            if nxt in dist:
                continue
            if len(dist) >= PLAN_NODE_CAP:
                return None, False
            dist[nxt] = d + 1
            frontier.append(nxt)
    return -1, True


def _relaxed_steps(pos, hand, ham, sticks, R, C):
    """Manhattan-based estimate, used only when the exact search hits its cap.
    Ignores obstacles, so it is an approximation. Returns None if no route is plausible."""
    cells = [divmod(q, GRID) for q in range(CELLS) if (sticks >> q) & 1]
    if not cells:
        return None

    def man(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def near(q):
        return min(man(divmod(q, GRID), cell) for cell in cells)

    if hand == H_HAM:
        return near(pos)
    if ham < 0:
        return None
    drop = 1 if hand != H_NONE else 0
    return man(divmod(pos, GRID), divmod(ham, GRID)) + 1 + drop + near(ham)


def _cached_plan(R, C, state, static_block):
    key = (R, C, state, static_block)
    hit = _PLAN_CACHE.get(key)
    if hit is not None:
        return hit
    res = _plan(R, C, state, static_block)
    if len(_PLAN_CACHE) >= PLAN_CACHE_MAX:
        _PLAN_CACHE.clear()
    _PLAN_CACHE[key] = res
    return res


# ============================ public API ============================
def revise_state(s):
    """Return updated_s = concat(s[0:227], 28 task features) as float32, length 255."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(int(round(float(s[0]))), 1, GRID))
    C = int(np.clip(int(round(float(s[1]))), 1, GRID))
    ar, ac = int(round(float(s[2]))), int(round(float(s[3])))
    agent_in = (0 <= ar < R) and (0 <= ac < C)
    pos = GRID * ar + ac if agent_in else -1

    holds_h = s[6] > 0.5
    holds_a = s[9] > 0.5
    holds_s = s[10] > 0.5
    hand = H_HAM if holds_h else (H_AXE if holds_a else (H_STK if holds_s else H_NONE))
    ham = _item_loc(holds_h, s[4], s[5], R, C)
    axe = _item_loc(holds_a, s[7], s[8], R, C)

    rock = _mask(s, ROCK_BASE, R, C)
    tree = _mask(s, TREE_BASE, R, C)
    chop = _mask(s, CHOP_BASE, R, C)
    sticks = _mask(s, STICK_BASE, R, C)
    static_block = _mask(s, WHEAT_BASE, R, C) | _mask(s, BREAD_BASE, R, C)

    at_goal = agent_in and hand == H_HAM and bool((sticks >> pos) & 1)

    # ---- exact planner (with cap fallback) ----
    if agent_in:
        state = (pos, hand, ham, axe, sticks, rock, tree, chop)
        steps, exact = _cached_plan(R, C, state, static_block)
        if not exact:
            steps = _relaxed_steps(pos, hand, ham, sticks, R, C)
    else:
        steps, exact = -1, True
    plan_reachable = steps is not None and steps >= 0
    plan_steps_norm = (min(steps, PLAN_NORM) / PLAN_NORM) if plan_reachable else 1.0

    # ---- local movement, relative to the current inventory ----
    can_enter, blocked = [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if agent_in and 0 <= nr < R and 0 <= nc < C:
            b = 1 << (GRID * nr + nc)
            ok = (not (rock & b) or hand == H_HAM) and (not (tree & b) or hand == H_AXE)
            can_enter.append(float(ok))
            blocked.append(float(not ok))
        else:
            can_enter.append(0.0)
            blocked.append(0.0)

    # ---- Manhattan distances (0 if the item is held or absent) ----
    span = max(R + C - 2, 1)

    def manh_norm(loc):
        if loc < 0 or not agent_in:
            return 0.0
        r, c = divmod(loc, GRID)
        return (abs(r - ar) + abs(c - ac)) / span

    stick_cells = [q for q in range(CELLS) if (sticks >> q) & 1]
    manh_sticks = 0.0
    if stick_cells and agent_in:
        manh_sticks = min(abs(divmod(q, GRID)[0] - ar) + abs(divmod(q, GRID)[1] - ac)
                          for q in stick_cells) / span

    extra = [
        R / GRID, C / GRID,
        ar / max(R - 1, 1), ac / max(C - 1, 1),
        float(hand == H_NONE), float(hand == H_HAM), float(hand == H_AXE), float(hand == H_STK),
        float(ham >= 0), float(axe >= 0),
        float(at_goal),
        float(plan_reachable), float(exact), plan_steps_norm,
        *can_enter, *blocked,
        manh_norm(ham), manh_norm(axe), manh_sticks,
        _popcount(rock) / (R * C), _popcount(tree) / (R * C), _popcount(sticks) / (R * C),
    ]
    extra = np.asarray(extra, dtype=np.float32)
    assert extra.shape[0] == N_EXTRA

    return np.concatenate([s.astype(np.float32), extra])


def intrinsic_reward(updated_s):
    """Potential Phi(s) = -STEP_COST * (remaining steps to the house).
    Phi = 0 at the goal, Phi = -STEP_COST * PLAN_NORM when no route exists.
    Use the policy-invariant form via shaped_reward(prev, next) during training."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < N_UPDATED:
        raise ValueError(f"updated_s must come from revise_state (length {N_UPDATED})")

    ar, ac = int(round(u[2])), int(round(u[3]))
    if 0 <= ar < GRID and 0 <= ac < GRID and u[6] > 0.5 and u[STICK_BASE + GRID * ar + ac] > 0.5:
        return 0.0                                   # terminal: house built

    if u[IDX["plan_reachable"]] > 0.5:
        steps = float(round(u[IDX["plan_steps_norm"]] * PLAN_NORM))
    else:
        steps = PLAN_NORM
    return float(-STEP_COST * steps)


def shaped_reward(prev_updated_s, updated_s, gamma=0.99):
    """Policy-invariant shaping F = gamma * Phi(s') - Phi(s). Add this to the env reward."""
    return gamma * intrinsic_reward(updated_s) - intrinsic_reward(prev_updated_s)
