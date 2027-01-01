import numpy as np
from collections import deque
from functools import lru_cache

# ============================================================================
# Source layout (227-dim spec). A 6x6 block is row-major: cell (r, c) -> base + 6*r + c
# ============================================================================
SRC_DIM = 227
GRID = 6
OFF_ROCK, OFF_TREE, OFF_CHOP = 11, 47, 83
OFF_STICK, OFF_WHEAT, OFF_BREAD = 119, 155, 191

# ============================================================================
# Assumptions. Flip CLEAR_MOVES_AGENT if the environment leaves the agent in place
# after a rock is removed or a tree is chopped.
# ============================================================================
STEP_COST = 0.1
GAMMA = 0.99
CLEAR_MOVES_AGENT = True      # agent steps into the cell it just cleared
MAX_NODES = 40000             # planner budget per state
NORM_STEPS = 72.0             # normaliser and cap for remaining steps
UNREACH_STEPS = 72.0          # potential distance used when no plan exists

# ============================================================================
# Planner constants
# ============================================================================
HAND_NONE, HAND_HAM, HAND_AXE, HAND_STK = 0, 1, 2, 3
LOC_HELD = GRID * GRID        # 36: item is in the agent's hand
LOC_NONE = GRID * GRID + 1    # 37: item does not exist on the map
ACT_N, ACT_S, ACT_W, ACT_E, ACT_PICK, ACT_DROP = range(6)
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E (same order as ACT_N..ACT_E)
ST_GOAL, ST_DEAD, ST_CAP = "goal", "dead", "cap"

# ============================================================================
# Appended features: updated_s[SRC_DIM + i] == revise_state extra feature i
# ============================================================================
EXTRA_NAMES = [
    "agent_row_norm", "agent_col_norm", "map_rows_norm", "map_cols_norm",
    "hand_none", "hand_hammer", "hand_axe", "hand_sticks",
    "hammer_on_ground", "axe_on_ground", "on_hammer_cell", "on_axe_cell",
    "on_sticks_cell", "goal_ready",
    "planner_exact", "planner_reachable", "planner_capped", "remaining_norm",
    "opt_act_N", "opt_act_S", "opt_act_W", "opt_act_E", "opt_act_pick", "opt_act_drop",
    "enter_ok_N", "enter_ok_S", "enter_ok_W", "enter_ok_E",
    "need_hammer_N", "need_hammer_S", "need_hammer_W", "need_hammer_E",
    "need_axe_N", "need_axe_S", "need_axe_W", "need_axe_E",
    "manh_agent_hammer", "manh_agent_axe", "manh_agent_sticks", "manh_hammer_sticks",
    "rock_frac", "tree_frac", "chopped_frac", "sticks_frac",
]
N_EXTRA = len(EXTRA_NAMES)                       # 44
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ============================================================================
# Helpers
# ============================================================================
def _mask(s, off, R, C):
    """Bitmask (bit = 6*r + c) of one 6x6 source block, limited to the R x C map."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[off + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _item_loc(row, col, held, R, C):
    if held:
        return LOC_HELD
    if row < 0 or col < 0:
        return LOC_NONE
    r, c = int(round(row)), int(round(col))
    if 0 <= r < R and 0 <= c < C:
        return GRID * r + c
    return LOC_NONE


def _man(a, b):
    """Manhattan distance between two cell indices."""
    return abs(a // GRID - b // GRID) + abs(a % GRID - b % GRID)


# ============================================================================
# Exact planner over the joint task state
# State = (pos, hand, hammer_loc, axe_loc, rock, tree, chopped, sticks)
# ============================================================================
def _expand(st, R, C, static):
    """All legal actions from st. Returns a list of (action, next_state, is_goal)."""
    p, h, hl, al, rk, tr, ch, sk = st
    r, c = divmod(p, GRID)
    out = []

    # Movement, including clearing a rock (hammer) or a tree (axe)
    for act, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = GRID * nr + nc
        b = 1 << q
        if rk & b:                                     # rock: needs the hammer
            if h == HAND_HAM:
                np_ = q if CLEAR_MOVES_AGENT else p
                out.append((act, (np_, h, hl, al, rk & ~b, tr, ch, sk), False))
        elif tr & b:                                   # tree: needs the axe, becomes chopped
            if h == HAND_AXE:
                np_ = q if CLEAR_MOVES_AGENT else p
                out.append((act, (np_, h, hl, al, rk, tr & ~b, ch | b, sk), False))
        elif h == HAND_HAM and (sk & b):               # hammer onto sticks: episode ends
            out.append((act, None, True))
        else:                                          # free cell (wheat/bread do not block movement)
            out.append((act, (q, h, hl, al, rk, tr, ch, sk), False))

    bp = 1 << p
    if h == HAND_NONE:
        # Pick up on own cell with an empty hand
        if hl == p:
            out.append((ACT_PICK, (p, HAND_HAM, LOC_HELD, al, rk, tr, ch, sk), False))
        if al == p:
            out.append((ACT_PICK, (p, HAND_AXE, hl, LOC_HELD, rk, tr, ch, sk), False))
        if sk & bp:
            out.append((ACT_PICK, (p, HAND_STK, hl, al, rk, tr, ch, sk & ~bp), False))
    else:
        # Drop on own cell if it is otherwise empty
        blocked = (rk | tr | ch | sk | static) & bp
        if not blocked and hl != p and al != p:
            if h == HAND_HAM:
                nxt = (p, HAND_NONE, p, al, rk, tr, ch, sk)
            elif h == HAND_AXE:
                nxt = (p, HAND_NONE, hl, p, rk, tr, ch, sk)
            else:
                nxt = (p, HAND_NONE, hl, al, rk, tr, ch, sk | bp)
            out.append((ACT_DROP, nxt, False))
    return out


@lru_cache(maxsize=50000)
def _plan(R, C, start, static):
    """Exact BFS. Returns (steps, first_action, status).
    status: ST_GOAL (steps is exact), ST_DEAD (goal unreachable), ST_CAP (budget hit)."""
    pos, hand, sk = start[0], start[1], start[7]
    if hand == HAND_HAM and (sk >> pos) & 1:
        return 0, -1, ST_GOAL

    info = {start: (-1, 0)}          # state -> (first action from root, depth)
    queue = deque([start])
    while queue:
        st = queue.popleft()
        first, d = info[st]
        for act, nxt, is_goal in _expand(st, R, C, static):
            f = first if first >= 0 else act
            if is_goal:
                return d + 1, f, ST_GOAL      # BFS order makes this the minimum
            if nxt in info:
                continue
            if len(info) >= MAX_NODES:
                return -1, -1, ST_CAP
            info[nxt] = (f, d + 1)
            queue.append(nxt)
    return -1, -1, ST_DEAD


def _fallback(pos, hand, hl, sk):
    """Manhattan estimate, used only when the exact planner hits its budget.
    Ignores rocks and trees, so it is an approximation. Returns None if no estimate exists."""
    cells = [k for k in range(GRID * GRID) if (sk >> k) & 1]
    if not cells:
        return None
    if hand == HAND_HAM:
        return float(min(_man(pos, k) for k in cells))
    if hl >= LOC_HELD:                         # hammer absent
        return None
    pre = 1 + (1 if hand != HAND_NONE else 0)  # pick up (+ drop if the hand is full)
    return float(_man(pos, hl) + pre + min(_man(hl, k) for k in cells))


# ============================================================================
# revise_state
# ============================================================================
def revise_state(s):
    """Return updated_s = concat(s[0:227], N_EXTRA task features), float32."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(round(s[0]), 1, GRID))
    C = int(np.clip(round(s[1]), 1, GRID))
    ar, ac = int(round(s[2])), int(round(s[3]))
    in_map = 0 <= ar < R and 0 <= ac < C
    pos = GRID * ar + ac if in_map else -1

    if s[6] > 0.5:
        hand = HAND_HAM
    elif s[9] > 0.5:
        hand = HAND_AXE
    elif s[10] > 0.5:
        hand = HAND_STK
    else:
        hand = HAND_NONE

    rock = _mask(s, OFF_ROCK, R, C)
    tree = _mask(s, OFF_TREE, R, C)
    chop = _mask(s, OFF_CHOP, R, C)
    sk = _mask(s, OFF_STICK, R, C)
    static = _mask(s, OFF_WHEAT, R, C) | _mask(s, OFF_BREAD, R, C)   # block drops only

    hl = _item_loc(s[4], s[5], hand == HAND_HAM, R, C)
    al = _item_loc(s[7], s[8], hand == HAND_AXE, R, C)

    # ---- exact remaining steps ----
    if in_map:
        steps, first, status = _plan(R, C, (pos, hand, hl, al, rock, tree, chop, sk), static)
    else:
        steps, first, status = -1, -1, ST_DEAD

    remaining = None
    if status == ST_GOAL:
        remaining = float(steps)
    elif status == ST_CAP:
        remaining = _fallback(pos, hand, hl, sk) if in_map else None

    reachable = remaining is not None
    rem_norm = min(remaining, NORM_STEPS) / NORM_STEPS if reachable else 1.0

    # ---- optimal first action (one-hot) ----
    opt = [0.0] * 6
    if status == ST_GOAL and steps > 0 and first >= 0:
        opt[first] = 1.0

    # ---- positional facts ----
    ham_ground = hl < LOC_HELD
    axe_ground = al < LOC_HELD
    on_sticks = in_map and bool((sk >> pos) & 1)
    span = max(R + C - 2, 1)
    stk_cells = [k for k in range(GRID * GRID) if (sk >> k) & 1]

    manh_ah = _man(pos, hl) / span if (in_map and ham_ground) else 0.0
    manh_aa = _man(pos, al) / span if (in_map and axe_ground) else 0.0
    manh_as = min(_man(pos, k) for k in stk_cells) / span if (in_map and stk_cells) else 1.0
    manh_hs = min(_man(hl, k) for k in stk_cells) / span if (ham_ground and stk_cells) else 0.0

    # ---- local moves: enterable now, and which tool a neighbour needs ----
    enter_ok, need_h, need_a = [], [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if in_map and 0 <= nr < R and 0 <= nc < C:
            b = 1 << (GRID * nr + nc)
            is_rock = bool(rock & b)
            is_tree = bool(tree & b)
            ok = (not is_rock and not is_tree) or (is_rock and hand == HAND_HAM) \
                or (is_tree and hand == HAND_AXE)
            enter_ok.append(float(ok))
            need_h.append(float(is_rock and hand != HAND_HAM))
            need_a.append(float(is_tree and hand != HAND_AXE))
        else:  # wall or off-map: all zero
            enter_ok.append(0.0)
            need_h.append(0.0)
            need_a.append(0.0)

    def frac(m):
        return bin(m).count("1") / (GRID * GRID)

    arn = ar / (R - 1) if (in_map and R > 1) else 0.0
    acn = ac / (C - 1) if (in_map and C > 1) else 0.0

    vals = {
        "agent_row_norm": arn,
        "agent_col_norm": acn,
        "map_rows_norm": R / GRID,
        "map_cols_norm": C / GRID,
        "hand_none": float(hand == HAND_NONE),
        "hand_hammer": float(hand == HAND_HAM),
        "hand_axe": float(hand == HAND_AXE),
        "hand_sticks": float(hand == HAND_STK),
        "hammer_on_ground": float(ham_ground),
        "axe_on_ground": float(axe_ground),
        "on_hammer_cell": float(in_map and hl == pos),
        "on_axe_cell": float(in_map and al == pos),
        "on_sticks_cell": float(on_sticks),
        "goal_ready": float(on_sticks and hand == HAND_HAM),
        "planner_exact": float(status in (ST_GOAL, ST_DEAD)),
        "planner_reachable": float(reachable),
        "planner_capped": float(status == ST_CAP),
        "remaining_norm": rem_norm,
        "opt_act_N": opt[ACT_N],
        "opt_act_S": opt[ACT_S],
        "opt_act_W": opt[ACT_W],
        "opt_act_E": opt[ACT_E],
        "opt_act_pick": opt[ACT_PICK],
        "opt_act_drop": opt[ACT_DROP],
        "enter_ok_N": enter_ok[0], "enter_ok_S": enter_ok[1],
        "enter_ok_W": enter_ok[2], "enter_ok_E": enter_ok[3],
        "need_hammer_N": need_h[0], "need_hammer_S": need_h[1],
        "need_hammer_W": need_h[2], "need_hammer_E": need_h[3],
        "need_axe_N": need_a[0], "need_axe_S": need_a[1],
        "need_axe_W": need_a[2], "need_axe_E": need_a[3],
        "manh_agent_hammer": manh_ah,
        "manh_agent_axe": manh_aa,
        "manh_agent_sticks": manh_as,
        "manh_hammer_sticks": manh_hs,
        "rock_frac": frac(rock),
        "tree_frac": frac(tree),
        "chopped_frac": frac(chop),
        "sticks_frac": frac(sk),
    }
    extra = np.array([vals[n] for n in EXTRA_NAMES], dtype=np.float64)
    return np.concatenate([s, extra]).astype(np.float32)


# ============================================================================
# intrinsic_reward
# ============================================================================
def _as_updated(u):
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    if u.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("updated_s must come from revise_state")
    return u


def _at_goal_src(u):
    """Terminal check from source dims: holding the hammer while standing on a sticks cell."""
    ar, ac = int(round(u[2])), int(round(u[3]))
    if not (0 <= ar < GRID and 0 <= ac < GRID):
        return False
    return bool(u[6] > 0.5 and u[OFF_STICK + GRID * ar + ac] > 0.5)


def _potential(u):
    """Phi(s) = -STEP_COST * remaining_steps(s). Phi = 0 at the terminal goal."""
    if _at_goal_src(u):
        return 0.0
    if u[IDX["planner_reachable"]] < 0.5:
        steps = UNREACH_STEPS
    else:
        steps = round(u[IDX["remaining_norm"]] * NORM_STEPS)
    return -STEP_COST * float(steps)


def intrinsic_reward(updated_s, prev_updated_s=None, gamma=GAMMA):
    """Intrinsic reward for the task.

    Recommended call (policy-invariant shaping):
        r_int = intrinsic_reward(updated_s, prev_updated_s)
              = gamma * Phi(updated_s) - Phi(prev_updated_s)
    Add r_int to the environment reward at each step. Shaping of this form
    does not change the optimal policy.

    Called with a single argument, the function returns Phi(updated_s) itself.
    That is a state potential, not a per-step reward, and it is not
    policy-invariant. Use it only if you deliberately want a state-based bonus.
    """
    u = _as_updated(updated_s)
    phi_next = _potential(u)
    if prev_updated_s is None:
        return float(phi_next)
    prev = _as_updated(prev_updated_s)
    return float(gamma * phi_next - _potential(prev))
