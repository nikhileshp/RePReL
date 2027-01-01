import numpy as np
from functools import lru_cache

# ============================================================================
# Source layout (227-dim spec). Each 6x6 block is row-major: cell (r, c) -> base + 6*r + c
# ============================================================================
SRC_DIM = 227
GRID = 6
CELLS = GRID * GRID
OFF_ROCK, OFF_TREE, OFF_CHOP = 11, 47, 83
OFF_STICK, OFF_WHEAT, OFF_BREAD = 119, 155, 191

# ============================================================================
# Rule assumptions. The planner encodes these; verify them against the environment.
# ============================================================================
MOVE_INTO_CLEARED = True   # after a rock/tree is cleared by a move, the agent enters that cell
STEP_COST = 0.1            # env cost per action; the potential is expressed in these units
GAMMA = 0.99               # discount used by the shaping term
MAX_NODES = 30000          # exact-search cap per call; beyond it a Manhattan fallback is used
UNREACH_STEPS = 150.0      # remaining steps assigned to states with no route
NORM = 150.0               # normaliser for the step-count feature

# ============================================================================
# Planner constants
# ============================================================================
HAND_NONE, HAND_HAM, HAND_AXE, HAND_STK = 0, 1, 2, 3
HELD = 36                  # item is in the agent's hand (cell indices are 0..35)
ABSENT = 37                # item does not exist on the map

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))          # N, S, W, E
A_N, A_S, A_W, A_E, A_PICK, A_DROP = range(6)
DIR_ACTS = (A_N, A_S, A_W, A_E)

# ============================================================================
# Appended features: updated_s[SRC_DIM + k]
# ============================================================================
EXTRA_NAMES = [
    "agent_row_norm", "agent_col_norm", "map_rows_norm", "map_cols_norm",
    "hand_none", "hand_hammer", "hand_axe", "hand_sticks",
    "hammer_on_ground", "axe_on_ground", "hammer_on_agent_cell", "axe_on_agent_cell",
    "on_sticks", "at_goal",
    "planner_reachable", "planner_exact", "planner_capped",
    "remaining_steps_raw", "remaining_steps_norm", "axe_useful",
    "opt_act_N", "opt_act_S", "opt_act_W", "opt_act_E", "opt_act_pick", "opt_act_drop",
    "free_N", "free_S", "free_W", "free_E",
    "clear_N", "clear_S", "clear_W", "clear_E",
    "needs_hammer_N", "needs_hammer_S", "needs_hammer_W", "needs_hammer_E",
    "needs_axe_N", "needs_axe_S", "needs_axe_W", "needs_axe_E",
    "pick_legal", "drop_legal",
    "manh_agent_hammer", "manh_agent_axe", "manh_agent_sticks", "manh_hammer_sticks",
    "rock_frac", "tree_frac", "chopped_frac", "sticks_frac", "cell_blocks_drop",
]
N_EXTRA = len(EXTRA_NAMES)
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ============================================================================
# Helpers
# ============================================================================
def _bit(m, i):
    return (m >> i) & 1


def _popcount(m):
    return bin(m).count("1")


def _manh(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _mask(s, off, R, C):
    """Bitmask over the R x C map (bit = GRID*r + c) from one 6x6 block of s."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[off + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _successors(st, R, C, static):
    """Yield (action, is_goal, next_state) for every legal action from st.
    st = (pos, hand, ham, axe, rock, tree, chop, sticks)."""
    p, h, hm, ax, rk, tr, ch, sk = st
    r, c = divmod(p, GRID)

    # moves: rock needs hammer (removed), tree needs axe (chopped)
    for act, (dr, dc) in zip(DIR_ACTS, DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = GRID * nr + nc
        b = 1 << q
        if rk & b:
            if h == HAND_HAM:
                to = q if MOVE_INTO_CLEARED else p
                yield act, False, (to, h, hm, ax, rk & ~b, tr, ch, sk)
        elif tr & b:
            if h == HAND_AXE:
                to = q if MOVE_INTO_CLEARED else p
                yield act, False, (to, h, hm, ax, rk, tr & ~b, ch | b, sk)
        elif h == HAND_HAM and (sk & b):
            yield act, True, None          # stepping onto sticks with the hammer ends the episode
        else:
            yield act, False, (q, h, hm, ax, rk, tr, ch, sk)

    pb = 1 << p
    if h == HAND_NONE:
        # pick up hammer or axe on own cell. Sticks pick-up is never useful, so it is omitted.
        if hm == p:
            yield A_PICK, False, (p, HAND_HAM, HELD, ax, rk, tr, ch, sk)
        if ax == p:
            yield A_PICK, False, (p, HAND_AXE, hm, HELD, rk, tr, ch, sk)
    else:
        # drop onto own cell only if it is otherwise empty
        blocked = (rk | tr | ch | sk | static) & pb
        if not blocked and hm != p and ax != p:
            if h == HAND_HAM:
                yield A_DROP, False, (p, HAND_NONE, p, ax, rk, tr, ch, sk)
            elif h == HAND_AXE:
                yield A_DROP, False, (p, HAND_NONE, hm, p, rk, tr, ch, sk)
            else:  # HAND_STK
                yield A_DROP, False, (p, HAND_NONE, hm, ax, rk, tr, ch, sk | pb)


@lru_cache(maxsize=200000)
def _search_cached(R, C, start, static):
    """Exact BFS over the joint task state.
    Returns (status, steps, first_action); status in {'goal', 'unreachable', 'capped'}.
    first_action is the first action of one optimal plan (-1 if none)."""
    first = {start: -1}
    frontier = [start]
    depth = 0
    while frontier:
        nxt_frontier = []
        for st in frontier:
            fa = first[st]
            for act, is_goal, nxt in _successors(st, R, C, static):
                f = fa if fa >= 0 else act
                if is_goal:
                    return "goal", depth + 1, f
                if nxt in first:
                    continue
                if len(first) >= MAX_NODES:
                    return "capped", -1, -1
                first[nxt] = f
                nxt_frontier.append(nxt)
        frontier = nxt_frontier
        depth += 1
    return "unreachable", -1, -1


def _fallback(rc, hand, ham_rc, sk_cells):
    """Manhattan estimate used only when the exact search is capped. None if no estimate."""
    if not sk_cells:
        return None
    if hand == HAND_HAM:
        return float(min(_manh(rc, k) for k in sk_cells))
    if ham_rc is None:
        return None
    pre = 1 + (1 if hand != HAND_NONE else 0)      # pick-up, plus a drop if the hand is full
    return float(_manh(rc, ham_rc) + pre + min(_manh(ham_rc, k) for k in sk_cells))


# ============================================================================
# revise_state
# ============================================================================
def revise_state(s):
    """Return updated_s = concat(s[0:227], N_EXTRA task features) as float32."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(round(s[0]), 1, GRID))
    C = int(np.clip(round(s[1]), 1, GRID))
    ar = int(np.clip(round(s[2]), 0, R - 1))
    ac = int(np.clip(round(s[3]), 0, C - 1))
    pos = GRID * ar + ac
    rc = (ar, ac)

    if s[6] > 0.5:
        hand = HAND_HAM
    elif s[9] > 0.5:
        hand = HAND_AXE
    elif s[10] > 0.5:
        hand = HAND_STK
    else:
        hand = HAND_NONE

    def _loc(row, col, held):
        if held:
            return HELD
        r, c = int(round(row)), int(round(col))
        return GRID * r + c if (0 <= r < R and 0 <= c < C) else ABSENT

    hm = _loc(s[4], s[5], hand == HAND_HAM)
    ax = _loc(s[7], s[8], hand == HAND_AXE)
    ham_ground = hm < HELD
    axe_ground = ax < HELD
    ham_rc = divmod(hm, GRID) if ham_ground else None
    axe_rc = divmod(ax, GRID) if axe_ground else None

    rk = _mask(s, OFF_ROCK, R, C)
    tr = _mask(s, OFF_TREE, R, C)
    ch = _mask(s, OFF_CHOP, R, C)
    sk = _mask(s, OFF_STICK, R, C)
    static = _mask(s, OFF_WHEAT, R, C) | _mask(s, OFF_BREAD, R, C)
    sk_cells = [divmod(k, GRID) for k in range(CELLS) if _bit(sk, k)]

    on_sticks = bool(_bit(sk, pos))
    at_goal = (hand == HAND_HAM) and on_sticks

    # ---- exact remaining plan ----
    if at_goal:
        status, steps, first = "goal", 0, -1
    else:
        status, steps, first = _search_cached(R, C, (pos, hand, hm, ax, rk, tr, ch, sk), static)
    if status == "unreachable":
        steps = None
    elif status == "capped":
        steps = _fallback(rc, hand, ham_rc, sk_cells)

    reachable = steps is not None
    d_eff = float(steps) if reachable else UNREACH_STEPS

    # ---- is the axe useful for the plan? ----
    axe_useful = 0.0
    if status == "goal" and steps > 0 and hand != HAND_AXE and axe_ground:
        st2, steps2, _ = _search_cached(R, C, (pos, hand, hm, ABSENT, rk, tr, ch, sk), static)
        if st2 == "unreachable" or (st2 == "goal" and steps2 > steps):
            axe_useful = 1.0

    # ---- local movement and tool needs (N, S, W, E) ----
    free, clear, need_h, need_a = [], [], [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            b = 1 << (GRID * nr + nc)
            is_rock = bool(rk & b)
            is_tree = bool(tr & b)
            free.append(float(not is_rock and not is_tree))
            clear.append(float((is_rock and hand == HAND_HAM) or (is_tree and hand == HAND_AXE)))
            need_h.append(float(is_rock and hand != HAND_HAM))
            need_a.append(float(is_tree and hand != HAND_AXE))
        else:
            free.append(0.0)
            clear.append(0.0)
            need_h.append(0.0)
            need_a.append(0.0)

    # ---- pick / drop legality ----
    pb = 1 << pos
    pick_legal = float(hand == HAND_NONE and (hm == pos or ax == pos))
    cell_blocks_drop = float(bool((rk | tr | ch | sk | static) & pb))
    drop_legal = float(hand != HAND_NONE and not cell_blocks_drop
                       and hm != pos and ax != pos)

    # ---- Manhattan distances (normalised) ----
    span = float(max(R + C - 2, 1))
    manh_ah = _manh(rc, ham_rc) / span if ham_ground else 0.0
    manh_aa = _manh(rc, axe_rc) / span if axe_ground else 0.0
    manh_as = min(_manh(rc, k) for k in sk_cells) / span if sk_cells else 1.0
    manh_hs = (min(_manh(ham_rc, k) for k in sk_cells) / span
               if (ham_ground and sk_cells) else 0.0)

    cells = float(R * C)
    vals = {
        "agent_row_norm": ar / max(R - 1, 1),
        "agent_col_norm": ac / max(C - 1, 1),
        "map_rows_norm": R / GRID,
        "map_cols_norm": C / GRID,
        "hand_none": float(hand == HAND_NONE),
        "hand_hammer": float(hand == HAND_HAM),
        "hand_axe": float(hand == HAND_AXE),
        "hand_sticks": float(hand == HAND_STK),
        "hammer_on_ground": float(ham_ground),
        "axe_on_ground": float(axe_ground),
        "hammer_on_agent_cell": float(hm == pos),
        "axe_on_agent_cell": float(ax == pos),
        "on_sticks": float(on_sticks),
        "at_goal": float(at_goal),
        "planner_reachable": float(reachable),
        "planner_exact": float(status in ("goal", "unreachable")),
        "planner_capped": float(status == "capped"),
        "remaining_steps_raw": d_eff,
        "remaining_steps_norm": min(d_eff, NORM) / NORM,
        "axe_useful": axe_useful,
        "opt_act_N": float(first == A_N),
        "opt_act_S": float(first == A_S),
        "opt_act_W": float(first == A_W),
        "opt_act_E": float(first == A_E),
        "opt_act_pick": float(first == A_PICK),
        "opt_act_drop": float(first == A_DROP),
        "free_N": free[0], "free_S": free[1], "free_W": free[2], "free_E": free[3],
        "clear_N": clear[0], "clear_S": clear[1], "clear_W": clear[2], "clear_E": clear[3],
        "needs_hammer_N": need_h[0], "needs_hammer_S": need_h[1],
        "needs_hammer_W": need_h[2], "needs_hammer_E": need_h[3],
        "needs_axe_N": need_a[0], "needs_axe_S": need_a[1],
        "needs_axe_W": need_a[2], "needs_axe_E": need_a[3],
        "pick_legal": pick_legal,
        "drop_legal": drop_legal,
        "manh_agent_hammer": manh_ah,
        "manh_agent_axe": manh_aa,
        "manh_agent_sticks": manh_as,
        "manh_hammer_sticks": manh_hs,
        "rock_frac": _popcount(rk) / cells,
        "tree_frac": _popcount(tr) / cells,
        "chopped_frac": _popcount(ch) / cells,
        "sticks_frac": _popcount(sk) / cells,
        "cell_blocks_drop": cell_blocks_drop,
    }
    extra = np.array([vals[n] for n in EXTRA_NAMES], dtype=np.float64)
    assert extra.shape[0] == N_EXTRA
    return np.concatenate([s, extra]).astype(np.float32)


# ============================================================================
# intrinsic_reward
# ============================================================================
def _potential(updated_s):
    """Phi(s) = -STEP_COST * remaining_steps(s). Phi = 0 at the terminal state."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("updated_s must come from revise_state")
    ar = int(np.clip(round(u[2]), 0, GRID - 1))
    ac = int(np.clip(round(u[3]), 0, GRID - 1))
    # terminal check from source dims: holding the hammer while standing on a sticks cell
    if u[6] > 0.5 and u[OFF_STICK + GRID * ar + ac] > 0.5:
        return 0.0
    return -STEP_COST * float(u[IDX["remaining_steps_raw"]])


def intrinsic_reward(updated_s, prev_updated_s=None, gamma=GAMMA):
    """Policy-invariant potential-based shaping.
    With prev_updated_s (recommended for training):
        r_shape = gamma * Phi(updated_s) - Phi(prev_updated_s)
    Add r_shape to the environment reward at each step. Pass the post-step state
    as updated_s, so a winning step gives Phi = 0.

    Without prev_updated_s, returns the potential Phi(updated_s) itself. Using that
    directly as a per-step reward is not policy-invariant."""
    phi_next = _potential(updated_s)
    if prev_updated_s is None:
        return float(phi_next)
    return float(gamma * phi_next - _potential(prev_updated_s))
