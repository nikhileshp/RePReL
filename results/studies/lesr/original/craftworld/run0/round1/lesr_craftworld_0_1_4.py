import numpy as np
from collections import deque
from functools import lru_cache

# ----------------------------------------------------------------------------
# Source layout (227-dim spec). Each 6x6 block is row-major: (r, c) -> base + 6*r + c
# ----------------------------------------------------------------------------
SRC_DIM = 227
GRID = 6
ROCK_BASE, TREE_BASE, CHOP_BASE = 11, 47, 83
STICK_BASE, WHEAT_BASE, BREAD_BASE = 119, 155, 191

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
STEP_COST = 0.1            # environment cost per action
D_MAX = 200                # cap and normaliser for remaining-step estimates
MANH_MAX = 10.0            # largest Manhattan distance on a 6x6 map
PLAN_NODE_CAP = 30000      # exact-search budget per state (fallback beyond this)
GAMMA = 0.99

HAND_NONE, HAND_HAMMER, HAND_AXE, HAND_STICKS = 0, 1, 2, 3
HELD = -1                  # item location when carried by the agent
ABSENT = -2                # item location when the item does not exist
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # N, S, W, E
ST_FOUND, ST_UNREACHABLE, ST_CAPPED = 1, 0, -1

# ----------------------------------------------------------------------------
# Appended features (updated_s index = SRC_DIM + position in this list)
# ----------------------------------------------------------------------------
EXTRA_NAMES = [
    "agent_row_norm", "agent_col_norm",
    "hand_empty", "hand_hammer", "hand_axe", "hand_sticks",
    "hammer_on_map", "axe_on_map", "axe_shortens_plan",
    "dist_norm", "dist_exact", "reachable", "goal_reached",
    "manh_agent_hammer", "manh_agent_sticks", "manh_hammer_sticks", "manh_agent_axe",
    "move_ok_N", "move_ok_S", "move_ok_W", "move_ok_E",
    "clearable_N", "clearable_S", "clearable_W", "clearable_E",
    "on_hammer_cell", "on_axe_cell", "on_sticks_cell",
    "rock_frac", "tree_frac", "chop_frac", "sticks_frac", "static_frac",
]
N_EXTRA = len(EXTRA_NAMES)
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _bit(m, i):
    return (m >> i) & 1


def _popcount(m):
    return bin(m).count("1")


def _mh(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _mask(s, base, R, C):
    """Bitmask over cells (6*r + c) of one 6x6 block, restricted to the R x C map."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[base + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _item_loc(row, col, held, R, C):
    if held:
        return HELD
    r, c = int(round(row)), int(round(col))
    if 0 <= r < R and 0 <= c < C:
        return GRID * r + c
    return ABSENT


@lru_cache(maxsize=1 << 16)
def _plan(R, C, pos, hand, ham, ax, rock, tree, chop, sticks, static):
    """Exact fewest-action plan to the house under the task rules.

    Actions modelled: move N/S/W/E; clear a rock (hammer in hand) or chop a
    tree (axe in hand), agent stays in place; pick up hammer/axe/sticks on own
    cell with empty hand; drop a carried item on an empty cell (no rock, tree,
    chopped tree, sticks, wheat, bread, or other item). Stepping onto a sticks
    cell while holding the hammer ends the episode.

    Returns (steps, status): status ST_FOUND, ST_UNREACHABLE, or ST_CAPPED.
    """
    if hand == HAND_HAMMER and (sticks >> pos) & 1:
        return 0, ST_FOUND

    start = (pos, hand, ham, ax, rock, tree, chop, sticks)
    dist = {start: 0}
    queue = deque([start])

    while queue:
        st = queue.popleft()
        p, h, hm, a, rk, tr, ch, sk = st
        d = dist[st]
        r, c = divmod(p, GRID)
        succ = []

        # 1) movement and clearing
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < R and 0 <= nc < C):
                continue
            q = GRID * nr + nc
            qb = 1 << q
            if rk & qb:                              # rock: needs hammer, removed
                if h == HAND_HAMMER:
                    succ.append((p, h, hm, a, rk & ~qb, tr, ch, sk))
            elif tr & qb:                            # tree: needs axe, chopped
                if h == HAND_AXE:
                    succ.append((p, h, hm, a, rk, tr & ~qb, ch | qb, sk))
            else:                                    # walkable cell
                if h == HAND_HAMMER and (sk & qb):
                    return d + 1, ST_FOUND           # house built
                succ.append((q, h, hm, a, rk, tr, ch, sk))

        # 2) pick up on own cell (hand empty) / 3) drop (hand full)
        pb = 1 << p
        if h == HAND_NONE:
            if hm == p:
                succ.append((p, HAND_HAMMER, HELD, a, rk, tr, ch, sk))
            if a == p:
                succ.append((p, HAND_AXE, hm, HELD, rk, tr, ch, sk))
            if sk & pb:
                succ.append((p, HAND_STICKS, hm, a, rk, tr, ch, sk & ~pb))
        else:
            occupied = (rk | tr | ch | static | sk) & pb or hm == p or a == p
            if not occupied:
                if h == HAND_HAMMER:
                    succ.append((p, HAND_NONE, p, a, rk, tr, ch, sk))
                elif h == HAND_AXE:
                    succ.append((p, HAND_NONE, hm, p, rk, tr, ch, sk))
                else:
                    succ.append((p, HAND_NONE, hm, a, rk, tr, ch, sk | pb))

        for nxt in succ:
            if nxt not in dist:
                if len(dist) >= PLAN_NODE_CAP:
                    return -1, ST_CAPPED
                dist[nxt] = d + 1
                queue.append(nxt)

    return -1, ST_UNREACHABLE


def _fallback_steps(ar, ac, hand, ham, stick_cells):
    """Manhattan-based estimate used only when the exact search is capped."""
    if not stick_cells:
        return None
    if hand == HAND_HAMMER:
        return min(_mh((ar, ac), sc) for sc in stick_cells)
    if ham < 0:
        return None
    hr, hc = divmod(ham, GRID)
    to_sticks = min(_mh((hr, hc), sc) for sc in stick_cells)
    drop = 1 if hand != HAND_NONE else 0
    return _mh((ar, ac), (hr, hc)) + 1 + drop + to_sticks


# ----------------------------------------------------------------------------
# revise_state
# ----------------------------------------------------------------------------
def revise_state(s):
    """Return updated_s = [227 source dims] + [N_EXTRA task features]."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] < SRC_DIM:
        raise ValueError(f"expected at least {SRC_DIM} source dims, got {s.shape[0]}")
    s = s[:SRC_DIM]

    R = int(np.clip(round(s[0]), 1, GRID))
    C = int(np.clip(round(s[1]), 1, GRID))
    ar = int(np.clip(round(s[2]), 0, R - 1))
    ac = int(np.clip(round(s[3]), 0, C - 1))
    pos = GRID * ar + ac

    if s[6] > 0.5:
        hand = HAND_HAMMER
    elif s[9] > 0.5:
        hand = HAND_AXE
    elif s[10] > 0.5:
        hand = HAND_STICKS
    else:
        hand = HAND_NONE

    rock = _mask(s, ROCK_BASE, R, C)
    tree = _mask(s, TREE_BASE, R, C)
    chop = _mask(s, CHOP_BASE, R, C)
    sticks = _mask(s, STICK_BASE, R, C)
    static = _mask(s, WHEAT_BASE, R, C) | _mask(s, BREAD_BASE, R, C)

    ham = _item_loc(s[4], s[5], hand == HAND_HAMMER, R, C)
    ax = _item_loc(s[7], s[8], hand == HAND_AXE, R, C)

    stick_cells = [divmod(GRID * r + c, GRID) for r in range(R) for c in range(C)
                   if (sticks >> (GRID * r + c)) & 1]
    on_sticks = bool((sticks >> pos) & 1)
    goal = hand == HAND_HAMMER and on_sticks

    # ---- exact remaining steps (with fallback) ----
    if goal:
        steps, status = 0, ST_FOUND
    else:
        steps, status = _plan(R, C, pos, hand, ham, ax, rock, tree, chop, sticks, static)

    exact = 1.0
    if status == ST_CAPPED:
        exact = 0.0
        est = _fallback_steps(ar, ac, hand, ham, stick_cells)
        steps = est if est is not None else None
    elif status == ST_UNREACHABLE:
        steps = None

    reachable = steps is not None
    if reachable:
        dist_norm = min(steps, D_MAX) / D_MAX
    else:
        dist_norm = 1.0

    # ---- does the axe on the ground shorten the plan? ----
    axe_shortens = 0.0
    if (status == ST_FOUND and not goal and ax >= 0
            and hand != HAND_AXE and tree != 0):
        s_noaxe, st_noaxe = _plan(R, C, pos, hand, ham, ABSENT,
                                  rock, tree, chop, sticks, static)
        if st_noaxe == ST_UNREACHABLE or (st_noaxe == ST_FOUND and s_noaxe > steps):
            axe_shortens = 1.0

    # ---- Manhattan features ----
    hcell = divmod(ham, GRID) if ham >= 0 else None
    acell = divmod(ax, GRID) if ax >= 0 else None
    manh_ah = _mh((ar, ac), hcell) / MANH_MAX if hcell else 0.0
    manh_as = min(_mh((ar, ac), sc) for sc in stick_cells) / MANH_MAX if stick_cells else 1.0
    manh_hs = min(_mh(hcell, sc) for sc in stick_cells) / MANH_MAX if (hcell and stick_cells) else 0.0
    manh_aa = _mh((ar, ac), acell) / MANH_MAX if acell else 0.0

    # ---- local movement features ----
    move_ok, clearable = [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            q = GRID * nr + nc
            move_ok.append(float(not (rock >> q) & 1 and not (tree >> q) & 1))
            clearable.append(float(((rock >> q) & 1 and hand == HAND_HAMMER)
                                   or ((tree >> q) & 1 and hand == HAND_AXE)))
        else:
            move_ok.append(0.0)
            clearable.append(0.0)

    cells = float(R * C)
    extra = np.array([
        ar / (R - 1) if R > 1 else 0.0,
        ac / (C - 1) if C > 1 else 0.0,
        float(hand == HAND_NONE),
        float(hand == HAND_HAMMER),
        float(hand == HAND_AXE),
        float(hand == HAND_STICKS),
        float(ham >= 0),
        float(ax >= 0),
        axe_shortens,
        dist_norm,
        exact,
        float(reachable),
        float(goal),
        manh_ah, manh_as, manh_hs, manh_aa,
        *move_ok,
        *clearable,
        float(ham == pos),
        float(ax == pos),
        float(on_sticks),
        _popcount(rock) / cells,
        _popcount(tree) / cells,
        _popcount(chop) / cells,
        _popcount(sticks) / cells,
        _popcount(static) / cells,
    ], dtype=np.float32)

    assert extra.shape[0] == N_EXTRA
    return np.concatenate([s.astype(np.float32), extra])


# ----------------------------------------------------------------------------
# intrinsic_reward
# ----------------------------------------------------------------------------
def potential(updated_s):
    """Phi(s) = -STEP_COST * (remaining steps to the house).
    Phi = 0 at the terminal goal state; unreachable states get D_MAX steps."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("updated_s must come from revise_state")

    # goal check from source dims: holding the hammer while standing on sticks
    ar, ac = int(round(u[2])), int(round(u[3]))
    if (u[6] > 0.5 and 0 <= ar < GRID and 0 <= ac < GRID
            and u[STICK_BASE + GRID * ar + ac] > 0.5):
        return 0.0

    if u[IDX["reachable"]] < 0.5:
        steps = D_MAX
    else:
        steps = int(round(u[IDX["dist_norm"]] * D_MAX))
    return float(-STEP_COST * steps)


def intrinsic_reward(updated_s, prev_updated_s=None, gamma=GAMMA):
    """Policy-invariant potential-based shaping:
        r_shape = gamma * Phi(updated_s) - Phi(prev_updated_s)
    Add r_shape to the environment reward at each step.

    If prev_updated_s is None, returns the potential Phi(updated_s) itself.
    Use that only to initialise the difference, not as a per-step reward.
    """
    phi_next = potential(updated_s)
    if prev_updated_s is None:
        return phi_next
    return float(gamma * phi_next - potential(prev_updated_s))
