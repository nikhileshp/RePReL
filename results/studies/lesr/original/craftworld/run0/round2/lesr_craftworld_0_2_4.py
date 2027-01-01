import numpy as np
from collections import deque
from functools import lru_cache

# ============================================================================
# Source layout (227-dim spec). Each 6x6 block is row-major: (r, c) -> base + 6*r + c
# ============================================================================
SRC_DIM = 227
GRID = 6
CELLS = GRID * GRID
OFF_ROCK, OFF_TREE, OFF_CHOP, OFF_STICK = 11, 47, 83, 119
OFF_WHEAT, OFF_BREAD = 155, 191

# ============================================================================
# Rule assumptions. The spec does not say these explicitly; flip them if the env differs.
# ============================================================================
MOVE_INTO_CLEARED = True    # clearing a rock/tree also moves the agent onto that cell
STATIC_BLOCKS_DROP = True   # wheat, bread and chopped trees make a cell non-empty for drops

# ============================================================================
# Constants
# ============================================================================
STEP_COST = 0.1
GAMMA = 0.99
DEAD_STEPS = 200.0          # potential distance for states from which the house is unreachable
MAX_NODES = 100000          # exact-search budget per state; beyond it a Manhattan bound is used
MANH_NORM = 10.0            # largest Manhattan distance on a 6x6 map

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))              # N, S, W, E
A_N, A_S, A_W, A_E, A_PICK_H, A_PICK_A, A_PICK_S, A_DROP = range(8)
HAND_NONE, HAND_HAM, HAND_AXE, HAND_STK = 0, 1, 2, 3
HELD = 36                   # item location: in the agent's hand
ABSENT = 37                 # item location: not on the map

# ============================================================================
# Appended features: updated_s[SRC_DIM + k]
# ============================================================================
DIR_NAMES = ("N", "S", "W", "E")
CAN_NAMES = tuple(f"can_move_{d}" for d in DIR_NAMES)
CLEAR_NAMES = tuple(f"clear_now_{d}" for d in DIR_NAMES)
TOOL_NAMES = tuple(f"needs_tool_{d}" for d in DIR_NAMES)
OPT_NAMES = ("opt_N", "opt_S", "opt_W", "opt_E",
             "opt_pick_hammer", "opt_pick_axe", "opt_pick_sticks", "opt_drop")
EXTRA_NAMES = (
    ("agent_row_norm", "agent_col_norm", "map_rows_norm", "map_cols_norm",
     "hand_empty", "hand_hammer", "hand_axe", "hand_sticks",
     "hammer_on_ground", "axe_on_ground", "hammer_under_agent", "axe_under_agent",
     "on_sticks_cell", "goal_reached",
     "phase_fetch_hammer", "phase_carry_hammer", "phase_done")
    + CAN_NAMES + CLEAR_NAMES + TOOL_NAMES + OPT_NAMES
    + ("planner_exact", "planner_capped", "planner_dead",
       "remaining_norm", "hammer_manh_norm", "sticks_manh_norm",
       "rock_frac", "tree_frac", "chopped_frac", "sticks_frac")
)
N_EXTRA = len(EXTRA_NAMES)
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ============================================================================
# Helpers
# ============================================================================
def _mask(s, base, R, C):
    """Bitmask over cells (bit = 6*r + c) of one 6x6 block, restricted to the R x C map."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[base + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _cells(mask):
    return [divmod(q, GRID) for q in range(CELLS) if (mask >> q) & 1]


def _popcount(m):
    return bin(m).count("1")


def _manh(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _item_loc(row, col, R, C):
    if row < 0 or col < 0:
        return ABSENT
    r, c = int(round(row)), int(round(col))
    if 0 <= r < R and 0 <= c < C:
        return GRID * r + c
    return ABSENT


def _as_vector(x):
    u = np.asarray(x, dtype=np.float64).reshape(-1)
    if u.shape[0] != SRC_DIM + N_EXTRA:
        raise ValueError(f"updated_s must come from revise_state (length {SRC_DIM + N_EXTRA})")
    return u


# ============================================================================
# Exact planner over the full task state
# state = (pos, hand, hammer_loc, axe_loc, rock, tree, chopped, sticks)
# ============================================================================
def _successors(st, R, C, block):
    """Yield (action, next_state, is_goal) for every legal action from st."""
    p, h, hm, ax, rk, tr, ch, sk = st
    r, c = divmod(p, GRID)
    out = []

    # moves, clearing rocks (hammer) and trees (axe)
    for (dr, dc), act in zip(DIRS, (A_N, A_S, A_W, A_E)):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = GRID * nr + nc
        b = 1 << q
        to = q if MOVE_INTO_CLEARED else p
        if rk & b:                                        # rock: needs hammer
            if h == HAND_HAM:
                out.append((act, (to, h, hm, ax, rk & ~b, tr, ch, sk), False))
        elif tr & b:                                      # tree: needs axe, becomes chopped
            if h == HAND_AXE:
                out.append((act, (to, h, hm, ax, rk, tr & ~b, ch | b, sk), False))
        elif h == HAND_HAM and (sk & b):                  # hammer onto sticks: house built
            out.append((act, None, True))
        else:                                             # free cell (items do not block)
            out.append((act, (q, h, hm, ax, rk, tr, ch, sk), False))

    bp = 1 << p
    if h == HAND_NONE:
        # pick up the item on the agent's own cell with an empty hand
        if hm == p:
            out.append((A_PICK_H, (p, HAND_HAM, HELD, ax, rk, tr, ch, sk), False))
        if ax == p:
            out.append((A_PICK_A, (p, HAND_AXE, hm, HELD, rk, tr, ch, sk), False))
        if sk & bp:
            out.append((A_PICK_S, (p, HAND_STK, hm, ax, rk, tr, ch, sk & ~bp), False))
    else:
        # drop the held item on the own cell if it is otherwise empty
        blocked = (rk | tr | ch | sk) & bp
        if STATIC_BLOCKS_DROP:
            blocked |= block & bp
        if not blocked and hm != p and ax != p:
            if h == HAND_HAM:
                nxt = (p, HAND_NONE, p, ax, rk, tr, ch, sk)
            elif h == HAND_AXE:
                nxt = (p, HAND_NONE, hm, p, rk, tr, ch, sk)
            else:
                nxt = (p, HAND_NONE, hm, ax, rk, tr, ch, sk | bp)
            out.append((A_DROP, nxt, False))
    return out


@lru_cache(maxsize=100000)
def _plan(R, C, state, block):
    """Breadth-first search. Returns (steps, first_action, status):
       status 'found': steps is the exact minimum, first_action starts one optimal plan
       status 'dead' : the house is unreachable
       status 'cap'  : MAX_NODES reached, result unknown
    """
    pos, hand = state[0], state[1]
    if hand == HAND_HAM and (state[7] >> pos) & 1:
        return 0, -1, "found"

    first = {state: -1}
    frontier = [state]
    depth = 0
    while frontier:
        depth += 1
        nxt_frontier = []
        for st in frontier:
            fa = first[st]
            for act, nxt, is_goal in _successors(st, R, C, block):
                f = fa if fa >= 0 else act
                if is_goal:
                    return depth, f, "found"
                if nxt not in first:
                    if len(first) >= MAX_NODES:
                        return -1, -1, "cap"
                    first[nxt] = f
                    nxt_frontier.append(nxt)
        frontier = nxt_frontier
    return -1, -1, "dead"


def _fallback(ar, ac, hand, hl, sticks_cells):
    """Manhattan estimate used only when the exact search is capped."""
    if not sticks_cells:
        return DEAD_STEPS
    here = (ar, ac)
    if hand == HAND_HAM:
        return float(min(_manh(here, sc) for sc in sticks_cells))
    if hl >= HELD:                       # hammer absent
        return DEAD_STEPS
    hcell = divmod(hl, GRID)
    pre = 1 + (1 if hand != HAND_NONE else 0)   # pick-up (+ drop if the hand is full)
    return float(_manh(here, hcell) + pre + min(_manh(hcell, sc) for sc in sticks_cells))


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
    ar = int(np.clip(round(s[2]), 0, R - 1))
    ac = int(np.clip(round(s[3]), 0, C - 1))
    pos = GRID * ar + ac

    if s[6] > 0.5:
        hand = HAND_HAM
    elif s[9] > 0.5:
        hand = HAND_AXE
    elif s[10] > 0.5:
        hand = HAND_STK
    else:
        hand = HAND_NONE

    hl = HELD if hand == HAND_HAM else _item_loc(s[4], s[5], R, C)
    al = HELD if hand == HAND_AXE else _item_loc(s[7], s[8], R, C)

    rock = _mask(s, OFF_ROCK, R, C)
    tree = _mask(s, OFF_TREE, R, C)
    chop = _mask(s, OFF_CHOP, R, C)
    sticks = _mask(s, OFF_STICK, R, C)
    static = _mask(s, OFF_WHEAT, R, C) | _mask(s, OFF_BREAD, R, C)
    block = static

    state = (pos, hand, hl, al, rock, tree, chop, sticks)
    steps, first, status = _plan(R, C, state, block)

    sticks_cells = _cells(sticks)
    goal = hand == HAND_HAM and bool((sticks >> pos) & 1)

    if status == "found":
        d = float(min(steps, DEAD_STEPS))
    elif status == "cap":
        d = min(_fallback(ar, ac, hand, hl, sticks_cells), DEAD_STEPS)
    else:
        d = DEAD_STEPS

    opt_ok = status == "found" and steps > 0
    opt = [float(opt_ok and first == k) for k in range(8)]

    # Manhattan geometry, normalised to [0, 1]
    hammer_manh = _manh((ar, ac), divmod(hl, GRID)) / MANH_NORM if hl < HELD else 0.0
    sticks_manh = (min(_manh((ar, ac), sc) for sc in sticks_cells) / MANH_NORM
                   if sticks_cells else 0.0)

    # local movement in N, S, W, E
    can_move, clear_now, needs_tool = [], [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            b = 1 << (GRID * nr + nc)
            is_rock = bool(rock & b)
            is_tree = bool(tree & b)
            can_move.append(float(not is_rock and not is_tree))
            clear_now.append(float((is_rock and hand == HAND_HAM) or
                                   (is_tree and hand == HAND_AXE)))
            needs_tool.append(float((is_rock and hand != HAND_HAM) or
                                    (is_tree and hand != HAND_AXE)))
        else:
            can_move.append(0.0)
            clear_now.append(0.0)
            needs_tool.append(0.0)

    vals = {
        "agent_row_norm": ar / (R - 1) if R > 1 else 0.0,
        "agent_col_norm": ac / (C - 1) if C > 1 else 0.0,
        "map_rows_norm": R / GRID,
        "map_cols_norm": C / GRID,
        "hand_empty": float(hand == HAND_NONE),
        "hand_hammer": float(hand == HAND_HAM),
        "hand_axe": float(hand == HAND_AXE),
        "hand_sticks": float(hand == HAND_STK),
        "hammer_on_ground": float(hl < HELD),
        "axe_on_ground": float(al < HELD),
        "hammer_under_agent": float(hl == pos),
        "axe_under_agent": float(al == pos),
        "on_sticks_cell": float(bool((sticks >> pos) & 1)),
        "goal_reached": float(goal),
        "phase_fetch_hammer": float((not goal) and hand != HAND_HAM),
        "phase_carry_hammer": float((not goal) and hand == HAND_HAM),
        "phase_done": float(goal),
        "planner_exact": float(status == "found"),
        "planner_capped": float(status == "cap"),
        "planner_dead": float(status == "dead"),
        "remaining_norm": d / DEAD_STEPS,
        "hammer_manh_norm": hammer_manh,
        "sticks_manh_norm": sticks_manh,
        "rock_frac": _popcount(rock) / CELLS,
        "tree_frac": _popcount(tree) / CELLS,
        "chopped_frac": _popcount(chop) / CELLS,
        "sticks_frac": _popcount(sticks) / CELLS,
    }
    vals.update(zip(CAN_NAMES, can_move))
    vals.update(zip(CLEAR_NAMES, clear_now))
    vals.update(zip(TOOL_NAMES, needs_tool))
    vals.update(zip(OPT_NAMES, opt))

    extra = np.array([vals[n] for n in EXTRA_NAMES], dtype=np.float64)
    return np.concatenate([s, extra]).astype(np.float32)


# ============================================================================
# intrinsic_reward
# ============================================================================
def potential(updated_s):
    """Phi(s) = -STEP_COST * (optimal remaining steps to the house).
    Phi = 0 at the terminal state (holding the hammer on a sticks cell).
    Phi = -STEP_COST * DEAD_STEPS when the house is unreachable."""
    u = _as_vector(updated_s)
    ar, ac = int(round(u[2])), int(round(u[3]))
    # goal check from source dims: hammer in hand while standing on sticks
    if (0 <= ar < GRID and 0 <= ac < GRID
            and u[6] > 0.5 and u[OFF_STICK + GRID * ar + ac] > 0.5):
        return 0.0
    if u[IDX["planner_dead"]] > 0.5:
        return -STEP_COST * DEAD_STEPS
    steps = round(float(u[IDX["remaining_norm"]]) * DEAD_STEPS)
    return -STEP_COST * float(steps)


def intrinsic_reward(updated_s, prev_updated_s=None, gamma=GAMMA):
    """Policy-invariant potential-based shaping:
        r_int = gamma * Phi(updated_s) - Phi(prev_updated_s)
    Add r_int to the environment reward at every step.
    Without prev_updated_s (first step of an episode) it returns 0.0.
    Each optimal step gives +0.1 and the terminal state has Phi = 0."""
    if prev_updated_s is None:
        return 0.0
    return float(gamma * potential(updated_s) - potential(prev_updated_s))
