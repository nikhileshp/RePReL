import numpy as np
from collections import deque
from functools import lru_cache

# ---------------- source layout (6x6 blocks, cell (r, c) -> base + 6*r + c) ----------------
SRC_DIM = 227
GRID = 6
OFF_ROCK, OFF_TREE, OFF_CHOP, OFF_STICK = 11, 47, 83, 119
OFF_WHEAT, OFF_BREAD = 155, 191

# ---------------- task constants ----------------
STEP_COST = 0.1
GAMMA = 0.99
MOVE_AFTER_CLEAR = False          # assumption: clearing a rock/tree leaves the agent in place
MAX_NODES = 50000                 # planner cap per state; beyond it a heuristic is used
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E

HAND_NONE, HAND_HAMMER, HAND_AXE, HAND_STICKS = 0, 1, 2, 3
LOC_HELD, LOC_ABSENT = 36, 37     # item locations beyond the 36 cell indices
NORM = 80.0                       # step-count normaliser (>= max plausible finite value)

# ---------------- appended features (absolute index = SRC_DIM + k) ----------------
EXTRA_NAMES = [
    "agent_row_norm", "agent_col_norm", "map_rows_norm", "map_cols_norm",
    "hand_empty", "hand_hammer", "hand_axe", "hand_sticks",
    "hammer_on_ground", "axe_on_ground", "on_hammer_cell", "on_axe_cell",
    "on_sticks", "goal_ready",
    "can_move_N", "can_move_S", "can_move_W", "can_move_E",
    "tool_clears_N", "tool_clears_S", "tool_clears_W", "tool_clears_E",
    "rock_needs_hammer_adj", "tree_needs_axe_adj",
    "rock_frac", "tree_frac", "chopped_frac", "sticks_frac",
    "planner_exact", "planner_capped", "planner_dead",
    "remaining_steps_norm", "remaining_steps_raw",
    "hammer_manh_norm", "nearest_sticks_manh_norm",
]
EXTRA_DIM = len(EXTRA_NAMES)                                  # 35
IDX = {name: SRC_DIM + k for k, name in enumerate(EXTRA_NAMES)}


def _bit(m, i):
    return (m >> i) & 1


def _pc(m):
    return bin(m).count("1")


def _plan(R, C, pos, hand, hl, al, rock, tree, chop, sticks, block):
    """Exact BFS over the full task state.
    Returns ("ok", steps), ("dead", None) if the house is unreachable,
    or ("cap", None) if MAX_NODES was exceeded.
    State = (pos, hand, hammer_loc, axe_loc, rock, tree, chopped, sticks)."""
    if hand == HAND_HAMMER and _bit(sticks, pos):
        return ("ok", 0)

    start = (pos, hand, hl, al, rock, tree, chop, sticks)
    seen = {start}
    queue = deque([(start, 0)])

    while queue:
        st, d = queue.popleft()
        p, h, hl_, al_, rk, tr, ch, sk = st
        r, c = divmod(p, GRID)
        succ = []

        # 1) movement, clearing, and entering the house
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < R and 0 <= nc < C):
                continue
            q = GRID * nr + nc
            if _bit(rk, q):                                   # rock: needs hammer
                if h == HAND_HAMMER:
                    np_ = q if MOVE_AFTER_CLEAR else p
                    succ.append((np_, h, hl_, al_, rk & ~(1 << q), tr, ch, sk))
            elif _bit(tr, q):                                 # tree: needs axe, becomes chopped
                if h == HAND_AXE:
                    np_ = q if MOVE_AFTER_CLEAR else p
                    succ.append((np_, h, hl_, al_, rk, tr & ~(1 << q), ch | (1 << q), sk))
            else:                                             # free cell
                if h == HAND_HAMMER and _bit(sk, q):
                    return ("ok", d + 1)                      # house built; BFS depth is minimal
                succ.append((q, h, hl_, al_, rk, tr, ch, sk))

        # 2) pick up from own cell with empty hand
        if h == HAND_NONE:
            if hl_ == p:
                succ.append((p, HAND_HAMMER, LOC_HELD, al_, rk, tr, ch, sk))
            if al_ == p:
                succ.append((p, HAND_AXE, hl_, LOC_HELD, rk, tr, ch, sk))
            if _bit(sk, p):
                succ.append((p, HAND_STICKS, hl_, al_, rk, tr, ch, sk & ~(1 << p)))
        # 3) drop on own cell if it is otherwise empty
        else:
            occupied = (_bit(rk, p) or _bit(tr, p) or _bit(ch, p) or _bit(sk, p)
                        or _bit(block, p) or hl_ == p or al_ == p)
            if not occupied:
                if h == HAND_HAMMER:
                    succ.append((p, HAND_NONE, p, al_, rk, tr, ch, sk))
                elif h == HAND_AXE:
                    succ.append((p, HAND_NONE, hl_, p, rk, tr, ch, sk))
                else:
                    succ.append((p, HAND_NONE, hl_, al_, rk, tr, ch, sk | (1 << p)))

        for nxt in succ:
            if nxt in seen:
                continue
            if len(seen) >= MAX_NODES:
                return ("cap", None)
            seen.add(nxt)
            queue.append((nxt, d + 1))

    return ("dead", None)


_plan_cached = lru_cache(maxsize=200000)(_plan)


def _man(a, b):
    ar, ac = divmod(a, GRID)
    br, bc = divmod(b, GRID)
    return abs(ar - br) + abs(ac - bc)


def _fallback_steps(R, C, pos, hand, hl, sticks_m):
    """Manhattan-based estimate used when the planner is capped or the goal is unreachable."""
    dead = 2.0 * R * C
    cells = [GRID * r + c for r in range(R) for c in range(C) if _bit(sticks_m, GRID * r + c)]
    if not cells:
        return dead
    if hand == HAND_HAMMER:
        return float(min(_man(pos, q) for q in cells))
    if hl >= LOC_HELD:                       # hammer absent
        return dead
    pre = 1.0 + (1.0 if hand != HAND_NONE else 0.0)   # pick-up (+ drop if hand is full)
    return float(_man(pos, hl) + pre + min(_man(hl, q) for q in cells))


def revise_state(s):
    """Return updated_s = concat(s[0:227], 35 task features)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM}-dim state, got {s.shape[0]}")

    R = int(np.clip(round(s[0]), 1, GRID))
    C = int(np.clip(round(s[1]), 1, GRID))
    ar, ac = int(round(s[2])), int(round(s[3]))
    pos = GRID * ar + ac

    # hand contents
    if s[6] > 0.5:
        hand = HAND_HAMMER
    elif s[9] > 0.5:
        hand = HAND_AXE
    elif s[10] > 0.5:
        hand = HAND_STICKS
    else:
        hand = HAND_NONE

    def item_loc(row, col, held):
        if held:
            return LOC_HELD
        if row < 0 or col < 0:
            return LOC_ABSENT
        r, c = int(round(row)), int(round(col))
        if 0 <= r < R and 0 <= c < C:
            return GRID * r + c
        return LOC_ABSENT

    hl = item_loc(s[4], s[5], hand == HAND_HAMMER)
    al = item_loc(s[7], s[8], hand == HAND_AXE)

    def mask(off):
        m = 0
        for r in range(R):
            for c in range(C):
                if s[off + GRID * r + c] > 0.5:
                    m |= 1 << (GRID * r + c)
        return m

    rock_m = mask(OFF_ROCK)
    tree_m = mask(OFF_TREE)
    chop_m = mask(OFF_CHOP)
    sticks_m = mask(OFF_STICK)
    block_m = mask(OFF_WHEAT) | mask(OFF_BREAD)

    # exact planner, with fallback
    status, steps = _plan_cached(R, C, pos, hand, hl, al,
                                 rock_m, tree_m, chop_m, sticks_m, block_m)
    fb = _fallback_steps(R, C, pos, hand, hl, sticks_m)
    if status == "ok":
        d = float(steps)
    elif status == "dead":
        d = 2.0 * R * C + fb
    else:
        d = fb

    on_goal = (hand == HAND_HAMMER) and bool(_bit(sticks_m, pos))

    # local movement and tool features (N, S, W, E)
    moves, tools = [], []
    need_h = need_a = 0
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            q = GRID * nr + nc
            is_rock = bool(_bit(rock_m, q))
            is_tree = bool(_bit(tree_m, q))
            moves.append(float(not is_rock and not is_tree))
            tools.append(float((is_rock and hand == HAND_HAMMER) or
                               (is_tree and hand == HAND_AXE)))
            need_h += int(is_rock and hand != HAND_HAMMER)
            need_a += int(is_tree and hand != HAND_AXE)
        else:
            moves.append(0.0)
            tools.append(0.0)

    sticks_cells = [GRID * r + c for r in range(R) for c in range(C)
                    if _bit(sticks_m, GRID * r + c)]
    nearest = min(_man(pos, q) for q in sticks_cells) if sticks_cells else 10
    hammer_man = _man(pos, hl) if hl < LOC_HELD else 0

    vals = [
        ar / max(R - 1, 1), ac / max(C - 1, 1), R / GRID, C / GRID,
        float(hand == HAND_NONE), float(hand == HAND_HAMMER),
        float(hand == HAND_AXE), float(hand == HAND_STICKS),
        float(hl < LOC_HELD), float(al < LOC_HELD),
        float(hl == pos), float(al == pos),
        float(bool(_bit(sticks_m, pos))), float(on_goal),
        *moves,
        *tools,
        need_h / 4.0, need_a / 4.0,
        _pc(rock_m) / 36.0, _pc(tree_m) / 36.0,
        _pc(chop_m) / 36.0, _pc(sticks_m) / 36.0,
        float(status == "ok"), float(status == "cap"), float(status == "dead"),
        min(d, NORM) / NORM, d,
        hammer_man / 10.0, nearest / 10.0,
    ]
    extra = np.asarray(vals, dtype=np.float64)
    assert extra.shape[0] == EXTRA_DIM

    return np.concatenate([s, extra])


def intrinsic_reward(updated_s):
    """Potential Phi(s) = -STEP_COST * remaining_steps(s), in environment units.
    Phi = 0 at the goal (holding the hammer on the sticks cell, i.e. terminal)."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < SRC_DIM + EXTRA_DIM:
        raise ValueError("updated_s must come from revise_state")
    if u[IDX["goal_ready"]] > 0.5:
        return 0.0
    return float(-STEP_COST * u[IDX["remaining_steps_raw"]])


def shaped_reward(prev_updated_s, updated_s, gamma=GAMMA):
    """Policy-invariant shaping to add to the environment reward:
    F = gamma * Phi(s') - Phi(s). Use this, not the raw potential, as the per-step signal."""
    return gamma * intrinsic_reward(updated_s) - intrinsic_reward(prev_updated_s)
