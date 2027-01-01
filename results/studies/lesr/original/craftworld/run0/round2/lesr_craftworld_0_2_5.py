import numpy as np
from collections import deque
from functools import lru_cache

# ============================ source layout (227-dim spec) ============================
SRC_DIM = 227
GRID = 6
CELLS = GRID * GRID
OFF_ROCK, OFF_TREE, OFF_CHOP, OFF_STICK = 11, 47, 83, 119
OFF_WHEAT, OFF_BREAD = 155, 191

# ============================ rule assumptions (verify against the env) ============================
MOVE_INTO_CLEARED = True     # after a rock/tree is cleared, the agent steps into that cell

# ============================ constants ============================
STEP_COST = 0.1
GAMMA = 0.99
MAX_NODES = 100_000          # exact-search cap per distinct state
UNREACH_STEPS = 100          # potential distance used when the house cannot be reached
STEP_NORM = 100.0            # normaliser for remaining steps
WALK_NORM = 36.0             # normaliser for walking distances on a 6x6 map
MANH_NORM = 10.0             # normaliser for Manhattan distances

HAND_NONE, HAND_HAM, HAND_AXE, HAND_SKS = 0, 1, 2, 3
HELD = 36                    # item location: carried by the agent
ABSENT = 37                  # item location: not on the map

ACT_N, ACT_S, ACT_W, ACT_E, ACT_PICK, ACT_DROP = range(6)
DIRS = ((-1, 0, ACT_N), (1, 0, ACT_S), (0, -1, ACT_W), (0, 1, ACT_E))

# ============================ appended features (updated_s[227 + k]) ============================
EXTRA_NAMES = [
    "agent_row_norm", "agent_col_norm",                           # 1-2
    "hand_empty", "holds_hammer", "holds_axe", "holds_sticks",    # 3-6
    "hammer_on_ground", "axe_on_ground",                          # 7-8
    "on_hammer_cell", "on_axe_cell", "on_sticks_cell",            # 9-11
    "phase_get_hammer", "phase_carry_hammer", "phase_done",       # 12-14
    "planner_goal", "planner_capped", "planner_unreachable",      # 15-17
    "remaining_norm",                                             # 18
    "walk_hammer_norm", "walk_axe_norm", "walk_sticks_norm",      # 19-21
    "manh_agent_sticks_norm", "manh_hammer_sticks_norm",          # 22-23
    "dir_code_N", "dir_code_S", "dir_code_W", "dir_code_E",       # 24-27
    "opt_N", "opt_S", "opt_W", "opt_E", "opt_PICK", "opt_DROP",   # 28-33
    "rock_frac", "tree_frac", "chop_frac", "sticks_frac",         # 34-37
    "axe_ground_and_trees",                                       # 38
]
N_EXTRA = len(EXTRA_NAMES)
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ============================ helpers ============================
def _mask(s, base, R, C):
    """Bitmask over the R x C map (bit = GRID*r + c) from one 6x6 source block."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[base + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _bit(m, q):
    return (m >> q) & 1


def _popcount(m):
    return bin(m).count("1")


def _item_loc(row, col, held, R, C):
    if held:
        return HELD
    r, c = int(round(row)), int(round(col))
    if 0 <= r < R and 0 <= c < C:
        return GRID * r + c
    return ABSENT


def _manh(a, b):
    return abs(a // GRID - b // GRID) + abs(a % GRID - b % GRID)


# ============================ exact planner ============================
def _succ(st, R, C, static):
    """Legal one-action successors of a joint state.
    st = (pos, hand, hammer_loc, axe_loc, rock, tree, chop, sticks).
    Yields (is_goal, action, next_state)."""
    p, h, hl, al, rk, tr, ch, sk = st
    r, c = divmod(p, GRID)
    out = []

    # movement, clearing rocks (hammer) and chopping trees (axe)
    for dr, dc, act in DIRS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = GRID * nr + nc
        b = 1 << q
        if rk & b:
            if h == HAND_HAM:
                np_ = q if MOVE_INTO_CLEARED else p
                out.append((False, act, (np_, h, hl, al, rk & ~b, tr, ch, sk)))
        elif tr & b:
            if h == HAND_AXE:
                np_ = q if MOVE_INTO_CLEARED else p
                out.append((False, act, (np_, h, hl, al, rk, tr & ~b, ch | b, sk)))
        else:
            if h == HAND_HAM and (sk & b):
                out.append((True, act, None))          # hammer on sticks: house built
            else:
                out.append((False, act, (q, h, hl, al, rk, tr, ch, sk)))

    pb = 1 << p
    if h == HAND_NONE:
        # pick up hammer or axe on own cell (sticks pickup is never useful, so pruned)
        if hl == p:
            out.append((False, ACT_PICK, (p, HAND_HAM, HELD, al, rk, tr, ch, sk)))
        if al == p:
            out.append((False, ACT_PICK, (p, HAND_AXE, hl, HELD, rk, tr, ch, sk)))
    else:
        # drop on own cell if it is otherwise empty
        occupied = bool((rk | tr | ch | sk | static) & pb) or hl == p or al == p
        if not occupied:
            if h == HAND_HAM:
                nxt = (p, HAND_NONE, p, al, rk, tr, ch, sk)
            elif h == HAND_AXE:
                nxt = (p, HAND_NONE, hl, p, rk, tr, ch, sk)
            else:
                nxt = (p, HAND_NONE, hl, al, rk, tr, ch, sk | pb)
            out.append((False, ACT_DROP, nxt))
    return out


def _search(R, C, start, static):
    """Breadth-first search over joint states.
    Returns (steps, first_action, status); status in {'goal', 'unreachable', 'cap'}."""
    if start[1] == HAND_HAM and (start[7] >> start[0]) & 1:
        return 0, -1, "goal"
    first = {start: -1}
    frontier = [start]
    depth = 0
    while frontier:
        depth += 1
        nxt_frontier = []
        for st in frontier:
            fa = first[st]
            for is_goal, act, nxt in _succ(st, R, C, static):
                f = fa if fa >= 0 else act
                if is_goal:
                    return depth, f, "goal"
                if nxt not in first:
                    if len(first) >= MAX_NODES:
                        return -1, -1, "cap"
                    first[nxt] = f
                    nxt_frontier.append(nxt)
        frontier = nxt_frontier
    return -1, -1, "unreachable"


_search_cached = lru_cache(maxsize=200_000)(_search)


def _fallback(R, C, pos, hand, hl, sticks):
    """Manhattan estimate, used only when the exact search hits MAX_NODES."""
    cells = [q for q in range(CELLS) if _bit(sticks, q)]
    if not cells:
        return None
    if hand == HAND_HAM:
        return float(min(_manh(pos, q) for q in cells))
    if hl >= HELD:                       # hammer absent or not on the map
        return None
    pre = 1 + (1 if hand != HAND_NONE else 0)        # pick-up (+ drop if hand full)
    return float(_manh(pos, hl) + pre + min(_manh(hl, q) for q in cells))


def _walk_steps(R, C, pos, hand, rk, tr, targets):
    """BFS walking distance to any cell in `targets` under current tools (-1 if none).
    Approximate: clearing a rock or tree costs one step and does not update the masks."""
    seen = {pos: 0}
    dq = deque([pos])
    while dq:
        p = dq.popleft()
        r, c = divmod(p, GRID)
        for dr, dc, _ in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < R and 0 <= nc < C):
                continue
            q = GRID * nr + nc
            if q in seen:
                continue
            b = 1 << q
            if (rk & b) and hand != HAND_HAM:
                continue
            if (tr & b) and hand != HAND_AXE:
                continue
            seen[q] = seen[p] + 1
            if q in targets:
                return seen[q]
            dq.append(q)
    return -1


# ============================ public API ============================
def revise_state(s):
    """Return updated_s = concat(s[0:227], N_EXTRA task features) as float32."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(round(s[0]), 1, GRID))
    C = int(np.clip(round(s[1]), 1, GRID))
    ar, ac = int(round(s[2])), int(round(s[3]))
    agent_in = 0 <= ar < R and 0 <= ac < C
    pos = GRID * ar + ac if agent_in else -1

    if s[6] > 0.5:
        hand = HAND_HAM
    elif s[9] > 0.5:
        hand = HAND_AXE
    elif s[10] > 0.5:
        hand = HAND_SKS
    else:
        hand = HAND_NONE

    rock = _mask(s, OFF_ROCK, R, C)
    tree = _mask(s, OFF_TREE, R, C)
    chop = _mask(s, OFF_CHOP, R, C)
    sticks = _mask(s, OFF_STICK, R, C)
    static = _mask(s, OFF_WHEAT, R, C) | _mask(s, OFF_BREAD, R, C)

    hl = _item_loc(s[4], s[5], hand == HAND_HAM, R, C)
    al = _item_loc(s[7], s[8], hand == HAND_AXE, R, C)
    ham_ground = hl < HELD
    axe_ground = al < HELD

    on_sticks = agent_in and bool(_bit(sticks, pos))
    at_goal = on_sticks and hand == HAND_HAM

    # exact planner
    steps, first, raw_status = None, -1, "unreachable"
    if agent_in:
        start = (pos, hand, hl, al, rock, tree, chop, sticks)
        steps_raw, first, raw_status = _search_cached(R, C, start, static)
        if raw_status == "goal":
            steps = steps_raw
        elif raw_status == "cap":
            steps = _fallback(R, C, pos, hand, hl, sticks)
    capped = raw_status == "cap"
    planner_goal = raw_status == "goal"
    reachable = steps is not None

    sticks_cells = [q for q in range(CELLS) if _bit(sticks, q)]

    def walk_feat(targets):
        if not agent_in or not targets:
            return 1.0
        if pos in targets:
            return 0.0
        d = _walk_steps(R, C, pos, hand, rock, tree, targets)
        return 1.0 if d < 0 else min(d, WALK_NORM) / WALK_NORM

    walk_hammer = 0.0 if hand == HAND_HAM else walk_feat({hl} if ham_ground else set())
    walk_axe = 0.0 if hand == HAND_AXE else walk_feat({al} if axe_ground else set())
    walk_sticks = walk_feat(set(sticks_cells))

    if agent_in and sticks_cells:
        manh_as = min(1.0, min(_manh(pos, q) for q in sticks_cells) / MANH_NORM)
    else:
        manh_as = 1.0
    if ham_ground and sticks_cells:
        manh_hs = min(1.0, min(_manh(hl, q) for q in sticks_cells) / MANH_NORM)
    else:
        manh_hs = 0.0

    # per-direction blocking code: 0 free, 1 clearable now, 2 rock needs hammer,
    # 3 tree needs axe, 4 off-map  (normalised by 4)
    dir_codes = []
    for dr, dc, _ in DIRS:
        nr, nc = ar + dr, ac + dc
        if not agent_in or not (0 <= nr < R and 0 <= nc < C):
            code = 4
        else:
            b = 1 << (GRID * nr + nc)
            if rock & b:
                code = 1 if hand == HAND_HAM else 2
            elif tree & b:
                code = 1 if hand == HAND_AXE else 3
            else:
                code = 0
        dir_codes.append(code / 4.0)

    opt_ok = planner_goal and steps is not None and steps > 0
    opt_vals = [float(opt_ok and first == a) for a in range(6)]

    vals = [
        ar / (R - 1) if (agent_in and R > 1) else 0.0,            # agent_row_norm
        ac / (C - 1) if (agent_in and C > 1) else 0.0,            # agent_col_norm
        float(hand == HAND_NONE),                                 # hand_empty
        float(hand == HAND_HAM),                                  # holds_hammer
        float(hand == HAND_AXE),                                  # holds_axe
        float(hand == HAND_SKS),                                  # holds_sticks
        float(ham_ground),                                        # hammer_on_ground
        float(axe_ground),                                        # axe_on_ground
        float(agent_in and hl == pos),                            # on_hammer_cell
        float(agent_in and al == pos),                            # on_axe_cell
        float(on_sticks),                                         # on_sticks_cell
        float(hand != HAND_HAM and not at_goal),                  # phase_get_hammer
        float(hand == HAND_HAM and not at_goal),                  # phase_carry_hammer
        float(at_goal),                                           # phase_done
        float(planner_goal),                                      # planner_goal
        float(capped),                                            # planner_capped
        float(not reachable),                                     # planner_unreachable
        min(steps, STEP_NORM) / STEP_NORM if reachable else 1.0,  # remaining_norm
        walk_hammer,                                              # walk_hammer_norm
        walk_axe,                                                 # walk_axe_norm
        walk_sticks,                                              # walk_sticks_norm
        manh_as,                                                  # manh_agent_sticks_norm
        manh_hs,                                                  # manh_hammer_sticks_norm
        *dir_codes,                                               # dir_code_N,S,W,E
        *opt_vals,                                                # opt_N,S,W,E,PICK,DROP
        _popcount(rock) / CELLS,                                  # rock_frac
        _popcount(tree) / CELLS,                                  # tree_frac
        _popcount(chop) / CELLS,                                  # chop_frac
        _popcount(sticks) / CELLS,                                # sticks_frac
        float(axe_ground and tree != 0),                          # axe_ground_and_trees
    ]
    assert len(vals) == N_EXTRA, "feature list and values are out of sync"

    extra = np.asarray(vals, dtype=np.float64)
    return np.concatenate([s, extra]).astype(np.float32)


# ============================ intrinsic reward ============================
def _potential(u):
    """Phi(s) = -STEP_COST * remaining_steps(s).
    Phi = 0 at the house (terminal). Unreachable states get -STEP_COST * UNREACH_STEPS."""
    if u[IDX["phase_done"]] > 0.5:
        return 0.0
    if u[IDX["planner_unreachable"]] > 0.5:
        steps = UNREACH_STEPS
    else:
        steps = round(float(u[IDX["remaining_norm"]]) * STEP_NORM)
    return -STEP_COST * float(steps)


def intrinsic_reward(updated_s, prev_updated_s=None, gamma=GAMMA):
    """Policy-invariant potential-based shaping:
        r_int = gamma * Phi(updated_s) - Phi(prev_updated_s)
    Add r_int to the environment reward at every step.

    prev_updated_s is required for shaping. Without it this returns 0.0, because
    the potential alone is not policy-invariant when used as a per-step reward.
    """
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("updated_s must come from revise_state")
    if prev_updated_s is None:
        return 0.0
    prev = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    if prev.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("prev_updated_s must come from revise_state")
    return float(gamma * _potential(u) - _potential(prev))
