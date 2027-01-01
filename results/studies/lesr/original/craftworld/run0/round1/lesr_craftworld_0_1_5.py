import numpy as np
from functools import lru_cache

# ---------------- source layout (6x6 row-major blocks, cell (r,c) at base + 6*r + c) ----------------
SRC_DIM = 227
GRID = 6
ROCK0, TREE0, CHOP0, STICK0, WHEAT0, BREAD0 = 11, 47, 83, 119, 155, 191

# ---------------- constants ----------------
STEP_COST = 0.1            # environment cost per action
MAX_EST = 72.0             # normaliser; also the estimate used for unreachable states
MAX_NODES = 50_000         # cap on the exact search; beyond it a cheap lower bound is used
PHI_SCALE = STEP_COST      # Phi(s) = -PHI_SCALE * remaining_actions
GAMMA = 0.99
MOVE_INTO_CLEARED = True   # assumption: moving into a cleared rock/tree also moves the agent there

H_NONE, H_HAM, H_AXE, H_SKS = 0, 1, 2, 3    # hand contents
HELD, ABSENT = -1, -2                       # item location when carried / not on the map
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E
A_N, A_S, A_W, A_E, A_PICK, A_DROP = range(6)
DIR_ACT = (A_N, A_S, A_W, A_E)

# ---------------- extra features appended after the 227 source dims ----------------
EXTRA_NAMES = [
    "agent_row_norm", "agent_col_norm", "map_rows_norm", "map_cols_norm",
    "hand_empty", "holds_hammer", "holds_axe", "holds_sticks",
    "hammer_on_ground", "axe_on_ground", "hammer_on_agent_cell", "axe_on_agent_cell",
    "at_goal",
    "can_move_N", "can_move_S", "can_move_W", "can_move_E",
    "adj_rock_frac", "adj_tree_frac",
    "manh_agent_hammer", "manh_agent_axe", "manh_agent_sticks", "manh_hammer_sticks",
    "rock_frac", "tree_frac", "chopped_frac", "sticks_frac", "wheat_frac", "bread_frac",
    "plan_exact", "plan_unreachable", "plan_bound_only", "plan_est_norm",
    "opt_act_N", "opt_act_S", "opt_act_W", "opt_act_E", "opt_act_pick", "opt_act_drop",
]
N_EXTRA = len(EXTRA_NAMES)
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ---------------- helpers ----------------
def _mask(s, base, R, C):
    """Bitmask over the R x C map; bit index = 6*row + col."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[base + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _cell(r, c, R, C):
    r, c = int(round(r)), int(round(c))
    return GRID * r + c if (0 <= r < R and 0 <= c < C) else ABSENT


def _succ(st, R, C, static):
    """Legal successors of a joint state. Yields (is_goal, action, next_state)."""
    p, h, hm, ax, rk, tr, ch, sk = st
    r, c = divmod(p, GRID)
    out = []

    # movement, with clearing of rock (hammer) and trees (axe)
    for (dr, dc), act in zip(DIRS, DIR_ACT):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = GRID * nr + nc
        b = 1 << q
        if rk & b:
            if h == H_HAM:
                to = q if MOVE_INTO_CLEARED else p
                out.append((False, act, (to, h, hm, ax, rk & ~b, tr, ch, sk)))
        elif tr & b:
            if h == H_AXE:
                to = q if MOVE_INTO_CLEARED else p
                out.append((False, act, (to, h, hm, ax, rk, tr & ~b, ch | b, sk)))
        elif h == H_HAM and (sk & b):
            out.append((True, act, None))            # step onto sticks with hammer: house built
        else:
            out.append((False, act, (q, h, hm, ax, rk, tr, ch, sk)))

    # pick up (empty hand, item on own cell)
    if h == H_NONE:
        if hm == p:
            out.append((False, A_PICK, (p, H_HAM, HELD, ax, rk, tr, ch, sk)))
        if ax == p:
            out.append((False, A_PICK, (p, H_AXE, hm, HELD, rk, tr, ch, sk)))
        if (sk >> p) & 1:
            out.append((False, A_PICK, (p, H_SKS, hm, ax, rk, tr, ch, sk & ~(1 << p))))
    # drop (holding something, own cell otherwise empty)
    else:
        b = 1 << p
        if not ((static | rk | tr | ch | sk) & b) and hm != p and ax != p:
            if h == H_HAM:
                nxt = (p, H_NONE, p, ax, rk, tr, ch, sk)
            elif h == H_AXE:
                nxt = (p, H_NONE, hm, p, rk, tr, ch, sk)
            else:
                nxt = (p, H_NONE, hm, ax, rk, tr, ch, sk | b)
            out.append((False, A_DROP, nxt))
    return out


@lru_cache(maxsize=200_000)
def _search(R, C, start, static):
    """Exact breadth-first search over joint states.
    Returns (steps, first_action, status), status in {'goal', 'unreachable', 'cap'}.
    first_action is the first action of one optimal plan."""
    pos, hand = start[0], start[1]
    if hand == H_HAM and (start[7] >> pos) & 1:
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


def _bound(R, C, pos, hand, ham, sticks):
    """Cheap lower bound, used only when the exact search hits MAX_NODES."""
    if sticks == 0:
        return None
    cells = [divmod(k, GRID) for k in range(GRID * GRID) if (sticks >> k) & 1]

    def near(r, c):
        return min(abs(r - a) + abs(c - b) for a, b in cells)

    ar, ac = divmod(pos, GRID)
    if hand == H_HAM:
        return near(ar, ac)
    if ham < 0:
        return None
    hr, hc = divmod(ham, GRID)
    drop = 1 if hand != H_NONE else 0
    return abs(ar - hr) + abs(ac - hc) + drop + 1 + near(hr, hc)


# ---------------- public API ----------------
def revise_state(s):
    """Return updated_s = concat(s[0:227], N_EXTRA task features)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(round(s[0]), 1, GRID))
    C = int(np.clip(round(s[1]), 1, GRID))
    ar, ac = int(round(s[2])), int(round(s[3]))
    agent_in = 0 <= ar < R and 0 <= ac < C
    pos = GRID * ar + ac if agent_in else ABSENT

    hold_h, hold_a, hold_s = s[6] > 0.5, s[9] > 0.5, s[10] > 0.5
    hand = H_HAM if hold_h else H_AXE if hold_a else H_SKS if hold_s else H_NONE

    rock = _mask(s, ROCK0, R, C)
    tree = _mask(s, TREE0, R, C)
    chop = _mask(s, CHOP0, R, C)
    sticks = _mask(s, STICK0, R, C)
    wheat = _mask(s, WHEAT0, R, C)
    bread = _mask(s, BREAD0, R, C)
    static = wheat | bread

    ham = HELD if hand == H_HAM else _cell(s[4], s[5], R, C)
    axe = HELD if hand == H_AXE else _cell(s[7], s[8], R, C)

    # exact remaining actions to the house
    if agent_in:
        start = (pos, hand, ham, axe, rock, tree, chop, sticks)
        steps, first, status = _search(R, C, start, static)
        if status == "cap":
            b = _bound(R, C, pos, hand, ham, sticks)
            steps, first, status = (-1, -1, "unreachable") if b is None else (b, -1, "bound")
    else:
        steps, first, status = -1, -1, "unreachable"

    est = MAX_EST if steps < 0 else min(float(steps), MAX_EST)
    opt_ok = status == "goal" and steps > 0
    at_goal = agent_in and hand == H_HAM and bool((sticks >> pos) & 1)

    # geometry
    den = max(R + C - 2, 1)
    sticks_list = [k for k in range(GRID * GRID) if (sticks >> k) & 1]

    def manh(a, b):
        (r1, c1), (r2, c2) = divmod(a, GRID), divmod(b, GRID)
        return (abs(r1 - r2) + abs(c1 - c2)) / den

    ham_on_map = ham >= 0
    axe_on_map = axe >= 0
    manh_ah = manh(pos, ham) if (agent_in and ham_on_map) else 0.0
    manh_aa = manh(pos, axe) if (agent_in and axe_on_map) else 0.0
    manh_as = min(manh(pos, k) for k in sticks_list) if (agent_in and sticks_list) else 1.0
    manh_hs = min(manh(ham, k) for k in sticks_list) if (ham_on_map and sticks_list) else 0.0

    # local movement and obstacles
    can = {}
    adj_rock = adj_tree = 0
    for name, (dr, dc) in zip(("N", "S", "W", "E"), DIRS):
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            q = GRID * nr + nc
            is_rock = (rock >> q) & 1
            is_tree = (tree >> q) & 1
            adj_rock += is_rock
            adj_tree += is_tree
            can[name] = agent_in and not (is_rock and not hold_h) and not (is_tree and not hold_a)
        else:
            can[name] = False

    def pc(m):
        return bin(m).count("1") / (GRID * GRID)

    vals = {
        "agent_row_norm": ar / max(R - 1, 1) if agent_in else 0.0,
        "agent_col_norm": ac / max(C - 1, 1) if agent_in else 0.0,
        "map_rows_norm": R / GRID,
        "map_cols_norm": C / GRID,
        "hand_empty": float(hand == H_NONE),
        "holds_hammer": float(hand == H_HAM),
        "holds_axe": float(hand == H_AXE),
        "holds_sticks": float(hand == H_SKS),
        "hammer_on_ground": float(ham_on_map),
        "axe_on_ground": float(axe_on_map),
        "hammer_on_agent_cell": float(agent_in and ham == pos),
        "axe_on_agent_cell": float(agent_in and axe == pos),
        "at_goal": float(at_goal),
        "can_move_N": float(can["N"]),
        "can_move_S": float(can["S"]),
        "can_move_W": float(can["W"]),
        "can_move_E": float(can["E"]),
        "adj_rock_frac": adj_rock / 4.0,
        "adj_tree_frac": adj_tree / 4.0,
        "manh_agent_hammer": manh_ah,
        "manh_agent_axe": manh_aa,
        "manh_agent_sticks": manh_as,
        "manh_hammer_sticks": manh_hs,
        "rock_frac": pc(rock),
        "tree_frac": pc(tree),
        "chopped_frac": pc(chop),
        "sticks_frac": pc(sticks),
        "wheat_frac": pc(wheat),
        "bread_frac": pc(bread),
        "plan_exact": float(status == "goal"),
        "plan_unreachable": float(status == "unreachable"),
        "plan_bound_only": float(status == "bound"),
        "plan_est_norm": est / MAX_EST,
        "opt_act_N": float(opt_ok and first == A_N),
        "opt_act_S": float(opt_ok and first == A_S),
        "opt_act_W": float(opt_ok and first == A_W),
        "opt_act_E": float(opt_ok and first == A_E),
        "opt_act_pick": float(opt_ok and first == A_PICK),
        "opt_act_drop": float(opt_ok and first == A_DROP),
    }
    extra = np.array([vals[n] for n in EXTRA_NAMES], dtype=np.float64)
    return np.concatenate([s, extra]).astype(np.float32)


def intrinsic_reward(updated_s):
    """Potential Phi(s) = -PHI_SCALE * remaining_actions, in environment units.
    Phi = 0 at the goal and -7.2 for unreachable states.
    This is a potential, not a per-step reward. Train with shaped_reward below."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("updated_s must come from revise_state")
    if u[IDX["at_goal"]] > 0.5:
        return 0.0
    est = int(round(u[IDX["plan_est_norm"]] * MAX_EST))
    return float(-PHI_SCALE * est)


def shaped_reward(prev_updated_s, updated_s, gamma=GAMMA):
    """Policy-invariant shaping gamma*Phi(s') - Phi(s). Add it to the environment reward.
    If the terminal observation is not passed, use a state with at_goal=1 (Phi = 0)."""
    return gamma * intrinsic_reward(updated_s) - intrinsic_reward(prev_updated_s)
