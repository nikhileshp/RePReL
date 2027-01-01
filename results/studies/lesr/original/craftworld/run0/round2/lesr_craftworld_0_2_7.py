import numpy as np
from functools import lru_cache

# ============================================================================
# Source layout (227-dim spec). Each 6x6 block is row-major: (r, c) -> base + 6*r + c
# ============================================================================
SRC_DIM = 227
GRID = 6
CELLS = GRID * GRID
OFF_ROCK, OFF_TREE, OFF_CHOP = 11, 47, 83
OFF_STICKS, OFF_WHEAT, OFF_BREAD = 119, 155, 191

# ============================================================================
# Rule assumptions (verify against the environment; see notes)
# ============================================================================
STEP_COST = 0.1               # env cost per action (move, pick, drop)
GAMMA = 0.99
CLEAR_MOVES_INTO = True       # after removing/chopping an obstacle, the agent steps into that cell
MAX_NODES = 40000             # exact-search budget per call; beyond it a heuristic is used
POT_NORM = 72.0               # step normaliser; also the distance used for unreachable states

H_NONE, H_HAMMER, H_AXE, H_STICKS = 0, 1, 2, 3
LOC_HELD = 36                 # item is in the agent's hand
LOC_ABSENT = 37               # item does not exist on the map
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E  -> action ids 0..3
A_PICK, A_DROP = 4, 5

# ============================================================================
# Appended features: updated_s[SRC_DIM + k]
# ============================================================================
EXTRA_NAMES = [
    "agent_row_norm", "agent_col_norm", "map_rows_norm", "map_cols_norm",        # 0-3
    "hand_empty", "hand_hammer", "hand_axe", "hand_sticks",                       # 4-7
    "hammer_on_ground", "axe_on_ground",                                          # 8-9
    "hammer_on_agent_cell", "axe_on_agent_cell", "on_sticks_cell", "at_goal",     # 10-13
    "planner_ok", "planner_cap", "planner_dead", "potential_steps_norm",          # 14-17
    "opt_move_N", "opt_move_S", "opt_move_W", "opt_move_E",                       # 18-21
    "opt_pick", "opt_drop",                                                       # 22-23
    "can_walk_N", "can_walk_S", "can_walk_W", "can_walk_E",                       # 24-27
    "can_clear_N", "can_clear_S", "can_clear_W", "can_clear_E",                   # 28-31
    "manh_agent_hammer", "manh_agent_axe", "manh_agent_sticks", "manh_hammer_sticks",  # 32-35
    "rock_frac", "tree_frac", "chopped_frac", "sticks_frac",                      # 36-39
    "drop_ok_here", "hand_full_hammer_on_ground",                                 # 40-41
]
N_EXTRA = len(EXTRA_NAMES)
N_UPDATED = SRC_DIM + N_EXTRA
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ============================================================================
# Helpers
# ============================================================================
def _bit(m, i):
    return (m >> i) & 1


def _man(a, b):
    """Manhattan distance between two cell indices."""
    ar, ac = divmod(a, GRID)
    br, bc = divmod(b, GRID)
    return abs(ar - br) + abs(ac - bc)


def _mask(s, offset, R, C):
    """Bitmask over the R x C map (bit = GRID*r + c) from one 6x6 source block."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[offset + GRID * r + c] > 0.5:
                m |= 1 << (GRID * r + c)
    return m


def _item_loc(row, col, R, C):
    r, c = int(round(row)), int(round(col))
    if 0 <= r < R and 0 <= c < C:
        return GRID * r + c
    return LOC_ABSENT


def _can_drop(p, hl, al, rk, tr, ch, sk, block):
    """A held item can be dropped on cell p only if p is otherwise empty."""
    b = 1 << p
    if (rk | tr | ch | sk | block) & b:
        return False
    return hl != p and al != p


# ============================================================================
# Exact planner over the joint task state
# ============================================================================
def _expand(st, R, C, block):
    """Legal actions from joint state st.
    Returns a list of (action_id, next_state, is_goal). next_state is None when is_goal."""
    p, h, hl, al, rk, tr, ch, sk = st
    r, c = divmod(p, GRID)
    out = []

    # moves (with clearing); rock needs the hammer, tree needs the axe
    for act, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = GRID * nr + nc
        b = 1 << q
        if rk & b:
            if h == H_HAMMER:
                dest = q if CLEAR_MOVES_INTO else p
                out.append((act, (dest, h, hl, al, rk & ~b, tr, ch, sk), False))
        elif tr & b:
            if h == H_AXE:
                dest = q if CLEAR_MOVES_INTO else p
                out.append((act, (dest, h, hl, al, rk, tr & ~b, ch | b, sk), False))
        elif h == H_HAMMER and (sk & b):
            out.append((act, None, True))                 # hammer onto sticks: house built
        else:
            out.append((act, (q, h, hl, al, rk, tr, ch, sk), False))

    # pick up hammer or axe from own cell with an empty hand.
    # Picking up sticks is not modelled: it removes a goal cell and is never useful.
    if h == H_NONE:
        if hl == p:
            out.append((A_PICK, (p, H_HAMMER, LOC_HELD, al, rk, tr, ch, sk), False))
        if al == p:
            out.append((A_PICK, (p, H_AXE, hl, LOC_HELD, rk, tr, ch, sk), False))
    elif _can_drop(p, hl, al, rk, tr, ch, sk, block):
        if h == H_HAMMER:
            nst = (p, H_NONE, p, al, rk, tr, ch, sk)
        elif h == H_AXE:
            nst = (p, H_NONE, hl, p, rk, tr, ch, sk)
        else:
            nst = (p, H_NONE, hl, al, rk, tr, ch, sk | (1 << p))
        out.append((A_DROP, nst, False))
    return out


@lru_cache(maxsize=50000)
def _plan(R, C, pos, hand, hl, al, rk, tr, ch, sk, block):
    """Level-by-level exact BFS. Returns (steps, first_action_mask, status):
      'ok'   -> steps = fewest actions to the house; mask = bit set of all optimal first actions
      'dead' -> house unreachable from this state
      'cap'  -> node budget exceeded; result unknown
    Action bits: 0=N, 1=S, 2=W, 3=E, 4=pick, 5=drop."""
    if hand == H_HAMMER and _bit(sk, pos):
        return 0, 0, "ok"

    start = (pos, hand, hl, al, rk, tr, ch, sk)
    seen = {start}
    level = {start: 0}          # state -> OR of first-action bits of shortest paths
    depth = 0
    while level:
        nxt = {}
        goal_mask = 0
        goal_hit = False
        for st, fmask in level.items():
            for act, succ, is_goal in _expand(st, R, C, block):
                contrib = fmask if depth > 0 else (1 << act)
                if is_goal:
                    goal_hit = True
                    goal_mask |= contrib
                elif succ in nxt:
                    nxt[succ] |= contrib
                elif succ not in seen:
                    if len(seen) >= MAX_NODES:
                        return -1, 0, "cap"
                    seen.add(succ)
                    nxt[succ] = contrib
        if goal_hit:
            return depth + 1, goal_mask, "ok"
        level = nxt
        depth += 1
    return -1, 0, "dead"


def _heuristic(pos, hand, hl, al, sk):
    """Admissible Manhattan lower bound. Used only when the exact search is capped."""
    cells = [q for q in range(CELLS) if _bit(sk, q)]
    if not cells:
        return None

    def near(q):
        return min(_man(q, k) for k in cells)

    if hand == H_HAMMER:
        return near(pos)
    if hl >= LOC_HELD:                       # hammer absent
        return None
    drop = 1 if hand != H_NONE else 0
    return _man(pos, hl) + 1 + drop + near(hl)


def _solve(R, C, pos, hand, hl, al, rk, tr, ch, sk, block):
    steps, mask, status = _plan(R, C, pos, hand, hl, al, rk, tr, ch, sk, block)
    if status == "cap":
        h = _heuristic(pos, hand, hl, al, sk)
        return (-1 if h is None else h), 0, "cap"
    return steps, mask, status


# ============================================================================
# Public API
# ============================================================================
def revise_state(s):
    """Return updated_s = concat(source 227 dims, N_EXTRA task features) as float32."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(round(s[0]), 1, GRID))
    C = int(np.clip(round(s[1]), 1, GRID))
    ar = int(np.clip(round(s[2]), 0, R - 1))
    ac = int(np.clip(round(s[3]), 0, C - 1))
    pos = GRID * ar + ac
    span = max(R + C - 2, 1)

    # hand contents
    if s[6] > 0.5:
        hand = H_HAMMER
    elif s[9] > 0.5:
        hand = H_AXE
    elif s[10] > 0.5:
        hand = H_STICKS
    else:
        hand = H_NONE

    hl = LOC_HELD if hand == H_HAMMER else _item_loc(s[4], s[5], R, C)
    al = LOC_HELD if hand == H_AXE else _item_loc(s[7], s[8], R, C)
    hammer_ground = hl < LOC_HELD
    axe_ground = al < LOC_HELD

    rk = _mask(s, OFF_ROCK, R, C)
    tr = _mask(s, OFF_TREE, R, C)
    ch = _mask(s, OFF_CHOP, R, C)
    sk = _mask(s, OFF_STICKS, R, C)
    block = _mask(s, OFF_WHEAT, R, C) | _mask(s, OFF_BREAD, R, C)

    on_sticks = bool(_bit(sk, pos))
    at_goal = hand == H_HAMMER and on_sticks

    # exact remaining actions to the house
    if at_goal:
        steps, mask, status = 0, 0, "ok"
    else:
        steps, mask, status = _solve(R, C, pos, hand, hl, al, rk, tr, ch, sk, block)
    pot_steps = float(steps) if steps >= 0 else POT_NORM

    # optimal first actions (multi-hot over N, S, W, E, pick, drop)
    opt_ok = status == "ok" and steps > 0
    opt = [float(opt_ok and bool((mask >> a) & 1)) for a in (0, 1, 2, 3, A_PICK, A_DROP)]

    # local movement: walkable without a tool, or clearable with the tool in hand
    walk, clear = [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            b = 1 << (GRID * nr + nc)
            is_rock = bool(rk & b)
            is_tree = bool(tr & b)
            walk.append(float(not is_rock and not is_tree))
            clear.append(float((is_rock and hand == H_HAMMER) or (is_tree and hand == H_AXE)))
        else:
            walk.append(0.0)
            clear.append(0.0)

    cells_sk = [q for q in range(CELLS) if _bit(sk, q)]
    manh_ah = _man(pos, hl) / span if hammer_ground else 0.0
    manh_aa = _man(pos, al) / span if axe_ground else 0.0
    manh_as = min(_man(pos, q) for q in cells_sk) / span if cells_sk else 1.0
    manh_hs = min(_man(hl, q) for q in cells_sk) / span if (cells_sk and hammer_ground) else 0.0

    def frac(m):
        return bin(m).count("1") / CELLS

    vals = {
        "agent_row_norm": ar / max(R - 1, 1),
        "agent_col_norm": ac / max(C - 1, 1),
        "map_rows_norm": R / GRID,
        "map_cols_norm": C / GRID,
        "hand_empty": float(hand == H_NONE),
        "hand_hammer": float(hand == H_HAMMER),
        "hand_axe": float(hand == H_AXE),
        "hand_sticks": float(hand == H_STICKS),
        "hammer_on_ground": float(hammer_ground),
        "axe_on_ground": float(axe_ground),
        "hammer_on_agent_cell": float(hammer_ground and hl == pos),
        "axe_on_agent_cell": float(axe_ground and al == pos),
        "on_sticks_cell": float(on_sticks),
        "at_goal": float(at_goal),
        "planner_ok": float(status == "ok"),
        "planner_cap": float(status == "cap"),
        "planner_dead": float(status == "dead"),
        "potential_steps_norm": min(pot_steps, POT_NORM) / POT_NORM,
        "opt_pick": opt[4],
        "opt_drop": opt[5],
        "manh_agent_hammer": manh_ah,
        "manh_agent_axe": manh_aa,
        "manh_agent_sticks": manh_as,
        "manh_hammer_sticks": manh_hs,
        "rock_frac": frac(rk),
        "tree_frac": frac(tr),
        "chopped_frac": frac(ch),
        "sticks_frac": frac(sk),
        "drop_ok_here": float(hand != H_NONE and _can_drop(pos, hl, al, rk, tr, ch, sk, block)),
        "hand_full_hammer_on_ground": float(hand != H_NONE and hammer_ground),
    }
    for name, o in zip(("N", "S", "W", "E"), opt[:4]):
        vals[f"opt_move_{name}"] = o
    for name, w, cl in zip(("N", "S", "W", "E"), walk, clear):
        vals[f"can_walk_{name}"] = w
        vals[f"can_clear_{name}"] = cl

    extra = np.array([vals[n] for n in EXTRA_NAMES], dtype=np.float64)
    assert extra.shape[0] == N_EXTRA
    return np.concatenate([s, extra]).astype(np.float32)


def _potential(updated_s):
    """Phi(s) = -STEP_COST * (remaining actions to the house).
    Phi = 0 at the goal. Unreachable states get -STEP_COST * POT_NORM."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < N_UPDATED:
        raise ValueError("updated_s must come from revise_state")
    if u[IDX["at_goal"]] > 0.5:
        return 0.0
    steps = round(u[IDX["potential_steps_norm"]] * POT_NORM)
    return float(-STEP_COST * steps)


def intrinsic_reward(updated_s, prev_updated_s=None, gamma=GAMMA):
    """Policy-invariant potential-based shaping.
      With prev_updated_s (recommended, use every step):
          r_int = gamma * Phi(updated_s) - Phi(prev_updated_s)
          Add r_int to the environment reward.
      Without prev_updated_s: returns Phi(updated_s) only. Do not use that value
          as a per-step reward; it is not policy-invariant."""
    phi_next = _potential(updated_s)
    if prev_updated_s is None:
        return phi_next
    return float(gamma * phi_next - _potential(prev_updated_s))
