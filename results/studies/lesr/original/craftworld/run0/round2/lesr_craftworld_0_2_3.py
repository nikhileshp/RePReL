import numpy as np
from functools import lru_cache

# ============================ source layout (227-dim spec) ============================
SRC_DIM = 227
G = 6                                   # each 6x6 block is row-major: cell (r, c) -> base + 6*r + c
OFF_ROCK, OFF_TREE, OFF_CHOP = 11, 47, 83
OFF_STICK, OFF_WHEAT, OFF_BREAD = 119, 155, 191

# ============================ rule assumptions and constants ============================
STEP_COST = 0.1                 # env cost per action; the potential is expressed in these units
GAMMA = 0.99
MOVE_INTO_CLEARED = True        # ASSUMPTION: after a rock is removed or a tree chopped, the agent steps
                                # into that cell. Set False if the env leaves the agent in place.
MAX_NODES = 30000               # planner cap per state; beyond it a Manhattan fallback is used
UNREACH_STEPS = 150.0           # distance used when the house cannot be reached (also the cap)

HELD = 36                       # item location code: carried by the agent
ABSENT = 37                     # item location code: not on the map
ACT_N, ACT_S, ACT_W, ACT_E, ACT_PICK, ACT_DROP = range(6)
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # index 0..3 == ACT_N, ACT_S, ACT_W, ACT_E
DIR_NAMES = ("N", "S", "W", "E")
OPT_NAMES = ("N", "S", "W", "E", "PICK", "DROP")

# ============================ appended features (updated_s[227:]) ============================
EXTRA_NAMES = (
    ["agent_row_norm", "agent_col_norm", "map_rows_norm", "map_cols_norm",
     "hand_empty", "holds_hammer", "holds_axe", "holds_sticks",
     "hammer_on_ground", "axe_on_ground", "hammer_under_agent", "axe_under_agent",
     "on_sticks", "goal_ready", "planner_exact", "planner_reachable",
     "remaining_norm", "remaining_raw"]
    + [f"walk_{d}" for d in DIR_NAMES]          # plain move possible
    + [f"clear_{d}" for d in DIR_NAMES]         # obstacle clearable with the tool in hand
    + [f"need_hammer_{d}" for d in DIR_NAMES]   # rock that needs the hammer
    + [f"need_axe_{d}" for d in DIR_NAMES]      # tree that needs the axe
    + ["manh_agent_hammer", "manh_agent_axe", "manh_agent_sticks", "manh_hammer_sticks",
       "rock_frac", "tree_frac", "chop_frac", "sticks_frac"]
    + [f"opt_act_{o}" for o in OPT_NAMES]       # first action of one optimal plan
)
N_EXTRA = len(EXTRA_NAMES)                      # 48
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ============================ helpers ============================
def _mask(s, base, R, C):
    """Bitmask over the R x C map (bit = G*r + c) read from one 6x6 source block."""
    m = 0
    for r in range(R):
        for c in range(C):
            if s[base + G * r + c] > 0.5:
                m |= 1 << (G * r + c)
    return m


def _cells(mask):
    return [q for q in range(G * G) if (mask >> q) & 1]


def _popcount(mask):
    return bin(mask).count("1")


def _manh(a, b):
    """Manhattan distance between two cell indices."""
    return abs(a // G - b // G) + abs(a % G - b % G)


def _loc(row, col, R, C):
    if row < 0 or col < 0:
        return ABSENT
    r, c = int(round(float(row))), int(round(float(col)))
    return G * r + c if (0 <= r < R and 0 <= c < C) else ABSENT


def _fallback(pos, ham, axe, stk, stick_cells):
    """Manhattan estimate, used only when the exact search hits MAX_NODES."""
    if not stick_cells:
        return None
    if ham == HELD:
        return float(min(_manh(pos, q) for q in stick_cells))
    if ham == ABSENT:
        return None
    pre = 1.0 + (1.0 if (axe == HELD or stk) else 0.0)   # pick up (+ drop if hand is full)
    return float(_manh(pos, ham) + pre + min(_manh(ham, q) for q in stick_cells))


# ============================ exact planner ============================
def _successors(st, R, C, static):
    """All (is_goal, action, next_state) triples reachable in one action.
    State: (pos, ham, axe, stk, rock, tree, chop, sticks)
      ham, axe : cell index, HELD, or ABSENT
      stk      : True if the agent holds sticks
      rock, tree, chop, sticks : bitmasks; static (wheat|bread) is fixed."""
    p, ham, axe, stk, rock, tree, chop, sticks = st
    r, c = divmod(p, G)
    out = []

    # movement, with rock removal (hammer) and tree chopping (axe)
    for act, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = G * nr + nc
        b = 1 << q
        if rock & b:
            if ham == HELD:
                to = q if MOVE_INTO_CLEARED else p
                out.append((False, act, (to, ham, axe, stk, rock & ~b, tree, chop, sticks)))
        elif tree & b:
            if axe == HELD:
                to = q if MOVE_INTO_CLEARED else p
                out.append((False, act, (to, ham, axe, stk, rock, tree & ~b, chop | b, sticks)))
        elif ham == HELD and (sticks & b):
            out.append((True, act, None))           # step onto sticks while holding hammer: house built
        else:
            out.append((False, act, (q, ham, axe, stk, rock, tree, chop, sticks)))

    # pick up (empty hand, item on own cell) or drop (hand full, own cell otherwise empty)
    b = 1 << p
    hand_empty = (not stk) and ham != HELD and axe != HELD
    if hand_empty:
        if ham == p:
            out.append((False, ACT_PICK, (p, HELD, axe, stk, rock, tree, chop, sticks)))
        if axe == p:
            out.append((False, ACT_PICK, (p, ham, HELD, stk, rock, tree, chop, sticks)))
        if sticks & b:
            out.append((False, ACT_PICK, (p, ham, axe, True, rock, tree, chop, sticks & ~b)))
    else:
        occupied = bool((rock | tree | chop | sticks | static) & b) or ham == p or axe == p
        if not occupied:
            if ham == HELD:
                nxt = (p, p, axe, stk, rock, tree, chop, sticks)
            elif axe == HELD:
                nxt = (p, ham, p, stk, rock, tree, chop, sticks)
            else:
                nxt = (p, ham, axe, False, rock, tree, chop, sticks | b)
            out.append((False, ACT_DROP, nxt))
    return out


@lru_cache(maxsize=200000)
def _solve(R, C, pos, ham, axe, stk, rock, tree, chop, sticks, static):
    """Exact layered BFS over joint task states.
    Returns (steps, first_action, status):
      status 'exact': steps >= 0 is the minimum number of actions to the house,
                      steps == -1 means unreachable;
      status 'cap'  : node cap hit, result unknown."""
    if ham == HELD and (sticks >> pos) & 1:
        return 0, -1, "exact"
    if ham == ABSENT or (sticks == 0 and not stk):
        return -1, -1, "exact"                      # no hammer to use, or no sticks to stand on

    start = (pos, ham, axe, stk, rock, tree, chop, sticks)
    first = {start: -1}                             # state -> first action of one shortest plan
    frontier = [start]
    depth = 0
    while frontier:
        depth += 1
        nxt_frontier = []
        for st in frontier:
            fa = first[st]
            for is_goal, act, nxt in _successors(st, R, C, static):
                f = fa if fa >= 0 else act
                if is_goal:
                    return depth, f, "exact"
                if nxt not in first:
                    if len(first) >= MAX_NODES:
                        return -1, -1, "cap"
                    first[nxt] = f
                    nxt_frontier.append(nxt)
        frontier = nxt_frontier
    return -1, -1, "exact"


# ============================ public API ============================
def revise_state(s):
    """Return updated_s = concat(s[0:227] as float32, N_EXTRA task features)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(round(float(s[0])), 1, G))
    C = int(np.clip(round(float(s[1])), 1, G))
    ar = int(np.clip(round(float(s[2])), 0, R - 1))
    ac = int(np.clip(round(float(s[3])), 0, C - 1))
    pos = G * ar + ac

    hold_h = bool(s[6] > 0.5)
    hold_a = bool(s[9] > 0.5)
    stk = bool(s[10] > 0.5) and not hold_h and not hold_a
    ham = HELD if hold_h else _loc(s[4], s[5], R, C)
    axe = HELD if hold_a else _loc(s[7], s[8], R, C)

    rock = _mask(s, OFF_ROCK, R, C)
    tree = _mask(s, OFF_TREE, R, C)
    chop = _mask(s, OFF_CHOP, R, C)
    sticks = _mask(s, OFF_STICK, R, C)
    static = _mask(s, OFF_WHEAT, R, C) | _mask(s, OFF_BREAD, R, C)
    stick_cells = _cells(sticks)

    on_sticks = bool((sticks >> pos) & 1)
    goal_ready = (ham == HELD) and on_sticks

    # ---- exact remaining steps, with fallback ----
    if goal_ready:
        dist, first, status = 0, -1, "exact"
    else:
        dist, first, status = _solve(R, C, pos, ham, axe, stk,
                                     rock, tree, chop, sticks, static)
    if status == "exact":
        exact = 1.0
        plan = float(dist) if dist >= 0 else None
    else:
        exact = 0.0
        plan = _fallback(pos, ham, axe, stk, stick_cells)
        first = -1
    reachable = plan is not None
    remaining = min(plan, UNREACH_STEPS) if reachable else UNREACH_STEPS
    opt_ok = (status == "exact") and reachable and plan > 0 and first >= 0

    # ---- Manhattan geometry, normalised by the largest on-map distance ----
    span = float(max(R + C - 2, 1))
    manh_ah = min(_manh(pos, ham) / span, 1.0) if ham < HELD else 0.0
    manh_aa = min(_manh(pos, axe) / span, 1.0) if axe < HELD else 0.0
    manh_as = (min(min(_manh(pos, q) for q in stick_cells) / span, 1.0)
               if stick_cells else 1.0)
    manh_hs = (min(min(_manh(ham, q) for q in stick_cells) / span, 1.0)
               if (ham < HELD and stick_cells) else 0.0)

    # ---- local movement and tool needs in N, S, W, E ----
    walk, clear, need_h, need_a = [], [], [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            q = G * nr + nc
            is_rock = bool((rock >> q) & 1)
            is_tree = bool((tree >> q) & 1)
            walk.append(float(not is_rock and not is_tree))
            clear.append(float((is_rock and ham == HELD) or (is_tree and axe == HELD)))
            need_h.append(float(is_rock and ham != HELD))
            need_a.append(float(is_tree and axe != HELD))
        else:
            walk.append(0.0)
            clear.append(0.0)
            need_h.append(0.0)
            need_a.append(0.0)

    opt = [0.0] * len(OPT_NAMES)
    if opt_ok:
        opt[first] = 1.0

    cells = float(G * G)
    vals = {
        "agent_row_norm": ar / (R - 1) if R > 1 else 0.0,
        "agent_col_norm": ac / (C - 1) if C > 1 else 0.0,
        "map_rows_norm": R / G,
        "map_cols_norm": C / G,
        "hand_empty": float((not stk) and ham != HELD and axe != HELD),
        "holds_hammer": float(ham == HELD),
        "holds_axe": float(axe == HELD),
        "holds_sticks": float(stk),
        "hammer_on_ground": float(ham < HELD),
        "axe_on_ground": float(axe < HELD),
        "hammer_under_agent": float(ham == pos),
        "axe_under_agent": float(axe == pos),
        "on_sticks": float(on_sticks),
        "goal_ready": float(goal_ready),
        "planner_exact": exact,
        "planner_reachable": float(reachable),
        "remaining_norm": remaining / UNREACH_STEPS,
        "remaining_raw": float(remaining),
        "manh_agent_hammer": manh_ah,
        "manh_agent_axe": manh_aa,
        "manh_agent_sticks": manh_as,
        "manh_hammer_sticks": manh_hs,
        "rock_frac": _popcount(rock) / cells,
        "tree_frac": _popcount(tree) / cells,
        "chop_frac": _popcount(chop) / cells,
        "sticks_frac": _popcount(sticks) / cells,
    }
    for i, d in enumerate(DIR_NAMES):
        vals[f"walk_{d}"] = walk[i]
        vals[f"clear_{d}"] = clear[i]
        vals[f"need_hammer_{d}"] = need_h[i]
        vals[f"need_axe_{d}"] = need_a[i]
    for i, o in enumerate(OPT_NAMES):
        vals[f"opt_act_{o}"] = opt[i]

    extra = np.array([vals[n] for n in EXTRA_NAMES], dtype=np.float32)
    return np.concatenate([s.astype(np.float32), extra]).astype(np.float32)


def _is_goal(u):
    """Terminal check from source dims: holding the hammer while standing on a sticks cell."""
    ar = int(np.clip(round(float(u[2])), 0, G - 1))
    ac = int(np.clip(round(float(u[3])), 0, G - 1))
    return bool(u[6] > 0.5 and u[OFF_STICK + G * ar + ac] > 0.5)


def _potential(updated_s):
    """Phi(s) = -STEP_COST * remaining_steps(s). Phi = 0 at the house."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] != SRC_DIM + N_EXTRA:
        raise ValueError(f"updated_s must come from revise_state (length {SRC_DIM + N_EXTRA})")
    if _is_goal(u):
        return 0.0
    return -STEP_COST * float(u[IDX["remaining_raw"]])


def intrinsic_reward(updated_s, prev_updated_s=None, gamma=GAMMA):
    """Policy-invariant potential-based shaping:
        r_int = gamma * Phi(updated_s) - Phi(prev_updated_s)
    Add r_int to the environment reward at every step. Shaping sums to the
    initial potential, so it does not change the optimal policy.

    With prev_updated_s=None this returns Phi(updated_s) itself. That is a
    potential, not a per-step reward, so pass the previous state during training."""
    phi_next = _potential(updated_s)
    if prev_updated_s is None:
        return float(phi_next)
    return float(gamma * phi_next - _potential(prev_updated_s))
