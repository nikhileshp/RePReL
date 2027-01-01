import numpy as np
from collections import deque
from functools import lru_cache

# ---------------- source layout (227-dim spec, 6x6 blocks, row-major, stride 6) ----------------
SRC_DIM = 227
MAX_SIDE = 6
CELLS = MAX_SIDE * MAX_SIDE
ROCK_BASE = 11
TREE_BASE = 47
CHOP_BASE = 83
STICK_BASE = 119
WHEAT_BASE = 155
BREAD_BASE = 191

# ---------------- hand / item codes ----------------
HAND_NONE, HAND_HAM, HAND_AXE, HAND_SKT = 0, 1, 2, 3
HELD = -1          # item is in the agent's hand
NOT_EXIST = -2     # item is absent from the map

# ---------------- planner / reward constants ----------------
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E
MAX_NODES = 30000              # BFS cap; beyond it a heuristic fallback is used
PLAN_UNREACHABLE = -1
PLAN_CAPPED = -2
STEP_COST = 0.1                # environment cost per action
STEP_NORM = 200.0              # normaliser for step counts stored in the state
UNREACH_STEPS = 200.0          # potential penalty (in steps) for states with no route

# ---------------- extra features appended after the 227 source dims ----------------
EXTRA_NAMES = [
    "agent_row_norm", "agent_col_norm",                       # 0-1
    "hand_empty", "holds_hammer", "holds_axe", "holds_sticks",  # 2-5
    "hammer_on_ground", "axe_on_ground",                      # 6-7
    "on_hammer_cell", "on_axe_cell", "at_goal",               # 8-10
    "hand_blocks_hammer", "can_drop_here",                    # 11-12
    "walk_N", "walk_S", "walk_W", "walk_E",                   # 13-16 plain move possible
    "tool_N", "tool_S", "tool_W", "tool_E",                   # 17-20 tool clears this side now
    "feasible", "est_steps_norm", "exact_plan",               # 21-23
    "manh_agent_hammer", "manh_agent_axe",                    # 24-25
    "manh_agent_sticks", "manh_hammer_sticks",                # 26-27
    "rock_frac", "tree_frac", "chop_frac", "sticks_frac",     # 28-31
]
N_EXTRA = len(EXTRA_NAMES)                                    # 32
IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}


# ---------------- helpers ----------------
def _mask(vec, base, R, C):
    """Bitmask over the R x C map; bit (6*r + c) is set if the cell holds the object."""
    m = 0
    for r in range(R):
        for c in range(C):
            if vec[base + MAX_SIDE * r + c] > 0.5:
                m |= 1 << (MAX_SIDE * r + c)
    return m


def _item_loc(row, col, held, R, C):
    if held:
        return HELD
    r, c = int(round(row)), int(round(col))
    if 0 <= r < R and 0 <= c < C:
        return MAX_SIDE * r + c
    return NOT_EXIST


def _rc(q):
    return divmod(q, MAX_SIDE)


def _cells_of(mask):
    return [_rc(q) for q in range(CELLS) if (mask >> q) & 1]


def _is_free(p, ham, axe, rock, tree, chop, sticks, static_occ):
    """True if cell p can take a dropped item: no rock, tree, chopped tree, sticks,
    wheat, bread, and no other item lying there."""
    pb = 1 << p
    if (rock | tree | chop | sticks | static_occ) & pb:
        return False
    return ham != p and axe != p


def _fallback_steps(R, C, pos, hand, ham, sticks):
    """Manhattan-based estimate, used only when the exact search hits MAX_NODES."""
    cells = _cells_of(sticks)
    if not cells:
        return PLAN_UNREACHABLE
    ar, ac = _rc(pos)

    def near(r, c):
        return min(abs(r - y) + abs(c - x) for y, x in cells)

    if hand == HAND_HAM:
        return near(ar, ac)
    if ham < 0:                       # hammer absent or held by someone else
        return PLAN_UNREACHABLE
    hr, hc = _rc(ham)
    to_ham = abs(hr - ar) + abs(hc - ac)
    drop_first = 0 if hand == HAND_NONE else 1
    return to_ham + 1 + drop_first + near(hr, hc)


# ---------------- exact planner ----------------
@lru_cache(maxsize=50000)
def _plan(R, C, pos, hand, ham, axe, rock, tree, chop, sticks, static_occ):
    """Fewest actions to the house from the given joint state.
    Returns an int >= 0, PLAN_UNREACHABLE, or PLAN_CAPPED if MAX_NODES is reached.

    Modelled rules:
      - moving into a rock with the hammer removes the rock; the agent stays put
      - moving into a tree with the axe chops it; the agent stays put, the cell becomes chopped
      - chopped cells are walkable but cannot receive a drop
      - picking up hammer/axe needs an empty hand and the item on the agent's cell
      - dropping needs a cell with no rock, tree, chopped tree, sticks, wheat, bread, or item
      - picking up sticks is never useful, so it is not modelled; dropping held sticks is
      - stepping onto a sticks cell while holding the hammer ends the episode (win)
    """
    if hand == HAND_HAM and (sticks >> pos) & 1:
        return 0

    start = (pos, hand, ham, axe, rock, tree, chop, sticks)
    seen = {start}
    queue = deque([(start, 0)])

    while queue:
        st, d = queue.popleft()
        p, h, hm, ax, rk, tr, ch, sk = st
        r, c = _rc(p)
        nexts = []

        # movement / clearing
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < R and 0 <= nc < C):
                continue
            q = MAX_SIDE * nr + nc
            qb = 1 << q
            if rk & qb:                                   # rock: hammer removes it
                if h == HAND_HAM:
                    nexts.append((p, h, hm, ax, rk & ~qb, tr, ch, sk))
            elif tr & qb:                                 # tree: axe chops it
                if h == HAND_AXE:
                    nexts.append((p, h, hm, ax, rk, tr & ~qb, ch | qb, sk))
            else:                                         # walkable cell
                if h == HAND_HAM and (sk & qb):
                    return d + 1                          # house built
                nexts.append((q, h, hm, ax, rk, tr, ch, sk))

        pb = 1 << p
        # pick up hammer / axe (empty hand, item on own cell)
        if h == HAND_NONE:
            if hm == p:
                nexts.append((p, HAND_HAM, HELD, ax, rk, tr, ch, sk))
            if ax == p:
                nexts.append((p, HAND_AXE, hm, HELD, rk, tr, ch, sk))
        # drop held item on a free cell
        else:
            if _is_free(p, hm, ax, rk, tr, ch, sk, static_occ):
                if h == HAND_HAM:
                    nexts.append((p, HAND_NONE, p, ax, rk, tr, ch, sk))
                elif h == HAND_AXE:
                    nexts.append((p, HAND_NONE, hm, p, rk, tr, ch, sk))
                else:  # HAND_SKT
                    nexts.append((p, HAND_NONE, hm, ax, rk, tr, ch, sk | pb))

        for nst in nexts:
            if nst not in seen:
                if len(seen) >= MAX_NODES:
                    return PLAN_CAPPED
                seen.add(nst)
                queue.append((nst, d + 1))

    return PLAN_UNREACHABLE


# ---------------- state revision ----------------
def revise_state(s):
    """Return updated_s = concat(s[0:227], 32 task features)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM} source dims, got {s.shape[0]}")

    R = int(np.clip(round(s[0]), 1, MAX_SIDE))
    C = int(np.clip(round(s[1]), 1, MAX_SIDE))
    ar, ac = int(round(s[2])), int(round(s[3]))
    agent_in = 0 <= ar < R and 0 <= ac < C
    pos = MAX_SIDE * ar + ac if agent_in else -1

    holds_h = s[6] > 0.5
    holds_a = s[9] > 0.5
    holds_s = s[10] > 0.5
    if holds_h:
        hand = HAND_HAM
    elif holds_a:
        hand = HAND_AXE
    elif holds_s:
        hand = HAND_SKT
    else:
        hand = HAND_NONE

    rock = _mask(s, ROCK_BASE, R, C)
    tree = _mask(s, TREE_BASE, R, C)
    chop = _mask(s, CHOP_BASE, R, C)
    sticks = _mask(s, STICK_BASE, R, C)
    static_occ = _mask(s, WHEAT_BASE, R, C) | _mask(s, BREAD_BASE, R, C)

    ham = _item_loc(s[4], s[5], hand == HAND_HAM, R, C)
    axe = _item_loc(s[7], s[8], hand == HAND_AXE, R, C)
    ham_ground = ham >= 0
    axe_ground = axe >= 0

    at_goal = agent_in and hand == HAND_HAM and bool((sticks >> pos) & 1)

    # exact remaining steps (with fallback if the search is capped)
    if not agent_in:
        steps, exact = PLAN_UNREACHABLE, 1
    elif at_goal:
        steps, exact = 0, 1
    else:
        steps = _plan(R, C, pos, hand, ham, axe, rock, tree, chop, sticks, static_occ)
        exact = 1
        if steps == PLAN_CAPPED:
            steps = _fallback_steps(R, C, pos, hand, ham, sticks)
            exact = 0
    feasible = steps >= 0
    est_norm = min(steps, STEP_NORM) / STEP_NORM if feasible else 1.0

    # local movement and tool-clearing in N, S, W, E
    walk, tool = [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if agent_in and 0 <= nr < R and 0 <= nc < C:
            qb = 1 << (MAX_SIDE * nr + nc)
            is_rock = bool(rock & qb)
            is_tree = bool(tree & qb)
            walk.append(float(not is_rock and not is_tree))
            tool.append(float((is_rock and hand == HAND_HAM) or
                              (is_tree and hand == HAND_AXE)))
        else:
            walk.append(0.0)
            tool.append(0.0)

    can_drop = agent_in and hand != HAND_NONE and _is_free(
        pos, ham, axe, rock, tree, chop, sticks, static_occ)

    # Manhattan distances, normalised by the largest on-map distance
    span = max(R + C - 2, 1)
    stick_cells = _cells_of(sticks)

    def manh(r1, c1, r2, c2):
        return abs(r1 - r2) + abs(c1 - c2)

    m_agent_ham = (manh(ar, ac, *_rc(ham)) / span) if (agent_in and ham_ground) else 0.0
    m_agent_axe = (manh(ar, ac, *_rc(axe)) / span) if (agent_in and axe_ground) else 0.0
    m_agent_sticks = (min(manh(ar, ac, y, x) for y, x in stick_cells) / span
                      if (agent_in and stick_cells) else 0.0)
    m_ham_sticks = (min(manh(*_rc(ham), y, x) for y, x in stick_cells) / span
                    if (ham_ground and stick_cells) else 0.0)

    extra = np.array([
        float(np.clip(ar / max(R - 1, 1), 0.0, 1.0)),
        float(np.clip(ac / max(C - 1, 1), 0.0, 1.0)),
        float(hand == HAND_NONE),
        float(hand == HAND_HAM),
        float(hand == HAND_AXE),
        float(hand == HAND_SKT),
        float(ham_ground),
        float(axe_ground),
        float(agent_in and ham == pos),
        float(agent_in and axe == pos),
        float(at_goal),
        float(ham_ground and hand not in (HAND_NONE, HAND_HAM)),
        float(can_drop),
        *walk,
        *tool,
        float(feasible),
        est_norm,
        float(exact),
        m_agent_ham,
        m_agent_axe,
        m_agent_sticks,
        m_ham_sticks,
        bin(rock).count("1") / CELLS,
        bin(tree).count("1") / CELLS,
        bin(chop).count("1") / CELLS,
        bin(sticks).count("1") / CELLS,
    ], dtype=np.float64)

    assert extra.shape[0] == N_EXTRA
    return np.concatenate([s, extra]).astype(np.float32)


# ---------------- intrinsic reward ----------------
def intrinsic_reward(updated_s):
    """Potential Phi(s) = -STEP_COST * (exact remaining steps).
    Phi = 0 at the goal (terminal), and Phi = -STEP_COST * UNREACH_STEPS when no route exists.
    For training use shaped_reward(prev, cur), not this value alone."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("updated_s must come from revise_state")

    R = int(np.clip(round(u[0]), 1, MAX_SIDE))
    C = int(np.clip(round(u[1]), 1, MAX_SIDE))
    ar, ac = int(round(u[2])), int(round(u[3]))
    # goal: holding the hammer while standing on a sticks cell (source dims s[6], s[119:155])
    if 0 <= ar < R and 0 <= ac < C and u[6] > 0.5 and \
            u[STICK_BASE + MAX_SIDE * ar + ac] > 0.5:
        return 0.0

    if u[IDX["feasible"]] < 0.5:
        steps = UNREACH_STEPS
    else:
        steps = round(u[IDX["est_steps_norm"]] * STEP_NORM)
    return float(-STEP_COST * steps)


def shaped_reward(prev_updated_s, updated_s, gamma=0.99):
    """Policy-invariant shaping for training: gamma * Phi(s') - Phi(s)."""
    return gamma * intrinsic_reward(updated_s) - intrinsic_reward(prev_updated_s)
