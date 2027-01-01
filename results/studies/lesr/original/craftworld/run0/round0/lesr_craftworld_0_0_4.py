import numpy as np
from collections import deque

# ---------------- layout of the source state s (fixed 6x6 blocks, stride 6) ----------------
ROCK0, TREE0, CHOP0, STICK0, WHEAT0, BREAD0 = 11, 47, 83, 119, 155, 191
SRC_DIM = 227
EXTRA_DIM = 27                    # extra dims appended by revise_state
PLAN_IDX = SRC_DIM + 25           # index of normalized planner distance in updated_s
REACH_IDX = SRC_DIM + 26          # index of "goal reachable" flag in updated_s

# ---------------- planner constants ----------------
H_NONE, H_HAM, H_AXE = 0, 1, 2    # hand codes
HELD = -1                         # item location when carried
NOT_EXIST = -2                    # item location when absent
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E
MAX_NODES = 100_000               # BFS cap; exceeding it returns -1

# ---------------- reward constants ----------------
PLAN_NORM = 100.0                 # normalizer for planner distance
UNREACH_STEPS = 60.0              # distance used as penalty when goal unreachable
SHAPING_SCALE = 0.1               # scale of intrinsic reward (env step cost is -0.1)
GAMMA = 0.99


def _bits(vec, offset, R, C):
    """Read a 6x6 binary block into a bitmask indexed by 6*row + col."""
    m = 0
    for r in range(R):
        for c in range(C):
            if vec[offset + 6 * r + c] > 0.5:
                m |= 1 << (6 * r + c)
    return m


def _plan_steps(R, C, pos, hand, ham, axe, rock, tree, chop, sticks, static_occ):
    """Exact unit-cost BFS over the full task state.
    Returns the minimum number of steps to the house, or -1 if unreachable / cap exceeded."""

    def bit(m, i):
        return (m >> i) & 1

    if hand == H_HAM and bit(sticks, pos):
        return 0

    start = (pos, hand, ham, axe, rock, tree, chop)
    dist = {start: 0}
    queue = deque([start])

    while queue:
        st = queue.popleft()
        p, h, hm, ax, rk, tr, ch = st
        d = dist[st]
        r, c = divmod(p, 6)
        succ = []

        # 1) movement / clearing
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < R and 0 <= nc < C):
                continue
            q = 6 * nr + nc
            if bit(rk, q):                                   # rock: needs hammer
                if h == H_HAM:
                    succ.append((p, h, hm, ax, rk & ~(1 << q), tr, ch))
            elif bit(tr, q):                                 # standing tree: needs axe
                if h == H_AXE:
                    succ.append((p, h, hm, ax, rk, tr & ~(1 << q), ch | (1 << q)))
            else:                                            # passable cell
                if h == H_HAM and bit(sticks, q):
                    return d + 1                             # house built
                succ.append((q, h, hm, ax, rk, tr, ch))

        # 2) pick up (empty hand, item on own cell)
        if h == H_NONE:
            if hm == p:
                succ.append((p, H_HAM, HELD, ax, rk, tr, ch))
            if ax == p:
                succ.append((p, H_AXE, hm, HELD, rk, tr, ch))
        # 3) drop (carrying an item, own cell otherwise empty)
        elif h in (H_HAM, H_AXE):
            free = (not bit(static_occ, p)) and (not bit(ch, p)) and hm != p and ax != p
            if free:
                if h == H_HAM:
                    succ.append((p, H_NONE, p, ax, rk, tr, ch))
                else:
                    succ.append((p, H_NONE, hm, p, rk, tr, ch))

        for nxt in succ:
            if nxt not in dist:
                if len(dist) >= MAX_NODES:
                    return -1
                dist[nxt] = d + 1
                queue.append(nxt)

    return -1


def revise_state(s):
    """Return updated_s = concat(s[0:227], 27 task-related features)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    R = min(max(int(round(s[0])), 1), 6)
    C = min(max(int(round(s[1])), 1), 6)
    ar, ac = int(round(s[2])), int(round(s[3]))
    pos = 6 * ar + ac

    def bit(m, i):
        return (m >> i) & 1

    # --- inventory ---
    hand = H_HAM if s[6] > 0.5 else (H_AXE if s[9] > 0.5 else H_NONE)
    holds_sticks = s[10] > 0.5
    ham = HELD if hand == H_HAM else (6 * int(s[4]) + int(s[5]) if s[4] >= 0 else NOT_EXIST)
    axe = HELD if hand == H_AXE else (6 * int(s[7]) + int(s[8]) if s[7] >= 0 else NOT_EXIST)

    # --- map masks ---
    rock = _bits(s, ROCK0, R, C)
    tree = _bits(s, TREE0, R, C)
    chop = _bits(s, CHOP0, R, C)
    sticks = _bits(s, STICK0, R, C)
    static_occ = sticks | _bits(s, WHEAT0, R, C) | _bits(s, BREAD0, R, C)
    N = R * C
    span = max(R + C - 2, 1)

    # --- item features ---
    def item_feat(loc):
        if loc == HELD:
            return 0.0
        if loc < 0:
            return 1.0
        r, c = divmod(loc, 6)
        return min((abs(r - ar) + abs(c - ac)) / span, 1.0)

    st_d = [abs(r - ar) + abs(c - ac)
            for r in range(R) for c in range(C) if bit(sticks, 6 * r + c)]
    sticks_dist = min(min(st_d) / span, 1.0) if st_d else 1.0

    # --- local move / clear feasibility in the 4 directions ---
    move_ok, tool_ok = [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < R and 0 <= nc < C:
            q = 6 * nr + nc
            move_ok.append(float(not bit(rock, q) and not bit(tree, q)))
            tool_ok.append(float((bit(rock, q) and hand == H_HAM) or
                                 (bit(tree, q) and hand == H_AXE)))
        else:
            move_ok.append(0.0)
            tool_ok.append(0.0)

    on_sticks = float(bit(sticks, pos))
    goal = float(hand == H_HAM and on_sticks)

    # --- planner: exact remaining steps ---
    if holds_sticks:
        plan = -1
    else:
        plan = _plan_steps(R, C, pos, hand, ham, axe, rock, tree, chop, sticks, static_occ)
    plan_norm = min(plan / PLAN_NORM, 1.0) if plan >= 0 else 1.0
    reach = 1.0 if plan >= 0 else 0.0

    extras = [
        ar / max(R - 1, 1), ac / max(C - 1, 1),                       # 0-1  position
        float(s[6] < 0.5 and s[9] < 0.5 and s[10] < 0.5),             # 2    hand empty
        float(s[6] > 0.5), float(s[9] > 0.5), float(s[10] > 0.5),     # 3-5  hand contents
        float(ham == NOT_EXIST + 0 or (ham >= 0)),                    # 6    hammer on ground
        float(axe >= 0),                                              # 7    axe on ground
        item_feat(ham), item_feat(axe),                               # 8-9  item distance
        sticks_dist,                                                  # 10   nearest sticks
        pc(rock) / N if False else bin(rock).count("1") / N,          # 11   rock fraction
        bin(tree).count("1") / N,                                     # 12   standing trees
        bin(chop).count("1") / N,                                     # 13   chopped trees
        bin(sticks).count("1") / N,                                   # 14   sticks cells
        *move_ok,                                                     # 15-18 walk N,S,W,E
        *tool_ok,                                                     # 19-22 clear N,S,W,E
        on_sticks, goal,                                              # 23-24
        plan_norm, reach,                                             # 25-26 planner
    ]
    extras = np.asarray(extras, dtype=np.float64)
    assert extras.shape[0] == EXTRA_DIM
    return np.concatenate([s[:SRC_DIM], extras])


def _potential(updated_s):
    """Phi(s) = -(steps to goal). Goal states have Phi = 0."""
    if updated_s[REACH_IDX] < 0.5:
        d = UNREACH_STEPS
    else:
        d = updated_s[PLAN_IDX] * PLAN_NORM
    return -d


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping: r = scale * (gamma * Phi(s') - Phi(s)).
    Returns 0 on the first call of an episode (no previous state)."""
    if prev_updated_s is None:
        return 0.0
    return SHAPING_SCALE * (GAMMA * _potential(updated_s) - _potential(prev_updated_s))
