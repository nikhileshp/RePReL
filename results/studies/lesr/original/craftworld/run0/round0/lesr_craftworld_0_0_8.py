import numpy as np
from collections import deque

# ---- layout of the source state (from the task spec) ----
SRC_DIM = 227
ROCK_BASE = 11      # s[11:47]   rock 6x6, row-major
TREE_BASE = 47      # s[47:83]   tree 6x6
STICK_BASE = 119    # s[119:155] sticks 6x6

# ---- scaling constants ----
MAX_MANHATTAN = 10.0   # largest Manhattan distance on a 6x6 map
MAX_PATH = 36.0        # normalisation for BFS path lengths
NCELLS = 36.0
MAX_REMAIN = 72.0      # cap for "no route" estimate, in steps
STEP_COST = 0.1        # cost per move from the task
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))

# index of the relaxed remaining-steps feature in updated_s
IDX_REMAIN_NORM = 239


def _grid(s, base, rows, cols):
    """Boolean rows x cols mask read from one 6x6 block of the source state."""
    g = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            g[r, c] = s[base + 6 * r + c] > 0.5
    return g


def _bfs(start, goal, enterable):
    """Fewest moves from `start` onto a cell in `goal`, or -1 if impossible.
    Stepping onto a goal cell counts as a move. The start cell only counts
    if the agent walks back onto it."""
    rows, cols = enterable.shape
    seen = np.zeros((rows, cols), dtype=bool)
    seen[start[0], start[1]] = True
    queue = deque([(start[0], start[1], 0)])
    while queue:
        r, c, d = queue.popleft()
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or not enterable[nr, nc]:
                continue
            if goal[nr, nc]:
                return d + 1
            if not seen[nr, nc]:
                seen[nr, nc] = True
                queue.append((nr, nc, d + 1))
    return -1


def _norm_dist(d):
    """Normalise a BFS distance to [0, 1]. Unreachable (-1) maps to 1.0."""
    if d < 0:
        return 1.0
    return min(float(d), MAX_PATH) / MAX_PATH


def revise_state(s):
    """Return the 227 source dims followed by 16 task features (243 total).

    Appended features, updated_s index in brackets:
      [227] hand_empty                  [235] strict_hammer_reachable
      [228] hand_holds_axe_or_sticks    [236] strict_hammer_dist_norm
      [229] hammer_needs_pickup         [237] strict_sticks_reachable
      [230] axe_needs_pickup            [238] strict_sticks_dist_norm
      [231] at_goal                     [239] relaxed_remaining_steps_norm
      [232] manhattan agent->hammer     [240] n_sticks_norm
      [233] manhattan agent->sticks     [241] n_rock_norm
      [234] manhattan agent->axe        [242] n_tree_norm
    """
    s = np.asarray(s, dtype=np.float64).reshape(-1)[:SRC_DIM]

    rows = int(np.clip(round(s[0]), 1, 6))
    cols = int(np.clip(round(s[1]), 1, 6))
    ar, ac = int(s[2]), int(s[3])

    def on_map(r, c):
        return 0 <= r < rows and 0 <= c < cols

    hold_h = s[6] > 0.5
    hold_a = s[9] > 0.5
    hold_s = s[10] > 0.5

    rock = _grid(s, ROCK_BASE, rows, cols)
    tree = _grid(s, TREE_BASE, rows, cols)
    sticks = _grid(s, STICK_BASE, rows, cols)
    n_sticks = int(sticks.sum())

    # hammer / axe locations (-1 means absent)
    hammer_known = bool(s[4] >= 0 and s[5] >= 0 and on_map(int(s[4]), int(s[5])))
    hr, hc = (int(s[4]), int(s[5])) if hammer_known else (-1, -1)
    axe_known = bool(s[7] >= 0 and s[8] >= 0 and on_map(int(s[7]), int(s[8])))
    xr, xc = (int(s[7]), int(s[8])) if axe_known else (-1, -1)

    hammer_needs_pickup = hammer_known and not hold_h
    axe_needs_pickup = axe_known and not hold_a
    at_goal = bool(hold_h and on_map(ar, ac) and sticks[ar, ac])

    # passability
    enter_strict = (~rock | hold_h) & (~tree | hold_a)   # tools currently held
    enter_relaxed = np.ones((rows, cols), dtype=bool)    # tools assumed obtainable

    goal_hammer = np.zeros((rows, cols), dtype=bool)
    if hammer_known:
        goal_hammer[hr, hc] = True

    # strict distances: only current holdings are usable
    if hold_h:
        d_hammer_strict = 0
    elif not hammer_known:
        d_hammer_strict = -1
    elif (ar, ac) == (hr, hc):
        d_hammer_strict = 0
    else:
        d_hammer_strict = _bfs((ar, ac), goal_hammer, enter_strict)

    if at_goal:
        d_sticks_strict = 0
    elif n_sticks == 0:
        d_sticks_strict = -1
    else:
        d_sticks_strict = _bfs((ar, ac), sticks, enter_strict)

    # relaxed lower bound on remaining steps
    if hold_h:
        pickup_cost, drop_cost = 0, 0
        d_hammer_rel = 0
        sticks_start = (ar, ac)
    else:
        pickup_cost = 1
        drop_cost = 1 if (hold_a or hold_s) else 0
        if hammer_known:
            if (ar, ac) == (hr, hc):
                d_hammer_rel = 0
            else:
                d_hammer_rel = _bfs((ar, ac), goal_hammer, enter_relaxed)
            sticks_start = (hr, hc)
        else:
            d_hammer_rel = -1
            sticks_start = None

    if n_sticks == 0 or sticks_start is None:
        d_sticks_rel = -1
    else:
        d_sticks_rel = _bfs(sticks_start, sticks, enter_relaxed)

    if at_goal:
        remain = 0.0
    elif d_hammer_rel < 0 or d_sticks_rel < 0:
        remain = MAX_REMAIN
    else:
        remain = min(MAX_REMAIN,
                     float(pickup_cost + drop_cost + d_hammer_rel + d_sticks_rel))

    # Manhattan distances
    manh_hammer = (abs(hr - ar) + abs(hc - ac)) if hammer_needs_pickup else 0.0
    manh_axe = (abs(xr - ar) + abs(xc - ac)) if axe_needs_pickup else 0.0
    if n_sticks:
        cells = np.argwhere(sticks)
        manh_sticks = float(np.min(np.abs(cells[:, 0] - ar) + np.abs(cells[:, 1] - ac)))
    else:
        manh_sticks = MAX_MANHATTAN

    extra = np.array([
        float(not (hold_h or hold_a or hold_s)),        # 227 hand_empty
        float(hold_a or hold_s),                        # 228 hand holds axe or sticks
        float(hammer_needs_pickup),                     # 229
        float(axe_needs_pickup),                        # 230
        float(at_goal),                                 # 231
        min(manh_hammer / MAX_MANHATTAN, 1.0),          # 232
        min(manh_sticks / MAX_MANHATTAN, 1.0),          # 233
        min(manh_axe / MAX_MANHATTAN, 1.0),             # 234
        float(d_hammer_strict >= 0),                    # 235
        _norm_dist(d_hammer_strict),                    # 236
        float(d_sticks_strict >= 0),                    # 237
        _norm_dist(d_sticks_strict),                    # 238
        remain / MAX_REMAIN,                            # 239
        n_sticks / NCELLS,                              # 240
        float(rock.sum()) / NCELLS,                     # 241
        float(tree.sum()) / NCELLS,                     # 242
    ], dtype=np.float64)

    return np.concatenate([s, extra])


def intrinsic_reward(updated_s):
    """Potential-based intrinsic reward: Phi(s) = -STEP_COST * remaining_steps.

    Phi is 0 at the goal and at most -7.2 when no route is found.
    Use it as a potential: during training, feed the per-step bonus
    gamma * Phi(s') - Phi(s) (see shaped_reward below)."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u.shape[0] < IDX_REMAIN_NORM + 1:
        raise ValueError("updated_s must come from revise_state")

    # goal check from source dims: holding hammer while standing on sticks
    ar, ac = int(u[2]), int(u[3])
    if u[6] > 0.5 and u[STICK_BASE + 6 * ar + ac] > 0.5:
        return 0.0

    remain_steps = u[IDX_REMAIN_NORM] * MAX_REMAIN
    return float(-STEP_COST * remain_steps)


def shaped_reward(updated_s, next_updated_s, gamma=0.99):
    """Policy-invariant form of the intrinsic reward for the training loop."""
    return gamma * intrinsic_reward(next_updated_s) - intrinsic_reward(updated_s)
