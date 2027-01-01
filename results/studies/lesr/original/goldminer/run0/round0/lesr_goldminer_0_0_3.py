import heapq
import itertools
import numpy as np

_N_SRC = 45            # length of the source state
_MAX_COST = 40.0       # clipping / normalisation constant for the planned cost
_UNREACHABLE = _MAX_COST


def _manhattan(r1, c1, r2, c2):
    return abs(r1 - r2) + abs(c1 - c2)


def _plan_cost(s, R, C):
    """Estimate the steps needed to end the episode by holding the gold.

    Dijkstra over (row, col, hand, laser_row, laser_col), where
      hand: 0 = empty, 1 = laser, 2 = bomb
      laser_row/laser_col: laser position on the ground, (-1, -1) if held or absent.
    Dug cells are not reopened inside the search (static-map heuristic).
    Returns (cost, reachable).
    """
    if s[6] == 1:                                  # gold already held
        return 0.0, True
    gr, gc = int(s[4]), int(s[5])
    if not (0 <= gr < R and 0 <= gc < C):          # no gold left on the map
        return 0.0, False

    soft = s[13:29].reshape(4, 4)[:R, :C] == 1
    hard = s[29:45].reshape(4, 4)[:R, :C] == 1
    if hard[gr, gc]:                               # bomb cannot open hard rock
        return _UNREACHABLE, False

    def inside(r, c):
        return 0 <= r < R and 0 <= c < C

    def is_open(r, c):
        return not (soft[r, c] or hard[r, c])

    hand0 = 1 if s[9] == 1 else (2 if s[12] == 1 else 0)
    if hand0 == 1 or s[7] < 0:
        laser0 = (-1, -1)
    else:
        laser0 = (int(s[7]), int(s[8]))
    bomb_r, bomb_c = int(s[10]), int(s[11])
    start = (int(s[2]), int(s[3]), hand0, laser0[0], laser0[1])

    GOAL = None
    counter = itertools.count()                    # heap tie-breaker
    best = {start: 0.0}
    heap = [(0.0, next(counter), start)]

    def push(cost, state):
        if cost < best.get(state, np.inf):
            best[state] = cost
            heapq.heappush(heap, (cost, next(counter), state))

    while heap:
        d, _, state = heapq.heappop(heap)
        if d > best.get(state, np.inf):
            continue
        if state is GOAL:
            return d, True

        r, c, h, lr, lc = state

        # Finishing moves
        if h == 0 and (r, c) == (gr, gc):          # gold cell is open: pick it up
            push(d + 1, GOAL)
        if h == 2 and _manhattan(r, c, gr, gc) == 1 and soft[gr, gc]:
            push(d + 3, GOAL)                      # detonate, step in, pick up

        # Pick up / put down tools (one item at a time)
        if h == 0 and (lr, lc) == (r, c):
            push(d + 1, (r, c, 1, -1, -1))
        if h == 0 and (r, c) == (bomb_r, bomb_c):
            push(d + 1, (r, c, 2, lr, lc))
        if h == 1:
            push(d + 1, (r, c, 0, r, c))           # put laser down here

        # Moves and digging
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not inside(nr, nc):
                continue
            if is_open(nr, nc):
                push(d + 1, (nr, nc, h, lr, lc))
            elif (nr, nc) != (gr, gc):             # never laser or bomb the gold cell
                if h == 1:                         # laser removes any rock
                    push(d + 2, (nr, nc, 1, -1, -1))
                elif h == 2 and soft[nr, nc]:      # bomb removes soft rock only
                    push(d + 2, (nr, nc, 0, lr, lc))

    return _UNREACHABLE, False


def revise_state(s):
    """Return the 45-dim source state followed by 13 task features (indices 45..57)."""
    s = np.asarray(s, dtype=np.float32).reshape(-1)[:_N_SRC]
    R, C = int(s[0]), int(s[1])
    rr, rc = int(s[2]), int(s[3])
    gr, gc = int(s[4]), int(s[5])
    lr, lc = int(s[7]), int(s[8])
    br, bc = int(s[10]), int(s[11])
    holds_gold = s[6] == 1
    holds_laser = s[9] == 1
    holds_bomb = s[12] == 1

    soft = s[13:29].reshape(4, 4)[:R, :C] == 1
    hard = s[29:45].reshape(4, 4)[:R, :C] == 1
    cells = max(R * C, 1)
    diag = max(R + C - 2, 1)                       # max Manhattan distance in the map

    gold_on_map = 0 <= gr < R and 0 <= gc < C
    gold_exists = 1.0 if (gold_on_map and not holds_gold) else 0.0
    hand_empty = 1.0 if not (holds_gold or holds_laser or holds_bomb) else 0.0
    gold_dist = _manhattan(rr, rc, gr, gc) / diag if gold_exists else 0.0
    gold_adjacent = 1.0 if (gold_exists and _manhattan(rr, rc, gr, gc) == 1) else 0.0
    gold_buried = 1.0 if (gold_exists and soft[gr, gc]) else 0.0
    laser_on_ground = 1.0 if (lr >= 0 and not holds_laser) else 0.0
    laser_dist = _manhattan(rr, rc, lr, lc) / diag if laser_on_ground else 0.0
    bomb_dist = _manhattan(rr, rc, br, bc) / diag if (br >= 0 and bc >= 0) else 0.0

    plan_cost, reachable = _plan_cost(s, R, C)
    plan_reachable = 1.0 if reachable else 0.0
    planned_cost_norm = min(plan_cost, _MAX_COST) / _MAX_COST if reachable else 1.0

    soft_frac = float(soft.sum()) / cells
    hard_frac = float(hard.sum()) / cells
    open_frac = float(cells - soft.sum() - hard.sum()) / cells

    extra = np.array([
        gold_exists,         # 45
        hand_empty,          # 46
        gold_dist,           # 47
        gold_adjacent,       # 48
        gold_buried,         # 49
        laser_on_ground,     # 50
        laser_dist,          # 51
        bomb_dist,           # 52
        planned_cost_norm,   # 53
        plan_reachable,      # 54
        soft_frac,           # 55
        hard_frac,           # 56
        open_frac,           # 57
    ], dtype=np.float32)

    return np.concatenate([s, extra]).astype(np.float32)


def intrinsic_reward(updated_s):
    """State-based shaping reward computed from updated_s (length 58)."""
    u = np.asarray(updated_s, dtype=np.float32).reshape(-1)

    if u[6] == 1:            # gold in hand: episode ends with the environment's +11
        return 0.0
    if u[45] == 0:           # gold gone: the environment's -11 already covers this
        return 0.0
    if u[54] == 0:           # no plan to the gold from here
        return -0.05

    progress = 1.0 - u[53]   # 0 = far from goal, 1 = goal reached
    r = 0.1 * progress

    # Bonus: next to buried gold while holding a bomb (ready to detonate)
    if u[48] == 1 and u[12] == 1:
        r += 0.05

    return float(r)
