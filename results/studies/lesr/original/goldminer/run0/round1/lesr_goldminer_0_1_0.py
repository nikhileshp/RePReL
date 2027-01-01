import heapq
import math
from functools import lru_cache

import numpy as np

# ---- constants --------------------------------------------------------------
N_SRC = 45            # updated_s[0:45] = source state, unchanged
GRID = 4              # source rock layout is a 4x4 block, row-major
N_EXTRA = 15          # updated_s[45:60] = task features
STEP_COST = 0.1       # environment cost per action
GAMMA = 0.99          # should match the RL discount factor
H_CAP = 60.0          # cap for the remaining-step estimate (steps)
FAIL_EXTRA = 10.0     # failure potential = -STEP_COST*(H_CAP+FAIL_EXTRA) = -7.0
MAX_EXPAND = 100000   # planner safety valve (expanded nodes)

EMPTY, LASER, BOMB, GOAL = 0, 1, 2, 3
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E
BIT_INTERACT = 1 << 4                        # pick / put / free hand / take gold


# ---- planner ----------------------------------------------------------------
def _successors(node, R, C, soft, rock, gold, supply):
    """Macro-actions from node = (pos, item, lloc, opened).
    pos: flat cell index; item: EMPTY/LASER/BOMB/GOAL;
    lloc: flat index of a laser lying on the floor, -1 if held or absent;
    opened: bitmask of rock cells already cleared earlier in the plan.
    Returns a list of (cost, next_node, action_bit)."""
    pos, item, lloc, opened = node
    r, c = divmod(pos, C)
    out = []
    for d, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        q = nr * C + nc
        bit = 1 << q
        if (not rock[q]) or (opened & bit):
            out.append((1.0, (q, item, lloc, opened), 1 << d))          # move
        elif item == LASER and q != gold:
            out.append((2.0, (q, item, lloc, opened | bit), 1 << d))    # fire + step in
        elif item == BOMB and soft[q]:
            out.append((2.0, (q, EMPTY, lloc, opened | bit), 1 << d))   # detonate + step in
    if item == EMPTY and lloc == pos:
        out.append((1.0, (pos, LASER, -1, opened), BIT_INTERACT))       # pick up laser
    if item == EMPTY and pos == supply:
        out.append((1.0, (pos, BOMB, lloc, opened), BIT_INTERACT))      # take bomb
    if item == LASER:
        out.append((1.0, (pos, EMPTY, pos, opened), BIT_INTERACT))      # put laser down
    if item == BOMB and R * C > 1:
        out.append((1.0, (pos, EMPTY, lloc, opened), BIT_INTERACT))     # detonate to free hand
    if item == EMPTY and pos == gold:
        out.append((1.0, (pos, GOAL, lloc, opened), BIT_INTERACT))      # pick up gold
    return out


@lru_cache(maxsize=8192)
def _plan(R, C, soft, rock, gold, supply, start_pos, item0, lloc0):
    """Exact min number of actions to hold the gold.
    Returns (cost, first_action_bitmask); cost is inf if no plan within H_CAP."""
    start = (start_pos, item0, lloc0, 0)
    dist = {start: 0.0}
    first = {start: 0}
    heap = [(0.0, start)]
    best, best_first, expanded = math.inf, 0, 0
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        if d > best or d > H_CAP:
            break
        if node[1] == GOAL:
            if d < best:
                best, best_first = d, first[node]
            else:
                best_first |= first[node]
            continue
        expanded += 1
        if expanded > MAX_EXPAND:          # safety valve: result may be approximate
            break
        for w, nxt, act in _successors(node, R, C, soft, rock, gold, supply):
            fa = act if d == 0.0 else first[node]   # first action from start
            nd = d + w
            old = dist.get(nxt, math.inf)
            if nd < old:
                dist[nxt] = nd
                first[nxt] = fa
                heapq.heappush(heap, (nd, nxt))
            elif nd == old:
                first[nxt] |= fa
    return best, best_first


def _hard_blocks_gold(R, C, hard, start, gold):
    """True if hard rock separates the robot from every cell adjacent to the gold."""
    if start == gold:
        return False
    gr, gc = divmod(gold, C)
    seen = {start}
    stack = [start]
    while stack:
        p = stack.pop()
        r, c = divmod(p, C)
        if abs(r - gr) + abs(c - gc) == 1:
            return False
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                q = nr * C + nc
                if q != gold and not hard[q] and q not in seen:
                    seen.add(q)
                    stack.append(q)
    return True


# ---- public API -------------------------------------------------------------
def revise_state(s):
    """Return updated_s = source 45 dims + 15 task features (length 60)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = min(max(int(round(float(s[0]))), 1), GRID)
    C = min(max(int(round(float(s[1]))), 1), GRID)

    def on_map(r, c):
        return 0 <= r < R and 0 <= c < C

    rr = min(max(int(round(float(s[2]))), 0), R - 1)
    rc = min(max(int(round(float(s[3]))), 0), C - 1)
    gr, gc = int(round(float(s[4]))), int(round(float(s[5])))
    lr, lc = int(round(float(s[7]))), int(round(float(s[8])))
    br, bc = int(round(float(s[10]))), int(round(float(s[11])))

    holds_gold = bool(s[6] > 0.5)
    holds_laser = bool(s[9] > 0.5)
    holds_bomb = bool(s[12] > 0.5)

    soft, hard = [], []
    for r in range(R):
        for c in range(C):
            soft.append(bool(s[13 + GRID * r + c] > 0.5))
            hard.append(bool(s[29 + GRID * r + c] > 0.5))
    rock = [a or b for a, b in zip(soft, hard)]
    n_rock = sum(rock)
    soft_t, rock_t, hard_t = tuple(soft), tuple(rock), tuple(hard)

    success = holds_gold
    gold_ok = (not holds_gold) and on_map(gr, gc)     # gold on map, not held
    failure = (not holds_gold) and (not gold_ok)      # gold destroyed
    gold_idx = gr * C + gc if gold_ok else -1
    supply_idx = br * C + bc if on_map(br, bc) else -1
    start_pos = rr * C + rc

    if holds_laser:
        item0, lloc0 = LASER, -1
    else:
        item0 = BOMB if holds_bomb else EMPTY
        lloc0 = lr * C + lc if on_map(lr, lc) else -1

    H_raw, first = math.inf, 0
    if gold_ok:
        H_raw, first = _plan(R, C, soft_t, rock_t, gold_idx, supply_idx,
                             start_pos, item0, lloc0)

    if success:
        H, reachable = 0.0, 1.0
    elif failure or not math.isfinite(H_raw):
        H, reachable = H_CAP, 0.0
    else:
        H, reachable = min(H_raw, H_CAP), 1.0

    opt = [0.0] * 5
    if gold_ok and math.isfinite(H_raw):
        for k in range(5):
            opt[k] = float((first >> k) & 1)

    needs_laser = 0.0
    if gold_ok:
        needs_laser = float(_hard_blocks_gold(R, C, hard_t, start_pos, gold_idx))

    max_d = max(R + C - 2, 1)
    dist_gold = (abs(rr - gr) + abs(rc - gc)) / max_d if gold_ok else 0.0

    extra = np.array([
        float(gold_ok),                                        # 45 gold exists
        float(gold_ok and rock[gold_idx]),                     # 46 gold cell still rock
        float(failure),                                        # 47 gold destroyed
        float(success or failure),                             # 48 episode over
        H / H_CAP,                                             # 49 remaining-steps potential
        reachable,                                             # 50 plan exists
        dist_gold,                                             # 51 Manhattan robot->gold
        float(not (holds_gold or holds_laser or holds_bomb)),  # 52 hand empty
        needs_laser,                                           # 53 hard rock blocks gold
        opt[0], opt[1], opt[2], opt[3],                        # 54-57 optimal N,S,W,E
        opt[4],                                                # 58 optimal pick/put/detonate
        n_rock / float(R * C),                                 # 59 remaining rock density
    ], dtype=np.float64)

    return np.concatenate([base, extra])


def _phi(u):
    if u[6] > 0.5:                     # gold held: best value
        return 0.0
    if u[47] > 0.5:                    # gold destroyed: lowest value
        return -STEP_COST * (H_CAP + FAIL_EXTRA)
    return -STEP_COST * u[49] * H_CAP  # live state: -0.1 * estimated steps


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping F = gamma*Phi(s') - Phi(s).
    Call as r = intrinsic_reward(updated_s, prev_updated_s) on every transition.
    Without prev_updated_s it returns 0.0 (no shaping) rather than a biased value."""
    if prev_updated_s is None:
        return 0.0
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _phi(u) - _phi(p))
