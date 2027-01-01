import numpy as np
from heapq import heappush, heappop

# ---------------- constants ----------------
N_SRC = 45                  # source state length; updated_s[0:45] is kept as-is
MAX_COST = 60.0             # cap for the remaining-step estimate H (steps)
PHI_SCALE = 0.1             # Phi(s) = -PHI_SCALE * H(s); matches the env step cost of 0.1

COST_FREE = 1.0             # enter a free cell (move)
COST_SOFT = 2.0             # clear soft rock (bomb or laser) + move into it
COST_HARD = 3.0             # clear hard rock (laser) + move + laser switch overhead
BOMB_PICKUP = 1.0           # pick up a bomb at the supply cell
GOLD_FREE_FINISH = 2.0      # move into the cleared gold cell + pick up the gold
GOLD_SOFT_FINISH = 3.0      # detonate bomb on gold + move in + pick up the gold

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _in_bounds(r, c, rows, cols):
    return 0 <= r < rows and 0 <= c < cols


def _decode_map(s, rows, cols):
    """Soft/hard rock masks for the rows x cols part of the 4x4 padded map."""
    soft = np.zeros((rows, cols), dtype=bool)
    hard = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            soft[r, c] = s[13 + 4 * r + c] > 0.5   # s[13:29] row-major soft rock
            hard[r, c] = s[29 + 4 * r + c] > 0.5   # s[29:45] row-major hard rock
    return soft, hard


def _dijkstra(entry_cost, rows, cols, src, blocked):
    """Min cost to reach each cell from src. Cost of a move = cost of the cell entered."""
    dist = np.full((rows, cols), np.inf)
    dist[src] = 0.0
    heap = [(0.0, src[0], src[1])]
    while heap:
        d, r, c = heappop(heap)
        if d > dist[r, c]:
            continue
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if not _in_bounds(nr, nc, rows, cols) or (nr, nc) in blocked:
                continue
            w = entry_cost[nr, nc]
            if np.isinf(w):
                continue
            nd = d + w
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heappush(heap, (nd, nr, nc))
    return dist


def _estimate_steps(soft, hard, robot, gold, gold_soft, holds_bomb, supply):
    """Approximate remaining steps to pick up the gold. Returns np.inf if unreachable."""
    rows, cols = soft.shape
    gr, gc = gold
    entry = np.where(soft, COST_SOFT, np.where(hard, COST_HARD, COST_FREE))
    blocked = {(gr, gc)}  # never path through the gold cell itself
    adj = [(gr + dr, gc + dc) for dr, dc in _DIRS if _in_bounds(gr + dr, gc + dc, rows, cols)]
    if not adj:
        return np.inf

    d_robot = _dijkstra(entry, rows, cols, robot, blocked)

    if not gold_soft:                       # gold cell already clear
        return float(min(d_robot[a] for a in adj) + GOLD_FREE_FINISH)
    if holds_bomb:                          # bomb in hand: go next to gold, detonate, enter, pick up
        return float(min(d_robot[a] for a in adj) + GOLD_SOFT_FINISH)
    if supply is None:                      # need a bomb but no supply exists
        return np.inf

    # Need a bomb: robot -> supply (pick up) -> adjacent to gold -> finish
    d_sup = _dijkstra(entry, rows, cols, supply, blocked)
    to_supply = d_robot[supply] + BOMB_PICKUP
    return float(to_supply + min(d_sup[a] for a in adj) + GOLD_SOFT_FINISH)


def revise_state(s):
    """Return updated_s = [source 45 dims] + [17 task-specific dims]."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    rows, cols = int(s[0]), int(s[1])
    rr, rc = int(s[2]), int(s[3])
    gr, gc = int(s[4]), int(s[5])
    holds_gold = s[6] > 0.5
    lr, lc = int(s[7]), int(s[8])
    holds_laser = s[9] > 0.5
    br, bc = int(s[10]), int(s[11])
    holds_bomb = s[12] > 0.5

    soft, hard = _decode_map(s, rows, cols)
    norm = max(1, (rows - 1) + (cols - 1))   # max Manhattan distance on this map
    cells = max(1, rows * cols)

    # ----- gold status -----
    # Assumes s[4]/s[5] = -1 once the gold is destroyed or held (s[6] tells the two apart).
    gold_in_map = _in_bounds(gr, gc, rows, cols)
    gold_exists = (not holds_gold) and gold_in_map
    gold_destroyed = (not holds_gold) and (not gold_in_map)
    gold_soft = bool(gold_exists and soft[gr, gc])
    adjacent_gold = bool(gold_exists and abs(rr - gr) + abs(rc - gc) == 1)

    # ----- hand -----
    hand_empty = not (holds_laser or holds_bomb or holds_gold)

    # ----- distances (normalised to [0, 1]) -----
    dist_gold = (abs(rr - gr) + abs(rc - gc)) / norm if gold_exists else 0.0
    supply_in_map = _in_bounds(br, bc, rows, cols)
    dist_supply = 0.0 if (holds_bomb or not supply_in_map) else \
        (abs(rr - br) + abs(rc - bc)) / norm
    laser_in_map = _in_bounds(lr, lc, rows, cols)
    dist_laser = 0.0 if (holds_laser or not laser_in_map) else \
        (abs(rr - lr) + abs(rc - lc)) / norm

    # ----- rock counts -----
    soft_count = float(soft.sum()) / cells
    hard_count = float(hard.sum()) / cells

    # ----- remaining-step estimate -----
    if gold_destroyed:
        H_raw = np.inf
    elif not gold_exists:                    # held gold -> finished
        H_raw = 0.0
    else:
        H_raw = _estimate_steps(soft, hard, (rr, rc), (gr, gc), gold_soft,
                                holds_bomb, (br, bc) if supply_in_map else None)
    reachable = float(np.isfinite(H_raw))
    H = min(H_raw, MAX_COST)

    episode_over = holds_gold or gold_destroyed

    extra = np.array([
        float(hand_empty),                                        # 45
        float(holds_laser),                                       # 46
        float(holds_bomb),                                        # 47
        float(holds_gold),                                        # 48
        float(gold_exists),                                       # 49
        float(gold_soft),                                         # 50
        float(adjacent_gold),                                     # 51
        float(dist_gold),                                         # 52
        float(gold_exists and gold_soft and not holds_bomb),      # 53 bomb needed for gold
        float(dist_supply),                                       # 54
        float(dist_laser),                                        # 55
        soft_count,                                               # 56
        hard_count,                                               # 57
        reachable,                                                # 58
        float(H / MAX_COST),                                      # 59 normalised H
        float(gold_destroyed),                                    # 60
        float(episode_over),                                      # 61
    ], dtype=np.float64)

    return np.concatenate([base, extra])


def intrinsic_reward(updated_s):
    """Potential-based shaping: Phi(s) = -0.1 * H(s); Phi = 0 at terminal states."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u[61] > 0.5:                          # gold held or destroyed: episode over
        return 0.0
    h_steps = u[59] * MAX_COST               # remaining-step estimate
    return float(-PHI_SCALE * h_steps)
