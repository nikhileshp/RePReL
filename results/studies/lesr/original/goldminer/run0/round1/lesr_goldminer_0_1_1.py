import heapq
from functools import lru_cache

import numpy as np

# ----------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------
N_SRC = 45              # updated_s[0:45] is the source state, unchanged
GRID = 4                # source layout: 4 columns per row, cell k = row * 4 + col
N_EXTRA = 15            # task features appended: updated_s[45:60]
STEP_COST = 0.1         # environment cost per action
H_CAP = 60.0            # cap on the remaining-action estimate, also the search bound
GAMMA = 0.99            # must match the RL discount factor
MAX_EXPANSIONS = 200000 # safety cap on one exact search; exceeding it means "unreachable"

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # action ids 0..3 = N, S, W, E
_TOOL = 4                                    # action id 4 = pick up / put down / take bomb / take gold
_NONE, _LASER, _BOMB, _GOLD = 0, 1, 2, 3     # hand contents; _GOLD marks the goal node


# ----------------------------------------------------------------------------
# exact planner
# ----------------------------------------------------------------------------
def _successors(node, ctx):
    """One-action successors of a search node.

    node = (pos, hand, laser_cell, rock)
        pos        robot cell index, row * GRID + col
        hand       _NONE, _LASER or _BOMB
        laser_cell cell index of a laser lying on the floor, -1 if held or absent
        rock       bitmask of cells that still hold rock (dug cells are cleared)
    ctx = (R, C, gold, supply, soft, hard), where soft/hard are static bitmasks.
    Returns a list of (cost, next_node, action_id).
    """
    R, C, gold, supply, soft, hard = ctx
    pos, hand, laser_cell, rock = node
    r, c = divmod(pos, GRID)
    out = []

    for act, (dr, dc) in enumerate(_DIRS):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < R and 0 <= nc < C):
            continue
        nxt = nr * GRID + nc
        bit = 1 << nxt
        if not (rock & bit):                                    # free cell: walk
            out.append((1.0, (nxt, hand, laser_cell, rock), act))
        elif hand == _LASER and nxt != gold:                    # laser clears any rock, never the gold
            out.append((2.0, (nxt, hand, laser_cell, rock & ~bit), act))
        elif hand == _BOMB and (soft & bit):                    # bomb clears soft rock only; gold survives
            out.append((2.0, (nxt, _NONE, laser_cell, rock & ~bit), act))

    if hand == _NONE and laser_cell == pos:                     # pick up the laser
        out.append((1.0, (pos, _LASER, -1, rock), _TOOL))
    if hand == _NONE and supply == pos:                         # take a bomb
        out.append((1.0, (pos, _BOMB, laser_cell, rock), _TOOL))
    if hand == _LASER:                                          # put the laser down here
        out.append((1.0, (pos, _NONE, pos, rock), _TOOL))
    if hand == _NONE and gold == pos and not (rock & (1 << pos)):   # pick up the gold: goal
        out.append((1.0, (pos, _GOLD, laser_cell, rock), _TOOL))
    return out


def _cost_to_go(start, ctx):
    """Exact minimum number of actions from start to holding the gold.
    Returns None if the cost exceeds H_CAP, the search is too large, or the gold is unreachable."""
    best = {start: 0.0}
    heap = [(0.0, start)]
    expanded = 0
    while heap:
        d, node = heapq.heappop(heap)
        if d > best[node]:
            continue
        if node[1] == _GOLD:
            return d
        if d > H_CAP:                       # heap is ordered, so everything left is also too costly
            return None
        expanded += 1
        if expanded > MAX_EXPANSIONS:
            return None
        for cost, nxt, _ in _successors(node, ctx):
            nd = d + cost
            if nd < best.get(nxt, float("inf")):
                best[nxt] = nd
                heapq.heappush(heap, (nd, nxt))
    return None


@lru_cache(maxsize=100000)
def _plan_summary(R, C, gold, supply, soft, hard, start_node):
    """Returns (H, flags). H is the exact minimum remaining actions, or None if unreachable.
    flags[a] = 1 if action a (N, S, W, E, TOOL) is the first step of some optimal plan."""
    ctx = (R, C, gold, supply, soft, hard)
    H = _cost_to_go(start_node, ctx)
    flags = [0.0] * 5
    if H is None:
        return None, tuple(flags)
    for cost, nxt, act in _successors(start_node, ctx):
        rest = _cost_to_go(nxt, ctx)
        if rest is not None and abs(cost + rest - H) < 1e-9:
            flags[act] = 1.0
    return H, tuple(flags)


# ----------------------------------------------------------------------------
# revise_state
# ----------------------------------------------------------------------------
def revise_state(s):
    """Return updated_s = [45 source dims] + [15 task dims]; indices 45..59."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = min(max(int(round(s[0])), 1), GRID)
    C = min(max(int(round(s[1])), 1), GRID)

    def on_map(r, c):
        return 0 <= r < R and 0 <= c < C

    rr, rc = int(round(s[2])), int(round(s[3]))
    gr, gc = int(round(s[4])), int(round(s[5]))
    holds_gold = s[6] > 0.5
    lr, lc = int(round(s[7])), int(round(s[8]))
    holds_laser = s[9] > 0.5
    br, bc = int(round(s[10])), int(round(s[11]))
    holds_bomb = s[12] > 0.5

    # Rock as bitmasks over cell index k = row * GRID + col.
    soft_bits = hard_bits = 0
    for r in range(R):
        for c in range(C):
            k = r * GRID + c
            if s[13 + k] > 0.5:
                soft_bits |= 1 << k
            if s[29 + k] > 0.5:
                hard_bits |= 1 << k
    rock_bits = soft_bits | hard_bits

    success = holds_gold
    gold_present = (not holds_gold) and on_map(gr, gc)
    gold_destroyed = (not holds_gold) and not on_map(gr, gc)
    gold_idx = gr * GRID + gc if gold_present else -1
    gold_in_rock = gold_present and bool(rock_bits & (1 << gold_idx))

    supply_idx = br * GRID + bc if on_map(br, bc) else -1
    laser_idx = lr * GRID + lc if (not holds_laser and on_map(lr, lc)) else -1
    hand0 = _LASER if holds_laser else (_BOMB if holds_bomb else _NONE)
    start_node = (rr * GRID + rc, hand0, laser_idx, rock_bits)

    H_raw, flags = None, (0.0,) * 5
    if gold_present:
        H_raw, flags = _plan_summary(R, C, gold_idx, supply_idx,
                                     soft_bits, hard_bits, start_node)

    if success:
        H, reachable = 0.0, 1.0
    elif gold_destroyed or not gold_present or H_raw is None:
        H, reachable = H_CAP, 0.0
        flags = (0.0,) * 5
    else:
        H, reachable = float(H_raw), 1.0

    max_d = max(R + C - 2, 1)
    dist_gold = (abs(rr - gr) + abs(rc - gc)) / max_d if gold_present else 0.0
    hand_empty = float(not (holds_gold or holds_laser or holds_bomb))
    rock_cells = bin(rock_bits).count("1")
    hard_cells = bin(hard_bits).count("1")

    extra = np.array([
        float(gold_present),                 # 45 gold exists on map and is not held
        float(gold_in_rock),                 # 46 gold cell still holds rock
        float(gold_destroyed),               # 47 gold destroyed (failure terminal)
        float(success or gold_destroyed),    # 48 episode over
        H / H_CAP,                           # 49 remaining-action estimate / H_CAP
        reachable,                           # 50 gold reachable by an exact plan within H_CAP
        dist_gold,                           # 51 Manhattan(robot, gold) / (R + C - 2)
        hand_empty,                          # 52 hand empty
        flags[0],                            # 53 optimal first action: move or dig N
        flags[1],                            # 54 ... S
        flags[2],                            # 55 ... W
        flags[3],                            # 56 ... E
        flags[4],                            # 57 optimal first action: pick, put, take bomb or take gold
        rock_cells / 16.0,                   # 58 remaining rock cells / 16
        hard_cells / 16.0,                   # 59 remaining hard rock cells / 16
    ], dtype=np.float64)

    return np.concatenate([base, extra])


# ----------------------------------------------------------------------------
# intrinsic_reward
# ----------------------------------------------------------------------------
def _potential(u):
    """Phi(s): 0 on success (best), -STEP_COST*H otherwise, and strictly below every live
    state on failure (worst)."""
    if u[6] > 0.5:
        return 0.0
    if u[47] > 0.5:
        return -STEP_COST * (H_CAP + 1.0)
    return -STEP_COST * u[49] * H_CAP


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping: F = GAMMA * Phi(s') - Phi(s).

    Pass prev_updated_s = the previous step's updated_s (and the reset state on the first step).
    Without it, the function returns 0.0 rather than a non-telescoping per-state value.
    """
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if prev_updated_s is None:
        return 0.0
    p = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _potential(u) - _potential(p))
