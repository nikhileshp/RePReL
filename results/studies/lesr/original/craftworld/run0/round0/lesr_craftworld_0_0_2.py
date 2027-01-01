import heapq
import numpy as np

# ---------- source layout (from the task description) ----------
GRID = 6
ROCK_OFF = 11      # s[11:47]
TREE_OFF = 47      # s[47:83]
CHOP_OFF = 83      # s[83:119]
STICK_OFF = 119    # s[119:155]
WHEAT_OFF = 155    # s[155:191]
BREAD_OFF = 191    # s[191:227]
SRC_DIM = 227

# ---------- extra features appended after the source state ----------
IDX_AGENT_ROW_N = 227   # agent row / (rows - 1)
IDX_AGENT_COL_N = 228   # agent col / (cols - 1)
IDX_HAND_EMPTY = 229    # 1 if holding nothing
IDX_HAS_HAMMER = 230    # 1 if holding the hammer
IDX_N_STICKS = 231      # number of sticks cells / 36
IDX_ON_STICKS = 232     # 1 if the agent stands on a sticks cell
IDX_N_OBSTACLE = 233    # (rocks + trees) / 36
IDX_EST_NORM = 234      # est. steps to goal / MAX_DIST, in [0, 1]; 1 if unreachable
IDX_REACHABLE = 235     # 1 if the goal is reachable under the heuristic
IDX_HAMMER_DIST = 236   # normalized distance to the hammer if on the ground, else 0
IDX_AXE_DIST = 237      # normalized distance to the axe if on the ground, else 0
N_EXTRA = 11

TOOL_SWITCH_PENALTY = 3.0   # extra cost of crossing a rock/tree without its tool
MAX_DIST = 50.0             # normalization constant for path lengths
_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _block(s, offset, R, C):
    """Boolean RxC mask for one 6x6 block of the source state."""
    mask = s[offset:offset + GRID * GRID].reshape(GRID, GRID) > 0.5
    return mask[:R, :C]


def _inb(r, c, R, C):
    return 0 <= r < R and 0 <= c < C


def _distance_map(start, R, C, rock, tree, has_hammer, has_axe):
    """Dijkstra distances from `start`. Rocks need the hammer and trees need
    the axe; without the tool a crossing is allowed but costs extra, so the
    estimate stays finite."""
    dist = np.full((R, C), np.inf)
    sr, sc = start
    dist[sr, sc] = 0.0
    heap = [(0.0, sr, sc)]
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r, c]:
            continue
        for dr, dc in _NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not _inb(nr, nc, R, C):
                continue
            step = 1.0
            if rock[nr, nc] and not has_hammer:
                step += TOOL_SWITCH_PENALTY
            if tree[nr, nc] and not has_axe:
                step += TOOL_SWITCH_PENALTY
            nd = d + step
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heapq.heappush(heap, (nd, nr, nc))
    return dist


def _norm_dist(d):
    if not np.isfinite(d):
        return 1.0
    return float(min(d, MAX_DIST) / MAX_DIST)


def revise_state(s):
    s = np.asarray(s, dtype=np.float32).reshape(-1)

    R = int(np.clip(round(float(s[0])), 1, GRID))
    C = int(np.clip(round(float(s[1])), 1, GRID))
    ar, ac = int(s[2]), int(s[3])
    hr, hc = int(s[4]), int(s[5])
    axr, axc = int(s[7]), int(s[8])
    has_hammer = s[6] > 0.5
    has_axe = s[9] > 0.5
    has_sticks = s[10] > 0.5
    hand_empty = not (has_hammer or has_axe or has_sticks)

    rock = _block(s, ROCK_OFF, R, C)
    tree = _block(s, TREE_OFF, R, C)
    sticks = _block(s, STICK_OFF, R, C)

    agent_dist = _distance_map((ar, ac), R, C, rock, tree, has_hammer, has_axe)

    def _min_to_sticks(dmap):
        return float(np.min(dmap[sticks])) if sticks.any() else np.inf

    # Estimated steps to the goal (step onto sticks while holding the hammer)
    hammer_dist = 0.0
    if has_hammer:
        est = _min_to_sticks(agent_dist)
    elif _inb(hr, hc, R, C):                       # hammer lies on the ground
        d_to_hammer = float(agent_dist[hr, hc])
        hammer_map = _distance_map((hr, hc), R, C, rock, tree, True, has_axe)
        est = d_to_hammer + 1.0 + _min_to_sticks(hammer_map)   # +1 pick-up action
        hammer_dist = _norm_dist(d_to_hammer)
    else:
        est = np.inf

    axe_dist = 0.0
    if (not has_axe) and _inb(axr, axc, R, C):
        axe_dist = _norm_dist(float(agent_dist[axr, axc]))

    on_sticks = float(_inb(ar, ac, R, C) and sticks[ar, ac])

    extras = np.array([
        ar / (R - 1) if R > 1 else 0.0,
        ac / (C - 1) if C > 1 else 0.0,
        float(hand_empty),
        float(has_hammer),
        float(sticks.sum()) / (GRID * GRID),
        on_sticks,
        float((rock | tree).sum()) / (GRID * GRID),
        _norm_dist(est),
        float(np.isfinite(est)),
        hammer_dist,
        axe_dist,
    ], dtype=np.float32)

    return np.concatenate([s[:SRC_DIM], extras]).astype(np.float32)


def intrinsic_reward(updated_s):
    """Potential Φ(s) in [0, 1]. Use it as a difference (see usage note)."""
    u = np.asarray(updated_s, dtype=np.float32).reshape(-1)
    reachable = u[IDX_REACHABLE] > 0.5
    progress = (1.0 - float(u[IDX_EST_NORM])) if reachable else 0.0
    phi = 0.4 * float(u[IDX_HAS_HAMMER]) + 0.6 * progress
    return float(np.clip(phi, 0.0, 1.0))
