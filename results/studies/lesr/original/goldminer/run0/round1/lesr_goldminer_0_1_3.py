import heapq
import itertools
from functools import lru_cache

import numpy as np

GRID = 4              # source layout: 4x4 block, row-major, 4 columns wide
N_SRC = 45            # updated_s[0:45] = source state, unchanged
STEP_COST = 0.1       # environment cost per action
GAMMA = 0.99          # must match the agent's discount factor
H_CAP = 60.0          # cap for the remaining-action estimate H
N_EXTRA = 20          # extra features at updated_s[45:65]

_INF = 10 ** 9
_GOAL = -1            # virtual goal node ("gold held")
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E
_BIT_TOOL = 1 << 8    # first-action label for pick / put / take / detonate-in-place
# first-action labels: move d -> bit d (0..3); dig d -> bit 4+d (4..7); tool -> bit 8


@lru_cache(maxsize=8192)
def _plan(R, C, pos0, item0, lloc0, opened0, gold, supply, bomb_ok):
    """Exact minimum number of actions to hold the gold (A*).

    Node = (pos, item, lloc, opened):
      pos    cell index r*C + c
      item   0 empty hand, 1 laser held, 2 bomb held
      lloc   cell index of a laser lying on the floor, -1 if held or absent
      opened bitmask of open cells: initially open cells plus cells dug earlier
             in this plan, so re-entering a dug cell is a plain move
    bomb_ok  bitmask of soft rock that is not hard rock (the only cells a bomb clears)

    Returns (cost, first_mask). cost is _INF if impossible. first_mask is the
    bitmask of first actions that begin some optimal plan.
    """
    nbrs = []
    for i in range(R * C):
        r, c = divmod(i, C)
        nbrs.append([((r + dr) * C + (c + dc), d)
                     for d, (dr, dc) in enumerate(_DIRS)
                     if 0 <= r + dr < R and 0 <= c + dc < C])
    gr, gc = divmod(gold, C)

    def h_of(node):
        # Admissible and consistent. Open gold: walk + pick. Closed gold: walk to a
        # neighbour, bomb-dig into it (2), pick (1), so at least manhattan + 2.
        if node == _GOAL:
            return 0
        pos, _, _, opened = node
        r, c = divmod(pos, C)
        m = abs(r - gr) + abs(c - gc)
        return m + 1 if (opened >> gold) & 1 else m + 2

    start = (pos0, item0, lloc0, opened0)
    g = {start: 0}
    first = {start: 0}
    closed = set()
    cnt = itertools.count()
    heap = [(h_of(start), 0, next(cnt), start)]

    def relax(nxt, nd, label):
        old = g.get(nxt, _INF)
        if nd < old:
            g[nxt] = nd
            first[nxt] = label
            heapq.heappush(heap, (nd + h_of(nxt), nd, next(cnt), nxt))
        elif nd == old:
            first[nxt] |= label

    while heap:
        _, gn, _, node = heapq.heappop(heap)
        if node in closed or gn != g[node]:
            continue
        closed.add(node)
        if node == _GOAL:
            return gn, first[node]

        pos, item, lloc, opened = node
        at_start = node == start
        carry = first[node]

        # moves and digs
        for j, d in nbrs[pos]:
            bit_j = 1 << j
            if (opened >> j) & 1:                                   # open: move
                lab = (1 << d) if at_start else carry
                relax((j, item, lloc, opened), gn + 1, lab)
            elif item == 1 and j != gold:                           # laser: fire + step in
                lab = (1 << (4 + d)) if at_start else carry
                relax((j, 1, lloc, opened | bit_j), gn + 2, lab)
            elif item == 2 and (bomb_ok & bit_j):                   # bomb: detonate + step in
                lab = (1 << (4 + d)) if at_start else carry
                relax((j, 0, lloc, opened | bit_j), gn + 2, lab)

        # tool actions
        tlab = _BIT_TOOL if at_start else carry
        if item == 0 and lloc == pos:                               # pick up laser
            relax((pos, 1, -1, opened), gn + 1, tlab)
        if item == 0 and pos == supply:                             # take bomb
            relax((pos, 2, lloc, opened), gn + 1, tlab)
        if item == 1:                                               # put laser down here
            relax((pos, 0, pos, opened), gn + 1, tlab)
        if item == 2 and any((opened >> j) & 1 for j, _ in nbrs[pos]):
            relax((pos, 0, lloc, opened), gn + 1, tlab)             # detonate bomb at open neighbour
        if item == 0 and pos == gold and (opened >> gold) & 1:      # pick up gold
            relax(_GOAL, gn + 1, tlab)

    return _INF, 0


def revise_state(s):
    """Return updated_s = source 45 dims + 20 task dims (indices 45..64)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = min(max(int(round(s[0])), 1), GRID)
    C = min(max(int(round(s[1])), 1), GRID)
    N = R * C

    def inside(r, c):
        return 0 <= r < R and 0 <= c < C

    soft_bits = hard_bits = 0
    for r in range(R):
        for c in range(C):
            bit = 1 << (r * C + c)
            if s[13 + GRID * r + c] > 0.5:
                soft_bits |= bit
            if s[29 + GRID * r + c] > 0.5:
                hard_bits |= bit
    rock_bits = soft_bits | hard_bits
    bomb_ok = soft_bits & ~hard_bits
    open_bits = ((1 << N) - 1) & ~rock_bits

    rr = min(max(int(round(s[2])), 0), R - 1)
    rc = min(max(int(round(s[3])), 0), C - 1)
    pos0 = rr * C + rc
    open_bits |= 1 << pos0                      # robot stands on an open cell

    holds_gold = s[6] > 0.5
    holds_laser = s[9] > 0.5
    holds_bomb = s[12] > 0.5

    gr, gc = int(round(s[4])), int(round(s[5]))
    gold_on_map = inside(gr, gc)
    gold_exists = gold_on_map and not holds_gold
    gold = gr * C + gc if gold_exists else -1
    success = holds_gold
    failure = (not holds_gold) and (not gold_on_map)

    lr, lc = int(round(s[7])), int(round(s[8]))
    laser_on_floor = (not holds_laser) and inside(lr, lc)
    lloc0 = lr * C + lc if laser_on_floor else -1
    item0 = 1 if holds_laser else (2 if holds_bomb else 0)

    br, bc = int(round(s[10])), int(round(s[11]))
    supply = br * C + bc if inside(br, bc) else -1

    H_raw, first_mask = _INF, 0
    if gold_exists:
        H_raw, first_mask = _plan(R, C, pos0, item0, lloc0, open_bits,
                                  gold, supply, bomb_ok)

    if success:
        H, reachable = 0.0, 1.0
    elif failure or not (gold_exists and H_raw < _INF):
        H, reachable = H_CAP, 0.0
    else:
        H, reachable = min(float(H_raw), H_CAP), 1.0

    max_d = max(R + C - 2, 1)
    dist_gold = (abs(rr - gr) + abs(rc - gc)) / max_d if gold_exists else 0.0
    gold_in_rock = bool(gold_exists and (rock_bits >> gold) & 1)
    hand_empty = not (holds_gold or holds_laser or holds_bomb)
    rock_frac = bin(rock_bits).count("1") / float(N)
    opt = [(first_mask >> k) & 1 for k in range(9)]

    extra = np.array([
        float(gold_exists),          # 45 gold on map and not held
        float(gold_in_rock),         # 46 gold cell still rock
        float(failure),              # 47 gold destroyed (terminal, worst)
        float(success or failure),   # 48 episode over
        H / H_CAP,                   # 49 remaining-steps potential, normalised
        reachable,                   # 50 gold reachable by a plan
        dist_gold,                   # 51 Manhattan robot->gold / (R+C-2)
        float(hand_empty),           # 52
        float(holds_laser),          # 53
        float(holds_bomb),           # 54
        rock_frac,                   # 55 remaining rock / cells
        float(opt[0]), float(opt[1]), float(opt[2]), float(opt[3]),  # 56-59 optimal move N,S,W,E
        float(opt[4]), float(opt[5]), float(opt[6]), float(opt[7]),  # 60-63 optimal dig N,S,W,E
        float(opt[8]),               # 64 optimal first action is pick/put/take/detonate
    ], dtype=np.float64)

    return np.concatenate([base, extra]).astype(np.float64)


def _phi(u):
    """Potential in step-cost units. Success = 0 (best), failure = lowest, else -0.1*H."""
    if u[6] > 0.5:                       # gold held
        return 0.0
    if u[47] > 0.5:                      # gold destroyed
        return -STEP_COST * H_CAP
    return -STEP_COST * u[49] * H_CAP


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Shaped reward F = GAMMA * Phi(s') - Phi(s).

    Pass the previous updated_s every step. At episode reset, pass the initial
    state as prev_updated_s on the first call. With prev_updated_s=None this
    returns 0.0, so the shaping is off rather than applying a non-telescoping
    state value.
    """
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if prev_updated_s is None:
        return 0.0
    prev = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _phi(u) - _phi(prev))
