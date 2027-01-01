import heapq
import numpy as np

GRID_STRIDE = 4          # source layout uses 4 columns per row (indices 13-28 soft, 29-44 hard)
GAMMA = 0.99
STEP_COST = 0.1
EST_CAP = 60.0           # upper bound on estimated remaining steps (also the destroyed-gold potential scale)
ROCK_NONE, ROCK_SOFT, ROCK_HARD = 0, 1, 2


def _rock_grid(s, R, C):
    """Build an R x C grid of rock types from the source state."""
    rock = np.zeros((R, C), dtype=np.int64)
    for r in range(R):
        for c in range(C):
            k = r * GRID_STRIDE + c
            if s[13 + k] == 1:
                rock[r, c] = ROCK_SOFT
            elif s[29 + k] == 1:
                rock[r, c] = ROCK_HARD
    return rock


def _cheapest_dig_path(rock, start, goal):
    """
    Dijkstra on the initial rock layout.
    Entering a free cell costs 1 (move); entering a rock cell costs 2 (remove + move).
    Returns (cost, list of cells entered after start) or (None, None) if unreachable.
    """
    R, C = rock.shape
    dist = {start: 0}
    prev = {}
    heap = [(0, start)]
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        if node == goal:
            break
        r, c = node
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < R and 0 <= nc < C:
                nd = d + 1 + (1 if rock[nr, nc] != ROCK_NONE else 0)
                if nd < dist.get((nr, nc), float("inf")):
                    dist[(nr, nc)] = nd
                    prev[(nr, nc)] = node
                    heapq.heappush(heap, (nd, (nr, nc)))
    if goal not in dist:
        return None, None
    path = []
    node = goal
    while node != start:
        path.append(node)
        node = prev[node]
    path.reverse()
    return dist[goal], path


def revise_state(s):
    """
    Returns a 55-dim state: the 45 source dims followed by 10 task-related dims (indices 45-54).

    Extra dims:
      45  gold_exists          1 if gold is on the map (not held, not destroyed)
      46  gold_destroyed       1 if the gold was destroyed (episode failed)
      47  gold_rocky           1 if the gold cell still has rock (needs a bomb)
      48  pickup_ready         1 if robot is on the gold cell with empty hand and no rock
      49  manhattan_norm      |robot - gold| / (R + C - 2)
      50  est_steps_norm      heuristic remaining steps / EST_CAP (0 when episode is over)
      51  rocks_on_path_norm  rock cells on the cheapest dig path / 16
      52  hard_on_path_norm   hard rock cells on that path / 16
      53  tool_switch_needed  1 if the held tool is wrong for the remaining digging
      54  episode_over        1 if gold is held or destroyed
    """
    s = np.asarray(s, dtype=np.float32).reshape(-1)

    R = min(max(int(s[0]), 0), GRID_STRIDE)
    C = min(max(int(s[1]), 0), GRID_STRIDE)
    rr, rc = int(s[2]), int(s[3])
    gr, gc = int(s[4]), int(s[5])
    holds_gold = int(s[6]) == 1
    holds_laser = int(s[9]) == 1
    holds_bomb = int(s[12]) == 1
    lr, lc = int(s[7]), int(s[8])
    br, bc = int(s[10]), int(s[11])

    rock = _rock_grid(s, R, C)
    hand_empty = not (holds_laser or holds_bomb)

    gold_exists = (not holds_gold) and (0 <= gr < R) and (0 <= gc < C)
    gold_destroyed = (not holds_gold) and (not gold_exists)
    episode_over = holds_gold or gold_destroyed

    gold_rocky = False
    pickup_ready = False
    manhattan = 0.0
    est = 0.0
    rocks_on_path = 0
    hard_on_path = 0
    switch = False

    if gold_exists:
        gold_rocky = rock[gr, gc] != ROCK_NONE
        manhattan = abs(rr - gr) + abs(rc - gc)
        pickup_ready = (manhattan == 0) and hand_empty and (not gold_rocky)

        cost, path = _cheapest_dig_path(rock, (rr, rc), (gr, gc))
        if path is None:
            est = EST_CAP
        else:
            inter = path[:-1]  # cells to dig through before the gold cell
            rocks_on_path = sum(1 for (r, c) in inter if rock[r, c] != ROCK_NONE)
            hard_on_path = sum(1 for (r, c) in inter if rock[r, c] == ROCK_HARD)
            soft_on_path = rocks_on_path - hard_on_path

            # Tool requirements:
            #  - gold cell must be cleared by bomb (laser would destroy the gold)
            #  - hard rock needs the laser
            #  - soft rock can be cleared by either tool
            needs_bomb = bool(gold_rocky)
            needs_laser = hard_on_path > 0
            switch = (holds_laser and needs_bomb) or (holds_bomb and needs_laser)

            dist_laser = abs(rr - lr) + abs(rc - lc) if lr >= 0 else 0
            dist_bomb = abs(rr - br) + abs(rc - bc) if br >= 0 else 0

            # Rough cost of fetching/swapping tools and emptying the hand before pickup.
            handling = 0
            if hand_empty:
                if needs_laser:
                    handling += dist_laser + 1
                if needs_bomb:
                    handling += dist_bomb + 1
                if (not needs_laser) and (not needs_bomb) and soft_on_path > 0:
                    handling += min(dist_laser, dist_bomb) + 1
            else:
                if holds_laser:
                    if needs_bomb:
                        handling += 1 + dist_bomb   # put laser down, fetch bomb
                    else:
                        handling += 1               # put laser down before taking gold
                if holds_bomb:
                    if needs_laser:
                        handling += dist_laser + 2  # spend bomb, fetch laser
                    elif not needs_bomb:
                        handling += 1               # spend the bomb before taking gold

            # cost: digging/moving to the gold cell; +1: pick up gold; handling: tool logistics
            est = cost + 1 + handling

    est = min(max(float(est), 0.0), EST_CAP)
    if episode_over:
        est = 0.0

    max_manhattan = max(R + C - 2, 1)
    extra = np.array([
        float(gold_exists),
        float(gold_destroyed),
        float(gold_rocky),
        float(pickup_ready),
        manhattan / max_manhattan,
        est / EST_CAP,
        rocks_on_path / 16.0,
        hard_on_path / 16.0,
        float(switch),
        float(episode_over),
    ], dtype=np.float32)

    return np.concatenate([s, extra])


def _potential(u):
    """
    State potential, in the same units as the step cost:
      gold held (success)     -> 0          (best possible)
      gold destroyed (failure)-> -STEP_COST * EST_CAP  (lowest possible)
      otherwise               -> -STEP_COST * estimated remaining steps
    """
    if u[6] == 1:
        return 0.0
    if u[46] == 1:
        return -STEP_COST * EST_CAP
    return -STEP_COST * u[50] * EST_CAP


def intrinsic_reward(updated_s, prev_updated_s=None):
    """
    Intrinsic reward based on the progress potential.

    Recommended use (potential-based shaping, F = gamma * Phi(s') - Phi(s)):
        r = intrinsic_reward(updated_s, prev_updated_s)

    With only updated_s, it returns the state potential Phi(s). That is a
    state-value bonus, not a progress signal, and it is not policy-invariant.
    """
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    phi = _potential(u)
    if prev_updated_s is None:
        return float(phi)
    phi_prev = _potential(np.asarray(prev_updated_s, dtype=np.float64).reshape(-1))
    return float(GAMMA * phi - phi_prev)
