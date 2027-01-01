import heapq
from itertools import permutations

import numpy as np

_BIG = 99.0          # sentinel: impossible / unknown (in steps)
_MAX_STEPS = 40.0    # normalisation constant for step counts (>= any sane plan on 4x4)
_STEP_COST = 0.1     # environment cost per step, used to scale the potential
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _inb(p, R, C):
    return 0 <= p[0] < R and 0 <= p[1] < C


def _pos(s, ri, ci, R, C):
    """Return (row, col) from two state entries, or None if absent / off-map."""
    if s[ri] < 0 or s[ci] < 0:
        return None
    p = (int(s[ri]), int(s[ci]))
    return p if _inb(p, R, C) else None


def _dist_from(src, R, C, soft, hard, allow_hard, blocked):
    """Dig-aware shortest path cost from src to every cell.
    Entering an empty cell costs 1 (move). Entering a rock cell costs 2
    (break it with the right tool, then move in). Hard rock is enterable only
    if allow_hard is True. Cells in `blocked` are never entered."""
    dist = np.full((R, C), np.inf)
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dr, dc in _DIRS:
            nxt = (r + dr, c + dc)
            if not _inb(nxt, R, C) or nxt in blocked:
                continue
            if hard[nxt]:
                if not allow_hard:
                    continue
                step = 2.0
            elif soft[nxt]:
                step = 2.0
            else:
                step = 1.0
            nd = d + step
            if nd < dist[nxt]:
                dist[nxt] = nd
                heapq.heappush(pq, (nd, nxt))
    return dist


def _remaining_steps(robot, gold, laser, bomb, R, C, soft, hard, held):
    """Heuristic estimate of the steps still needed to pick up the gold.
    held is None, 'laser' or 'bomb'.
    Returns (H, need_laser, need_bomb, soft_ok)."""
    if robot == gold:
        h = 1.0
        if held == "laser":
            h += 1.0          # put the laser down first
        elif held == "bomb":
            h += 2.0          # bomb must be detonated before the hand is free
        return h, False, False, True

    gr, gc = gold
    gold_soft = bool(soft[gr, gc])
    nbrs = [(gr + dr, gc + dc) for dr, dc in _DIRS if _inb((gr + dr, gc + dc), R, C)]
    blocked = {gold}   # never dig/enter the gold cell while approaching it
    no_soft = np.zeros_like(soft)
    no_hard = np.zeros_like(hard)

    def reach(d):
        return min(d[n] for n in nbrs) if nbrs else np.inf

    d_empty = _dist_from(robot, R, C, no_soft, no_hard, False, blocked)  # rock-free walk
    d_soft = _dist_from(robot, R, C, soft, no_hard, False, blocked)      # soft digging ok

    dig_needed = not np.isfinite(reach(d_empty))
    soft_ok = bool(np.isfinite(reach(d_soft)))
    need_laser = (held != "laser") and not soft_ok
    # Laser destroys gold, so a soft-rock gold cell always needs a bomb.
    need_bomb = (held != "bomb") and (
        gold_soft or (dig_needed and not need_laser and held != "laser")
    )

    if need_laser and laser is None:
        return _BIG, need_laser, need_bomb, soft_ok
    if need_bomb and bomb is None:
        return _BIG, need_laser, need_bomb, soft_ok

    wps = []
    if need_laser:
        wps.append(("laser", laser))
    if need_bomb:
        wps.append(("bomb", bomb))

    allow_hard = need_laser or held == "laser"
    best = np.inf
    for order in permutations(wps):
        pos, hold, cost, ok = robot, held, 0.0, True
        for kind, p in order:
            d = _dist_from(pos, R, C, soft, hard, allow_hard, blocked)
            if not np.isfinite(d[p]):
                ok = False
                break
            cost += d[p] + 1.0                 # walk + pick up
            if kind == "laser":
                if hold == "bomb":
                    cost += 1.0               # detonate the held bomb to free the hand
                hold = "laser"
            else:  # bomb
                if hold == "laser":
                    cost += 1.0               # put the laser down
                hold = "bomb"
            pos = p
        if not ok:
            continue

        d_end = _dist_from(pos, R, C, soft, hard, allow_hard, blocked)
        app = reach(d_end)
        if not np.isfinite(app):
            continue
        cost += app                            # walk to a cell adjacent to gold
        if gold_soft:
            cost += 2.0                        # detonate bomb on gold cell, step in
        else:
            cost += 1.0                        # step onto gold
            if hold == "bomb":
                cost += 2.0                    # bomb must be spent first (approx.)
            elif hold == "laser":
                cost += 1.0                    # put the laser down
        cost += 1.0                            # pick up gold
        best = min(best, cost)

    if not np.isfinite(best):
        return _BIG, need_laser, need_bomb, soft_ok
    return float(best), need_laser, need_bomb, soft_ok


def revise_state(s):
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    R, C = int(s[0]), int(s[1])

    # Rock masks from the 45-dim source layout (row-major, 4 columns wide).
    soft = np.zeros((R, C), dtype=bool)
    hard = np.zeros((R, C), dtype=bool)
    for r in range(R):
        for c in range(C):
            soft[r, c] = s[13 + 4 * r + c] > 0.5
            hard[r, c] = s[29 + 4 * r + c] > 0.5

    robot = (int(s[2]), int(s[3]))
    held_gold = s[6] > 0.5
    if s[9] > 0.5:
        held = "laser"
    elif s[12] > 0.5:
        held = "bomb"
    else:
        held = None

    gold = _pos(s, 4, 5, R, C)
    laser = None if held == "laser" else _pos(s, 7, 8, R, C)
    bomb = None if held == "bomb" else _pos(s, 10, 11, R, C)

    gold_alive = (not held_gold) and (gold is not None)
    lost = (not held_gold) and (gold is None)  # gold destroyed (terminal failure)

    if held_gold:
        H, need_laser, need_bomb, soft_ok = 0.0, False, False, True
    elif lost:
        H, need_laser, need_bomb, soft_ok = _BIG, False, False, False
    else:
        H, need_laser, need_bomb, soft_ok = _remaining_steps(
            robot, gold, laser, bomb, R, C, soft, hard, held)

    max_d = float(max((R - 1) + (C - 1), 1))

    def manh(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    gold_dist = manh(robot, gold) / max_d if gold_alive else 0.0
    laser_dist = manh(robot, laser) / max_d if laser is not None else 0.0
    bomb_dist = manh(robot, bomb) / max_d if bomb is not None else 0.0
    adjacent = gold_alive and manh(robot, gold) == 1
    gold_in_soft = gold_alive and bool(soft[gold])

    extra = np.array([
        float(gold_alive),               # 45 gold exists on map and is not held
        float(gold_in_soft),             # 46 gold sits in soft rock
        float(lost),                     # 47 gold destroyed (terminal failure)
        gold_dist,                       # 48 normalized Manhattan distance robot->gold
        laser_dist,                      # 49 normalized distance robot->laser (0 if held/absent)
        bomb_dist,                       # 50 normalized distance robot->bomb supply
        float(adjacent),                 # 51 robot adjacent to gold
        soft.sum() / 16.0,               # 52 soft rock density
        hard.sum() / 16.0,               # 53 hard rock density
        float(soft_ok),                  # 54 gold reachable without hard rock
        float(need_laser),               # 55 laser must be fetched
        float(need_bomb),                # 56 bomb must be fetched
        min(H, _BIG) / _MAX_STEPS,       # 57 estimated remaining steps (normalized)
        float(held is None and not held_gold),  # 58 hand empty
        float(H < _BIG),                 # 59 gold reachable under current plan estimate
    ], dtype=np.float64)

    return np.concatenate([s, extra])


def intrinsic_reward(updated_s):
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    # Terminal states: the environment reward (+11 / -11) decides, so no shaping.
    if u[6] > 0.5 or u[47] > 0.5:
        return 0.0
    est_steps = u[57] * _MAX_STEPS
    # Potential Phi(s) = -0.1 * estimated remaining steps (matches env step cost).
    # Use as: shaped = gamma * Phi(s') - Phi(s).
    return float(-_STEP_COST * est_steps)
