import heapq
import numpy as np

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
SRC_DIM = 45          # original state dims are s[0]..s[44]
STEP_COST = 0.1       # cost of every action (task description)
MAX_COST = 60.0       # normalisation for step-like quantities (above any plausible estimate)
MAX_CELLS = 16.0      # at most a 4x4 map
FAIL_REWARD = -STEP_COST * MAX_COST   # intrinsic penalty when the gold is destroyed (-6.0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _rock_maps(s, R, C):
    """Boolean soft/hard rock maps of size R x C (cells outside the map are ignored)."""
    soft = np.zeros((R, C), dtype=bool)
    hard = np.zeros((R, C), dtype=bool)
    for i in range(R):
        for j in range(C):
            soft[i, j] = s[13 + 4 * i + j] > 0.5
            hard[i, j] = s[29 + 4 * i + j] > 0.5
    return soft, hard


def _min_path_cost(soft, hard, src, dst, mode):
    """
    Dijkstra on the grid from src to dst. Cost of entering a cell:
      'steps': 1 move, plus 1 dig if the cell holds any rock   -> lower bound on actions
      'hard' : 1 if the cell holds hard rock                   -> fewest laser-only cells
      'soft' : 1 if the cell holds soft rock                   -> fewest bomb-clearable cells
    """
    R, C = soft.shape
    dist = np.full((R, C), np.inf)
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, (i, j) = heapq.heappop(pq)
        if d > dist[i, j]:
            continue
        if (i, j) == dst:
            break
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if not (0 <= ni < R and 0 <= nj < C):
                continue
            is_soft = bool(soft[ni, nj])
            is_hard = bool(hard[ni, nj])
            if mode == "steps":
                w = 1.0 + (1.0 if (is_soft or is_hard) else 0.0)
            elif mode == "hard":
                w = 1.0 if is_hard else 0.0
            else:  # "soft"
                w = 1.0 if is_soft else 0.0
            nd = d + w
            if nd < dist[ni, nj]:
                dist[ni, nj] = nd
                heapq.heappush(pq, (nd, (ni, nj)))
    return float(dist[dst])


def _manh(a, b):
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def _norm_cost(x):
    if not np.isfinite(x):
        x = MAX_COST
    return float(min(x, MAX_COST) / MAX_COST)


# ---------------------------------------------------------------------------
# revise_state
# ---------------------------------------------------------------------------
def revise_state(s):
    """
    Returns 61 dims: updated_s[0:45] is the original state (unchanged),
    updated_s[45:61] are task-related features.

    Extra features:
      45 gold_exists          gold is on the map and not yet held
      46 gold_needs_bomb      gold cell still has soft rock (must be bombed)
      47 gold_exposed         gold cell has no rock
      48 hands_empty          robot holds nothing
      49 laser_needed         a hard-rock cell lies on the cheapest route to the gold
      50 hard_on_path/16      min number of hard-rock cells on a route to the gold
      51 soft_on_path/16      min number of soft-rock cells on a route to the gold
      52 steps_to_gold/60     min actions to reach the gold cell, digging included
      53 dist_robot_supply/60 Manhattan distance from robot to bomb supply
      54 round_trip/60        2 * Manhattan(gold, supply), a bomb-refetch round trip
      55 plan_A_cost/60       estimated remaining actions using bombs only (inf -> 1)
      56 plan_B_cost/60       estimated remaining actions using the laser first, then bomb
      57 est_remaining/60     min(plan_A, plan_B): estimated remaining actions incl. pickup
      58 success              holds gold (terminal, +11)
      59 failure              gold destroyed (terminal, -11)
      60 rock_count/16        remaining rock cells
    """
    s = np.asarray(s, dtype=np.float32).reshape(-1)
    base = s[:SRC_DIM].copy()

    R = max(1, int(round(float(base[0]))))
    C = max(1, int(round(float(base[1]))))
    robot = (min(max(int(round(base[2])), 0), R - 1),
             min(max(int(round(base[3])), 0), C - 1))
    gr, gc = int(round(base[4])), int(round(base[5]))
    holds_gold = base[6] > 0.5
    lr, lc = int(round(base[7])), int(round(base[8]))
    holds_laser = base[9] > 0.5
    br, bc = int(round(base[10])), int(round(base[11]))
    holds_bomb = base[12] > 0.5

    soft, hard = _rock_maps(base, R, C)
    rock_count = float(soft.sum() + hard.sum())

    gold_on_map = gr >= 0 and gc >= 0
    gold_exists = gold_on_map and not holds_gold
    hands_empty = not (holds_gold or holds_laser or holds_bomb)
    success = holds_gold
    failure = (not holds_gold) and (not gold_on_map)

    supply = (min(max(br, 0), R - 1), min(max(bc, 0), C - 1))
    d_robot_supply = _manh(robot, supply)

    P = Hd = S = RT = 0.0
    gold_needs_bomb = False
    gold_exposed = False
    laser_fetch = 0.0
    H_A = H_B = H = 0.0

    if gold_exists:
        gold = (min(gr, R - 1), min(gc, C - 1))
        gold_needs_bomb = bool(soft[gold])
        gold_exposed = not (soft[gold] or hard[gold])

        P = _min_path_cost(soft, hard, robot, gold, "steps")
        Hd = _min_path_cost(soft, hard, robot, gold, "hard")
        S = _min_path_cost(soft, hard, robot, gold, "soft")
        RT = 2.0 * _manh(gold, supply)

        waste = 1.0 if holds_bomb else 0.0          # detonate a held bomb to free the hand
        drop_laser = 1.0 if holds_laser else 0.0

        if holds_laser or lr < 0 or lc < 0:
            laser_fetch = 0.0
        else:
            laser_fetch = _manh(robot, (min(lr, R - 1), min(lc, C - 1))) + 1.0  # walk + pick up

        # Plan A: bombs only (valid only if no hard rock is on the route)
        if S > 0.5:
            fetch_bomb = 0.0 if holds_bomb else (drop_laser + d_robot_supply + 1.0)
            extra = max(0.0, S - 1.0) * (RT + 1.0)  # each further bomb needs a supply trip
            plan_a = fetch_bomb + extra + P + 1.0    # +1 final gold pickup
        else:
            plan_a = P + 1.0
        H_A = plan_a if Hd < 0.5 else float("inf")

        # Plan B: clear everything with the laser, then bomb the gold
        if gold_needs_bomb:
            # walk + laser clearing, drop laser, round trip for bomb, pick up gold
            H_B = laser_fetch + P + 1.0 + (RT + 1.0) + 1.0 + waste
        else:
            H_B = laser_fetch + P + 1.0 + waste

        H = min(H_A, H_B)

    laser_needed = Hd > 0.5

    extra_feats = np.array([
        float(gold_exists),                    # 45
        float(gold_needs_bomb),                # 46
        float(gold_exposed),                   # 47
        float(hands_empty),                    # 48
        float(laser_needed),                   # 49
        Hd / MAX_CELLS,                        # 50
        S / MAX_CELLS,                         # 51
        _norm_cost(P),                         # 52
        d_robot_supply / MAX_COST,             # 53
        _norm_cost(RT),                        # 54
        _norm_cost(H_A),                       # 55
        _norm_cost(H_B),                       # 56
        _norm_cost(H),                         # 57
        float(success),                        # 58
        float(failure),                        # 59
        rock_count / MAX_CELLS,                # 60
    ], dtype=np.float32)

    return np.concatenate([base, extra_feats]).astype(np.float32)


# ---------------------------------------------------------------------------
# intrinsic_reward
# ---------------------------------------------------------------------------
def intrinsic_reward(updated_s):
    """
    State-based dense reward: -0.1 * (estimated remaining steps).
    Terminal success gives 0 (the best possible value). Destroying the gold
    gives FAIL_REWARD, which is no better than the worst non-terminal state,
    so the agent cannot learn to end the episode early by destroying the gold.
    """
    u = np.asarray(updated_s, dtype=np.float32).reshape(-1)

    if u[6] > 0.5:           # holds gold -> episode ends with success
        return 0.0
    if u[4] < 0:             # gold no longer on the map -> destroyed by laser
        return float(FAIL_REWARD)

    remaining = float(u[57]) * MAX_COST   # estimated remaining actions (incl. pickup)
    return float(-STEP_COST * remaining)
