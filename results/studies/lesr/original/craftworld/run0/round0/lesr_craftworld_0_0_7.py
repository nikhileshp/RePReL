import heapq
import numpy as np

MAX_SIDE = 6
COST_NORM = 100.0            # path costs are divided by this and clipped to [0, 1]
TOOL_DETOUR = 2.0            # extra cost assumed for a rock/tree whose tool is not in hand
STEP_COST = 0.1              # same as the environment's per-step cost
HAMMER_BONUS = 1.0           # potential bonus for holding the hammer (key sub-goal)
SPARE_STICKS_PENALTY = 0.2   # holding sticks removes the goal ingredient, so discourage it
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # N, S, W, E

SRC_DIM = 227
EXTRA_NAMES = [
    "map_rows_norm", "map_cols_norm", "agent_row_norm", "agent_col_norm",
    "hammer_on_map", "axe_on_map", "hand_empty",
    "rock_frac", "tree_frac", "chopped_frac", "sticks_frac", "wheat_frac", "bread_frac",
    "agent_on_sticks", "hammer_on_agent_cell", "axe_on_agent_cell",
    "can_move_N", "can_move_S", "can_move_W", "can_move_E",
    "adj_rock_frac", "adj_tree_frac",
    "cost_to_hammer", "cost_to_axe", "cost_to_nearest_sticks", "cost_hammer_to_sticks",
    "est_cost_to_goal", "goal_reached", "goal_unreachable",
]
EXTRA_IDX = {name: SRC_DIM + i for i, name in enumerate(EXTRA_NAMES)}  # 227..255


def _grid(vec, R, C):
    """36-cell block -> 6x6 boolean grid, masked to the real R x C map."""
    g = np.asarray(vec, dtype=np.float64).reshape(MAX_SIDE, MAX_SIDE) > 0.5
    g[R:, :] = False
    g[:, C:] = False
    return g


def _norm(x):
    return float(min(x, COST_NORM) / COST_NORM)


def _step_cost(cell, rock, tree, holding_hammer, holding_axe):
    r, c = cell
    cost = 1.0
    if rock[r, c] and not holding_hammer:
        cost += TOOL_DETOUR
    if tree[r, c] and not holding_axe:
        cost += TOOL_DETOUR
    return cost


def _min_cost(start, targets, R, C, rock, tree, holding_hammer, holding_axe):
    """Dijkstra over the grid. Rocks/trees are relaxed (passable with a detour cost).
    Returns np.inf if there are no targets."""
    if not targets:
        return np.inf
    dist = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        d, cell = heapq.heappop(heap)
        if d > dist.get(cell, np.inf):
            continue
        if cell in targets:
            return d
        r, c = cell
        for dr, dc in DIRS:
            nxt = (r + dr, c + dc)
            if 0 <= nxt[0] < R and 0 <= nxt[1] < C:
                nd = d + _step_cost(nxt, rock, tree, holding_hammer, holding_axe)
                if nd < dist.get(nxt, np.inf):
                    dist[nxt] = nd
                    heapq.heappush(heap, (nd, nxt))
    return np.inf


def revise_state(s):
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    R = int(np.clip(round(s[0]), 0, MAX_SIDE))
    C = int(np.clip(round(s[1]), 0, MAX_SIDE))

    agent = (int(s[2]), int(s[3]))
    hammer_pos = (int(s[4]), int(s[5]))
    axe_pos = (int(s[7]), int(s[8]))
    hammer_held = bool(s[6] > 0.5)
    axe_held = bool(s[9] > 0.5)
    sticks_held = bool(s[10] > 0.5)

    rock = _grid(s[11:47], R, C)
    tree = _grid(s[47:83], R, C)
    chopped = _grid(s[83:119], R, C)
    sticks = _grid(s[119:155], R, C)
    wheat = _grid(s[155:191], R, C)
    bread = _grid(s[191:227], R, C)

    def in_map(cell):
        return 0 <= cell[0] < R and 0 <= cell[1] < C

    agent_in = in_map(agent)
    hammer_on_map = (not hammer_held) and in_map(hammer_pos)
    axe_on_map = (not axe_held) and in_map(axe_pos)
    sticks_cells = {(int(r), int(c)) for r, c in zip(*np.nonzero(sticks))}
    goal = hammer_held and agent_in and (agent in sticks_cells)

    # Relaxed path costs under the current inventory (inf = impossible)
    raw_hammer = 0.0 if hammer_held else (
        _min_cost(agent, {hammer_pos}, R, C, rock, tree, False, axe_held)
        if hammer_on_map else np.inf)
    raw_axe = 0.0 if axe_held else (
        _min_cost(agent, {axe_pos}, R, C, rock, tree, hammer_held, False)
        if axe_on_map else np.inf)
    raw_sticks = _min_cost(agent, sticks_cells, R, C, rock, tree, hammer_held, axe_held)
    # Cost from the hammer to the nearest sticks, assuming the hammer is in hand
    raw_h2s = 0.0 if hammer_held else (
        _min_cost(hammer_pos, sticks_cells, R, C, rock, tree, True, axe_held)
        if hammer_on_map else np.inf)

    if goal:
        est = 0.0
    elif hammer_held:
        est = raw_sticks
    else:
        est = raw_hammer + raw_h2s

    # Movement feasibility and local obstacles around the agent
    can_move = []
    adj_rock = adj_tree = 0
    for dr, dc in DIRS:
        nb = (agent[0] + dr, agent[1] + dc)
        if agent_in and in_map(nb):
            adj_rock += int(rock[nb])
            adj_tree += int(tree[nb])
            ok = (not rock[nb] or hammer_held) and (not tree[nb] or axe_held)
        else:
            ok = False
        can_move.append(float(ok))

    values = [
        R / MAX_SIDE, C / MAX_SIDE,
        agent[0] / max(R - 1, 1), agent[1] / max(C - 1, 1),
        float(hammer_on_map), float(axe_on_map),
        float(not (hammer_held or axe_held or sticks_held)),
        rock.sum() / 36.0, tree.sum() / 36.0, chopped.sum() / 36.0,
        sticks.sum() / 36.0, wheat.sum() / 36.0, bread.sum() / 36.0,
        float(agent_in and bool(sticks[agent])),
        float(hammer_on_map and hammer_pos == agent),
        float(axe_on_map and axe_pos == agent),
        *can_move,
        adj_rock / 4.0, adj_tree / 4.0,
        _norm(raw_hammer), _norm(raw_axe), _norm(raw_sticks), _norm(raw_h2s), _norm(est),
        float(goal), float(not np.isfinite(est)),
    ]
    extra = np.asarray(values, dtype=np.float32)
    assert extra.shape[0] == len(EXTRA_NAMES)
    return np.concatenate([s.astype(np.float32), extra])


def intrinsic_reward(updated_s):
    """Potential-based shaping value: Phi(s) = -STEP_COST * remaining_cost + milestones.
    Returns 0 at the goal so the terminal potential is zero."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if u[EXTRA_IDX["goal_reached"]] > 0.5:
        return 0.0
    est_steps = u[EXTRA_IDX["est_cost_to_goal"]] * COST_NORM
    phi = -STEP_COST * est_steps
    if u[6] > 0.5:       # holding the hammer
        phi += HAMMER_BONUS
    if u[10] > 0.5:      # holding sticks (wrong ingredient for the goal)
        phi -= SPARE_STICKS_PENALTY
    return float(phi)


def shaping_reward(prev_updated_s, updated_s, gamma=0.99):
    """Policy-invariant shaping F = gamma*Phi(s') - Phi(s). Use this if you want the
    shaping to be exactly potential-based; intrinsic_reward alone is a potential value."""
    return gamma * intrinsic_reward(updated_s) - intrinsic_reward(prev_updated_s)
