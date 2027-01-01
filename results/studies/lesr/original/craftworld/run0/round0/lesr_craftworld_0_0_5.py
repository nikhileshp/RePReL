import numpy as np
from collections import deque

# ---------------------------------------------------------------------------
# Source layout (227-dim spec). A 6x6 layer is row-major: cell (r, c) -> base + 6*r + c
# ---------------------------------------------------------------------------
N_SOURCE = 227
N_EXTRA = 24
MAX_GRID = 6
ROCK_BASE = 11
TREE_BASE = 47
STICKS_BASE = 119

# Assumptions (adjust if the environment differs)
ACTION_COST = 1.0        # cost of one pick-up or drop action (set 0.0 if these are free)
PHI_SCALE = 0.1          # matches the 0.1 per-step cost
INFEASIBLE_STEPS = 2.0   # infeasible states are penalised with 2 * max_steps

# Index of each extra feature inside updated_s
IDX = {
    "agent_row_norm": 227,
    "agent_col_norm": 228,
    "hand_empty": 229,
    "hammer_on_map": 230,
    "axe_on_map": 231,
    "goal_count_norm": 232,
    "manhattan_agent_hammer": 233,
    "manhattan_agent_goal": 234,
    "bfs_agent_hammer": 235,
    "hammer_reachable": 236,
    "bfs_hammer_goal": 237,
    "hammer_goal_reachable": 238,
    "bfs_agent_axe": 239,
    "axe_reachable": 240,
    "est_steps": 241,
    "est_feasible": 242,
    "can_move_N": 243,
    "can_move_S": 244,
    "can_move_W": 245,
    "can_move_E": 246,
    "on_hammer_cell": 247,
    "on_axe_cell": 248,
    "on_goal_cell": 249,
    "win_ready": 250,
}

_MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # N, S, W, E


def _layer(s, base, H, W):
    layer = np.zeros((H, W), dtype=bool)
    for r in range(H):
        for c in range(W):
            layer[r, c] = s[base + MAX_GRID * r + c] > 0.5
    return layer


def _inside(r, c, H, W):
    return 0 <= r < H and 0 <= c < W


def _item_cell(r, c, H, W):
    r, c = int(round(r)), int(round(c))
    return (r, c) if _inside(r, c, H, W) else None


def _as_set(cell):
    return {cell} if cell is not None else set()


def _passable(r, c, rock, tree, H, W, holds_hammer, holds_axe):
    if not _inside(r, c, H, W):
        return False
    if rock[r, c] and not holds_hammer:   # rock needs the hammer
        return False
    if tree[r, c] and not holds_axe:      # tree needs the axe
        return False
    return True


def _bfs(start, goals, rock, tree, H, W, holds_hammer, holds_axe):
    """Shortest number of moves from start to any goal cell, or None if unreachable."""
    if start is None or not goals:
        return None
    if start in goals:
        return 0
    dist = {start: 0}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _MOVES:
            nxt = (r + dr, c + dc)
            if nxt in dist:
                continue
            if not _passable(nxt[0], nxt[1], rock, tree, H, W, holds_hammer, holds_axe):
                continue
            dist[nxt] = dist[(r, c)] + 1
            if nxt in goals:
                return dist[nxt]
            queue.append(nxt)
    return None


def revise_state(s):
    """Return updated_s = [227 source dims] + [24 task-related dims]."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if s.shape[0] != N_SOURCE:
        raise ValueError(f"expected {N_SOURCE} source dims, got {s.shape[0]}")

    H, W = int(round(s[0])), int(round(s[1]))
    agent = (int(round(s[2])), int(round(s[3])))
    ar, ac = agent
    holds_hammer = s[6] > 0.5
    holds_axe = s[9] > 0.5
    holds_sticks = s[10] > 0.5
    hand_empty = not (holds_hammer or holds_axe or holds_sticks)

    rock = _layer(s, ROCK_BASE, H, W)
    tree = _layer(s, TREE_BASE, H, W)
    sticks = _layer(s, STICKS_BASE, H, W)
    goals = {(r, c) for r in range(H) for c in range(W) if sticks[r, c]}

    # An item is on the map only if it is not in the agent's hand.
    hammer = None if holds_hammer else _item_cell(s[4], s[5], H, W)
    axe = None if holds_axe else _item_cell(s[7], s[8], H, W)

    denom_d = max(H + W - 2, 1)   # max Manhattan distance
    denom_s = max(2 * H * W, 1)   # normaliser for step counts

    # Shortest paths under the current map and tool-dependent passability
    d_agent_goal = _bfs(agent, goals, rock, tree, H, W, holds_hammer, holds_axe)
    d_agent_hammer = _bfs(agent, _as_set(hammer), rock, tree, H, W, False, holds_axe)
    d_hammer_goal = _bfs(hammer, goals, rock, tree, H, W, True, False)
    d_agent_axe = _bfs(agent, _as_set(axe), rock, tree, H, W, holds_hammer, holds_axe)

    # Estimated remaining actions to win
    if holds_hammer:
        est = d_agent_goal
    elif d_agent_hammer is not None and d_hammer_goal is not None:
        # walk to hammer, pick it up (+1 drop if hand not empty), walk to sticks
        est = d_agent_hammer + d_hammer_goal + ACTION_COST * (1.0 if hand_empty else 2.0)
    else:
        est = None

    man_hammer = abs(ar - hammer[0]) + abs(ac - hammer[1]) if hammer is not None else None
    man_goal = min(abs(ar - r) + abs(ac - c) for r, c in goals) if goals else None

    def steps_norm(d):
        return 1.0 if d is None else min(d / denom_s, 1.0)

    moves = [float(_passable(ar + dr, ac + dc, rock, tree, H, W, holds_hammer, holds_axe))
             for dr, dc in _MOVES]

    extra = np.array([
        ar / max(H - 1, 1),                                   # 227 agent_row_norm
        ac / max(W - 1, 1),                                   # 228 agent_col_norm
        float(hand_empty),                                    # 229
        float(hammer is not None),                            # 230
        float(axe is not None),                               # 231
        len(goals) / max(H * W, 1),                           # 232 goal_count_norm
        0.0 if man_hammer is None else man_hammer / denom_d,  # 233
        0.0 if man_goal is None else man_goal / denom_d,      # 234
        0.0 if hammer is None else steps_norm(d_agent_hammer),  # 235
        float(d_agent_hammer is not None),                    # 236
        0.0 if hammer is None else steps_norm(d_hammer_goal),   # 237
        float(d_hammer_goal is not None),                     # 238
        0.0 if axe is None else steps_norm(d_agent_axe),      # 239
        float(d_agent_axe is not None),                       # 240
        steps_norm(est),                                      # 241 est_steps
        float(est is not None),                               # 242 est_feasible
        *moves,                                               # 243-246 can_move N,S,W,E
        float(hammer is not None and agent == hammer),        # 247
        float(axe is not None and agent == axe),              # 248
        float(agent in goals),                                # 249
        float(bool(holds_hammer) and agent in goals),         # 250 win_ready
    ], dtype=np.float64)

    assert extra.shape[0] == N_EXTRA
    return np.concatenate([s, extra])


def intrinsic_reward(updated_s):
    """State-based potential: Phi = -PHI_SCALE * (estimated remaining actions).
    Infeasible states get a large negative potential. Returns a float."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    H, W = int(round(u[0])), int(round(u[1]))
    max_steps = max(2 * H * W, 1)
    if u[IDX["est_feasible"]] > 0.5:
        est_steps = round(u[IDX["est_steps"]] * max_steps)
        phi = -float(est_steps)
    else:
        phi = -INFEASIBLE_STEPS * max_steps
    return float(PHI_SCALE * phi)


def shaped_reward(prev_updated_s, updated_s, gamma=0.99):
    """Recommended for training: potential-based shaping gamma*Phi(s') - Phi(s).
    This preserves the optimal policy of the original task."""
    return gamma * intrinsic_reward(updated_s) - intrinsic_reward(prev_updated_s)
