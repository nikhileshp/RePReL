import numpy as np
from collections import deque

SRC_DIM = 227
GRID = 6
CELLS = GRID * GRID              # 36 cells per per-cell block
NORM = float(CELLS)              # distance normalizer

# Start indices of the per-cell blocks in the source state (row-major, 6x6)
BASE_ROCK = 11
BASE_TREE = 47
BASE_CHOP = 83
BASE_STICKS = 119
BASE_WHEAT = 155
BASE_BREAD = 191

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # N, S, W, E

# Indices of appended features, relative to SRC_DIM (so updated_s[SRC_DIM + k])
F_HOLDS_HAMMER = 0
F_HOLDS_AXE = 1
F_HOLDS_STICKS = 2
F_HAND_EMPTY = 3
F_HAMMER_EXISTS = 4
F_AXE_EXISTS = 5
F_ROCK_FRAC = 6
F_TREE_FRAC = 7
F_STICK_FRAC = 8
F_ON_STICKS = 9
F_GOAL = 10
F_NB_PASS = 11        # 11..14: N, S, W, E passable under current inventory
F_NB_ROCK = 15        # 15..18: N, S, W, E contains rock
F_NB_TREE = 19        # 19..22: N, S, W, E contains tree
F_HAMMER_DIST = 23    # BFS steps to hammer / NORM (0 if held, 1 if unreachable)
F_HAMMER_REACH = 24
F_STICKS_DIST = 25    # BFS steps to nearest sticks / NORM
F_STICKS_REACH = 26
F_HAMMER_TO_STICKS = 27  # Manhattan hammer -> nearest sticks / NORM
F_NEAREST_TREE = 28   # Manhattan agent -> nearest tree / NORM
F_NEAREST_ROCK = 29   # Manhattan agent -> nearest rock / NORM
F_EST_REMAINING = 30  # estimated steps to goal / NORM, clipped to [0, 1]
N_EXTRA = 31

# Intrinsic reward (potential) weights
PROGRESS_W = 1.0
HAMMER_W = 0.5
GOAL_W = 2.0


def _grid(s, base):
    """6x6 boolean mask from a per-cell block of the source state."""
    return s[base:base + CELLS].reshape(GRID, GRID) > 0.5


def _cells(mask, rows, cols):
    """Set of (row, col) tuples where mask is True inside the rows x cols map."""
    rr, cc = np.nonzero(mask[:rows, :cols])
    return {(int(r), int(c)) for r, c in zip(rr, cc)}


def _passable(r, c, rows, cols, rock, tree, has_h, has_a):
    if not (0 <= r < rows and 0 <= c < cols):
        return False
    if rock[r, c] and not has_h:      # rock is removed by the hammer
        return False
    if tree[r, c] and not has_a:      # tree is chopped by the axe
        return False
    return True


def _bfs(start, targets, rows, cols, rock, tree, has_h, has_a):
    """Shortest number of steps from start to any target, or -1 if unreachable."""
    if start in targets:
        return 0
    dist = {start: 0}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in DIRS:
            nxt = (r + dr, c + dc)
            if nxt in dist or not _passable(nxt[0], nxt[1], rows, cols,
                                            rock, tree, has_h, has_a):
                continue
            dist[nxt] = dist[(r, c)] + 1
            if nxt in targets:
                return dist[nxt]
            queue.append(nxt)
    return -1


def _nearest_manhattan(ar, ac, cells):
    if not cells:
        return None
    return min(abs(ar - r) + abs(ac - c) for r, c in cells)


def _nd(x):
    """Normalize a distance to [0, 1]. None or negative (unreachable/missing) -> 1.0."""
    if x is None or x < 0:
        return 1.0
    return min(float(x), NORM) / NORM


def revise_state(s):
    s = np.asarray(s, dtype=np.float64).ravel()
    if s.shape[0] != SRC_DIM:
        raise ValueError(f"expected {SRC_DIM}-dim state, got {s.shape[0]}")

    rows = int(np.clip(round(s[0]), 1, GRID))
    cols = int(np.clip(round(s[1]), 1, GRID))
    ar, ac = int(round(s[2])), int(round(s[3]))

    holds_h = s[6] > 0.5
    holds_a = s[9] > 0.5
    holds_s = s[10] > 0.5

    rock = _grid(s, BASE_ROCK)
    tree = _grid(s, BASE_TREE)
    rocks = _cells(rock, rows, cols)
    trees = _cells(tree, rows, cols)
    sticks = _cells(_grid(s, BASE_STICKS), rows, cols)

    # Hammer location: the agent's cell when held, otherwise the reported position.
    if holds_h:
        hammer = (ar, ac)
    elif s[4] >= 0 and s[5] >= 0:
        hammer = (int(round(s[4])), int(round(s[5])))
    else:
        hammer = None
    axe_exists = holds_a or (s[7] >= 0 and s[8] >= 0)

    on_sticks = (ar, ac) in sticks
    goal = holds_h and on_sticks

    # Path lengths under the current inventory.
    if holds_h:
        hammer_dist = 0
    elif hammer is not None:
        hammer_dist = _bfs((ar, ac), {hammer}, rows, cols, rock, tree,
                           False, holds_a)
    else:
        hammer_dist = -1

    sticks_dist = _bfs((ar, ac), sticks, rows, cols, rock, tree,
                       holds_h, holds_a) if sticks else -1

    if hammer is not None and sticks:
        h2s = min(abs(hammer[0] - r) + abs(hammer[1] - c) for r, c in sticks)
    else:
        h2s = None

    # Estimated remaining steps to the goal.
    if goal:
        est_raw = 0.0
    elif holds_h:
        est_raw = sticks_dist if sticks_dist >= 0 else NORM
    else:
        hd = hammer_dist if hammer_dist >= 0 else NORM
        hs = h2s if h2s is not None else NORM
        est_raw = hd + hs

    # Neighbour features (N, S, W, E).
    nb_pass, nb_rock, nb_tree = [], [], []
    for dr, dc in DIRS:
        nr, nc = ar + dr, ac + dc
        inb = 0 <= nr < rows and 0 <= nc < cols
        nb_pass.append(float(_passable(nr, nc, rows, cols, rock, tree,
                                       holds_h, holds_a)))
        nb_rock.append(float(inb and bool(rock[nr, nc])))
        nb_tree.append(float(inb and bool(tree[nr, nc])))

    feats = np.zeros(N_EXTRA, dtype=np.float64)
    feats[F_HOLDS_HAMMER] = float(holds_h)
    feats[F_HOLDS_AXE] = float(holds_a)
    feats[F_HOLDS_STICKS] = float(holds_s)
    feats[F_HAND_EMPTY] = float(not (holds_h or holds_a or holds_s))
    feats[F_HAMMER_EXISTS] = float(hammer is not None)
    feats[F_AXE_EXISTS] = float(axe_exists)
    feats[F_ROCK_FRAC] = len(rocks) / CELLS
    feats[F_TREE_FRAC] = len(trees) / CELLS
    feats[F_STICK_FRAC] = len(sticks) / CELLS
    feats[F_ON_STICKS] = float(on_sticks)
    feats[F_GOAL] = float(goal)
    feats[F_NB_PASS:F_NB_PASS + 4] = nb_pass
    feats[F_NB_ROCK:F_NB_ROCK + 4] = nb_rock
    feats[F_NB_TREE:F_NB_TREE + 4] = nb_tree
    feats[F_HAMMER_DIST] = _nd(hammer_dist)
    feats[F_HAMMER_REACH] = float(holds_h or hammer_dist >= 0)
    feats[F_STICKS_DIST] = _nd(sticks_dist)
    feats[F_STICKS_REACH] = float(sticks_dist >= 0)
    feats[F_HAMMER_TO_STICKS] = _nd(h2s)
    feats[F_NEAREST_TREE] = _nd(_nearest_manhattan(ar, ac, trees))
    feats[F_NEAREST_ROCK] = _nd(_nearest_manhattan(ar, ac, rocks))
    feats[F_EST_REMAINING] = _nd(est_raw)

    return np.concatenate([s, feats])


def intrinsic_reward(updated_s):
    """Potential Phi(s). Train with the shaping term gamma * Phi(s') - Phi(s)."""
    u = np.asarray(updated_s, dtype=np.float64).ravel()
    if u.shape[0] < SRC_DIM + N_EXTRA:
        raise ValueError("updated_s is shorter than SRC_DIM + N_EXTRA")

    ex = u[SRC_DIM:]
    holds_hammer = u[6] > 0.5                 # source dim s[6]
    est = ex[F_EST_REMAINING]                 # 0 = at goal, 1 = far/unreachable
    goal = ex[F_GOAL] > 0.5

    phi = PROGRESS_W * (1.0 - est) + HAMMER_W * float(holds_hammer) + GOAL_W * float(goal)
    return float(phi)
