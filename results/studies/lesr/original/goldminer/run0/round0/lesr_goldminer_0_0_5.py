import math
from heapq import heappush, heappop

import numpy as np

GRID = 4                 # source layout is a fixed 4x4 block
NUM_SRC = 45             # source state dims kept as-is
EXTRA_DIM = 12           # appended dims -> updated_s[45:57]
STEP_COST = 0.1          # per-step cost from the task
H_CAP = 60.0             # normalisation cap for estimated remaining steps
DEAD_PHI = -STEP_COST * H_CAP * 1.5   # potential when gold is destroyed (worst)
BIG = 1e9


def _idx(cell):
    return cell[0] * GRID + cell[1]


def _nbrs(cell, rows, cols):
    r, c = cell
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            yield (nr, nc)


def _plan(start, item0, lloc0, gc0, gold, supply, rows, cols, soft, hard):
    """
    Dijkstra over abstract nodes (r, c, item, lloc, gc):
      item: 0 empty, 1 laser, 2 bomb, 3 gold (goal)
      lloc: cell index of a loose laser on the floor, 16 if held
      gc:   1 once the gold cell has been bombed clear
    Returns (steps_to_goal, counts_of_action_kinds_on_best_plan).
    """
    def is_rock(cell, gc):
        if cell == gold:
            return gc == 0
        return bool(soft[cell] or hard[cell])

    start_node = (start[0], start[1], item0, lloc0, gc0)
    dist = {start_node: 0.0}
    prev = {}
    heap = [(0.0, start_node)]
    goal = None

    while heap:
        d, node = heappop(heap)
        if d > dist[node]:
            continue
        r, c, item, lloc, gc = node
        cell = (r, c)
        if item == 3:
            goal = node
            break

        edges = []
        for nb in _nbrs(cell, rows, cols):
            nr, nc = nb
            if not is_rock(nb, gc):
                edges.append((1.0, (nr, nc, item, lloc, gc), 'move'))
            elif item == 1 and nb != gold:
                # laser shot + step in (laser can never hit the gold)
                edges.append((2.0, (nr, nc, item, lloc, gc), 'laser'))
            elif item == 2 and soft[nb] and not hard[nb]:
                # bomb detonation + step in, bomb consumed
                if nb == gold:
                    edges.append((2.0, (nr, nc, 0, lloc, 1), 'bomb_gold'))
                else:
                    edges.append((2.0, (nr, nc, 0, lloc, gc), 'bomb'))

        if item == 0 and lloc == _idx(cell):
            edges.append((1.0, (r, c, 1, 16, gc), 'pick_laser'))
        if item == 0 and cell == supply:
            edges.append((1.0, (r, c, 2, lloc, gc), 'pick_bomb'))
        if item == 1:
            edges.append((1.0, (r, c, 0, _idx(cell), gc), 'drop_laser'))
        if item == 0 and cell == gold and gc == 1:
            edges.append((1.0, (r, c, 3, lloc, gc), 'pick_gold'))

        for cost, nxt, kind in edges:
            nd = d + cost
            if nd < dist.get(nxt, math.inf):
                dist[nxt] = nd
                prev[nxt] = (node, kind)
                heappush(heap, (nd, nxt))

    if goal is None:
        return BIG, {}

    counts = {}
    node = goal
    while node in prev:
        node, kind = prev[node]
        counts[kind] = counts.get(kind, 0) + 1
    return dist[goal], counts


def revise_state(s):
    s = np.asarray(s, dtype=np.float64).reshape(-1)

    rows, cols = int(round(s[0])), int(round(s[1]))
    robot = (int(round(s[2])), int(round(s[3])))
    gold = (int(round(s[4])), int(round(s[5])))
    has_gold = s[6] > 0.5
    laser = (int(round(s[7])), int(round(s[8])))
    has_laser = s[9] > 0.5
    supply = (int(round(s[10])), int(round(s[11])))
    has_bomb = s[12] > 0.5

    soft, hard = {}, {}
    for r in range(rows):
        for c in range(cols):
            soft[(r, c)] = bool(s[13 + GRID * r + c] > 0.5)
            hard[(r, c)] = bool(s[29 + GRID * r + c] > 0.5)

    gold_exists = (not has_gold) and (gold in soft)
    max_d = max(rows + cols - 2, 1)

    plan_steps, counts = 0.0, {}
    if gold_exists:
        item0 = 1 if has_laser else (2 if has_bomb else 0)
        if has_laser:
            lloc0 = 16
        elif laser in soft:
            lloc0 = _idx(laser)
        else:
            lloc0 = 16
        gc0 = 0 if soft[gold] else 1
        plan_steps, counts = _plan(robot, item0, lloc0, gc0,
                                   gold, supply, rows, cols, soft, hard)
        plan_steps = min(plan_steps, BIG)

    gold_d = abs(robot[0] - gold[0]) + abs(robot[1] - gold[1])
    soft_total = sum(soft.values())
    hard_total = sum(hard.values())
    empty_hand = (not has_bomb) and (not has_laser) and (not has_gold)
    n_cells = float(GRID * GRID)

    extra = np.array([
        float(gold_exists),                                         # 45
        (gold_d / max_d) if gold_exists else 0.0,                   # 46
        float(has_bomb or has_laser),                               # 47
        float(empty_hand),                                          # 48
        float(gold_exists and gold_d == 1),                         # 49
        float(gold_exists and soft[gold]),                          # 50
        soft_total / n_cells,                                       # 51
        hard_total / n_cells,                                       # 52
        counts.get('laser', 0) / n_cells,                           # 53
        (counts.get('bomb', 0) + counts.get('bomb_gold', 0)) / n_cells,  # 54
        float(counts.get('laser', 0) > 0),                          # 55
        min(plan_steps / H_CAP, 1.0),                               # 56
    ], dtype=np.float64)

    return np.concatenate([s[:NUM_SRC], extra])


def intrinsic_reward(updated_s):
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)

    if u[6] > 0.5:          # gold in hand: episode ends with +11 (extrinsic)
        return 0.0
    if u[45] < 0.5:         # gold destroyed: episode ends with -11 (extrinsic)
        return DEAD_PHI

    remaining_steps = u[56] * H_CAP
    return -STEP_COST * remaining_steps
