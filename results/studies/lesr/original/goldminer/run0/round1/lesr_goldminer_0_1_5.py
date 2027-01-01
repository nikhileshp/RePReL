import heapq
import math

import numpy as np

# ---------------------------------------------------------------- constants
GRID = 4              # source layout: 4 columns per row; soft at s[13:29], hard at s[29:45]
N_SRC = 45            # updated_s[0:45] = source state, kept unchanged
STEP_COST = 0.1       # environment cost per action
GAMMA = 0.99          # must equal the RL discount factor
H_CAP = 60.0          # normalisation for remaining steps
FAIL_STEPS = 80.0     # potential (in steps) of failure / unreachable: below every live state

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # N, S, W, E
_HOLD_GOLD = 3        # item code: gold held (goal node)
_HAND = 8             # action label for pick / put / take / gold-pickup
#   labels 0..3 = move N,S,W,E ; labels 4..7 = dig N,S,W,E ; label 8 = hand action

# extra feature indices in updated_s (45..67)
F_EXISTS = 45         # gold on map and not held
F_GOLD_ROCK = 46      # gold cell still has rock
F_FAILED = 47         # gold destroyed (terminal, -11)
F_SUCCESS = 48        # gold held (terminal, +11)
F_OVER = 49           # success or failure
F_REACH = 50          # an exact plan to the gold exists
F_H = 51              # optimal remaining steps / H_CAP (0 on success, 1 if no plan)
F_GDIST = 52          # Manhattan robot->gold / (R+C-2)
F_HAND_EMPTY = 53
F_HAND_LASER = 54
F_HAND_BOMB = 55
F_SOFT_LEFT = 56      # soft rock cells / 16
F_HARD_LEFT = 57      # hard rock cells / 16
F_GOLD_SOFT = 58      # gold cell is soft rock (needs a bomb)
F_OPT = 59            # 59..62 move N,S,W,E ; 63..66 dig N,S,W,E ; 67 hand action


# ---------------------------------------------------------------- planner
# Search node: (pos, item, lloc, rock)
#   pos   : robot cell index r*C + c
#   item  : 0 empty, 1 laser, 2 bomb, 3 gold held (goal)
#   lloc  : cell index of a loose laser on the floor, -1 if held or absent
#   rock  : bitmask of cells that still contain rock (soft or hard)
# ctx = (nbr, gold, supply, soft_mask, gdist)

def _graph(R, C, gold):
    nbr = []
    for p in range(R * C):
        r, c = divmod(p, C)
        opts = []
        for d, (dr, dc) in enumerate(_DIRS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                opts.append((d, nr * C + nc))
        nbr.append(opts)
    if gold >= 0:
        gr, gc = divmod(gold, C)
        gdist = [abs(p // C - gr) + abs(p % C - gc) for p in range(R * C)]
    else:
        gdist = [0] * (R * C)
    return nbr, gdist


def _successors(node, ctx):
    """Every single action from node. Returns (cost, next_node, label)."""
    nbr, gold, supply, soft, _ = ctx
    pos, item, lloc, rock = node
    out = []
    for d, q in nbr[pos]:
        bit = 1 << q
        if not (rock & bit):                                   # move into open cell
            out.append((1, (q, item, lloc, rock), d))
        elif item == 1 and q != gold:                          # laser: any rock but the gold
            out.append((1, (pos, 1, lloc, rock & ~bit), 4 + d))
        elif item == 2 and (soft & bit):                       # bomb: soft rock only, consumed
            out.append((1, (pos, 0, lloc, rock & ~bit), 4 + d))
    if item == 0 and lloc == pos:                              # pick up laser
        out.append((1, (pos, 1, -1, rock), _HAND))
    if item == 0 and supply == pos:                            # take a bomb
        out.append((1, (pos, 2, lloc, rock), _HAND))
    if item == 1:                                              # put laser down here
        out.append((1, (pos, 0, pos, rock), _HAND))
    if item == 0 and gold == pos and not (rock & (1 << pos)):  # pick up gold
        out.append((1, (pos, _HOLD_GOLD, lloc, rock), _HAND))
    return out


def _h(node, ctx):
    """Admissible and consistent: each move changes Manhattan distance by at most 1,
    and reaching the gold cell still needs one pickup step."""
    if node[1] == _HOLD_GOLD:
        return 0
    return ctx[4][node[0]] + 1


def _steps_to_gold(start, ctx):
    """Exact minimum number of actions from start to holding the gold (inf if none)."""
    best = {start: 0}
    heap = [(_h(start, ctx), 0, start)]
    while heap:
        _, g, node = heapq.heappop(heap)
        if node[1] == _HOLD_GOLD:
            return g
        if g > best[node]:
            continue
        for cost, nxt, _ in _successors(node, ctx):
            ng = g + cost
            if ng < best.get(nxt, math.inf):
                best[nxt] = ng
                heapq.heappush(heap, (ng + _h(nxt, ctx), ng, nxt))
    return math.inf


def _plan(R, C, rock, soft, robot, item, lloc, gold, supply):
    """Returns (optimal remaining steps, 9 flags for optimal first actions)."""
    nbr, gdist = _graph(R, C, gold)
    ctx = (nbr, gold, supply, soft, gdist)
    start = (robot, item, lloc, rock)
    D = _steps_to_gold(start, ctx)
    opt = [0.0] * 9
    if math.isfinite(D):
        for cost, nxt, label in _successors(start, ctx):
            if cost + _steps_to_gold(nxt, ctx) == D:
                opt[label] = 1.0
    return float(D), opt


# ---------------------------------------------------------------- required functions
def revise_state(s):
    """Return updated_s = [45 source dims] + [23 task dims]  (length 68)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    base = s[:N_SRC].copy()

    R = min(max(int(round(s[0])), 1), GRID)
    C = min(max(int(round(s[1])), 1), GRID)

    def idx(r, c):
        return r * C + c if (0 <= r < R and 0 <= c < C) else -1

    soft, hard = 0, 0
    for r in range(R):
        for c in range(C):
            k = GRID * r + c
            bit = 1 << (r * C + c)
            if s[29 + k] > 0.5:
                hard |= bit
            elif s[13 + k] > 0.5:
                soft |= bit
    rock = soft | hard

    robot = idx(int(round(s[2])), int(round(s[3])))
    gr, gc = int(round(s[4])), int(round(s[5]))
    gold = idx(gr, gc)
    supply = idx(int(round(s[10])), int(round(s[11])))

    holds_gold = s[6] > 0.5
    holds_laser = s[9] > 0.5
    holds_bomb = (s[12] > 0.5) and not holds_laser
    item = 1 if holds_laser else (2 if holds_bomb else 0)
    lloc = -1 if holds_laser else idx(int(round(s[7])), int(round(s[8])))

    success = holds_gold
    gold_exists = (not holds_gold) and gold >= 0
    failed = (not holds_gold) and gold < 0          # gold destroyed (coords -1)
    episode_over = success or failed
    hand_empty = not (holds_gold or holds_laser or holds_bomb)

    D, opt = math.inf, [0.0] * 9
    if success:
        D = 0.0
    elif gold_exists and robot >= 0:
        D, opt = _plan(R, C, rock, soft, robot, item, lloc, gold, supply)
    reachable = math.isfinite(D)
    H_norm = min(D, H_CAP) / H_CAP if reachable else 1.0

    max_d = max(R + C - 2, 1)
    gdist_norm = (abs(int(round(s[2])) - gr) + abs(int(round(s[3])) - gc)) / max_d \
        if gold_exists else 0.0
    gold_rock = gold_exists and bool((rock >> gold) & 1)
    gold_soft = gold_exists and bool((soft >> gold) & 1)

    extra = np.array([
        float(gold_exists),                 # 45
        float(gold_rock),                   # 46
        float(failed),                      # 47
        float(success),                     # 48
        float(episode_over),                # 49
        float(reachable),                   # 50
        H_norm,                             # 51
        gdist_norm,                         # 52
        float(hand_empty),                  # 53
        float(holds_laser),                 # 54
        float(holds_bomb),                  # 55
        bin(soft).count("1") / 16.0,        # 56
        bin(hard).count("1") / 16.0,        # 57
        float(gold_soft),                   # 58
    ] + opt, dtype=np.float64)              # 59..67

    return np.concatenate([base, extra])


def _potential(u):
    """Success > every live state > failure / unreachable."""
    if u[6] > 0.5 or u[F_SUCCESS] > 0.5:
        return 0.0
    if u[F_FAILED] > 0.5 or u[F_REACH] < 0.5:
        return -STEP_COST * FAIL_STEPS
    return -STEP_COST * H_CAP * min(u[F_H], 1.0)


def intrinsic_reward(updated_s, prev_updated_s=None):
    """Potential-based shaping F = gamma*Phi(s') - Phi(s).
    Pass the previous updated state as prev_updated_s. At episode reset, pass the
    updated initial state as prev on the first step. Without prev the reward is 0,
    because a per-state value is not policy-invariant."""
    u = np.asarray(updated_s, dtype=np.float64).reshape(-1)
    if prev_updated_s is None:
        return 0.0
    prev = np.asarray(prev_updated_s, dtype=np.float64).reshape(-1)
    return float(GAMMA * _potential(u) - _potential(prev))
