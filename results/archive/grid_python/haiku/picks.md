# The selected Haiku candidate of every run

Zero-shot on 200 starts per test set, 5 seeds. Solved: within twice the fewest steps. Unseen: the run meets an abstract state that training never produced. Wrong or slow: every abstract state was seen, but the actions loop, end in failure, or take more than twice the fewest steps. The three add up to 1. The code of the features follows each table.

## minigrid: pickup

| Run | Candidate | States (unsafe) | 3 extra keys: solved / unseen / wrong or slow | 16x16: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r3c0 | 22 (6) | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| 1 | r3c2 | 310 (11) | 0.75 / 0.25 / 0.00 | 0.78 / 0.23 / 0.00 |
| 2 | r3c1 | 60 (5) | 0.88 / 0.00 / 0.12 | 1.00 / 0.00 / 0.00 |
| 3 | r3c0 | 82 (5) | 0.96 / 0.04 / 0.00 | 1.00 / 0.00 / 0.00 |
| 4 | r2c0 | 532 (3) | 0.60 / 0.40 / 0.00 | 0.50 / 0.50 / 0.00 |

<details><summary>Run 0, r3c0</summary>

```python
# phi: hold_status
def f(s, P):
    h = s['holding']
    if h is None:
        return 0
    return 1 if h == P['X'] else 2

# phi: fwd_sign
def f(s, P):
    pos = s['at'].get(P['X'])
    if pos is None:
        return 0
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    dx = pos[0] - s['agent'][0]
    dy = pos[1] - s['agent'][1]
    v = dx * fx + dy * fy
    return (v > 0) - (v < 0)

# phi: lat_sign
def f(s, P):
    pos = s['at'].get(P['X'])
    if pos is None:
        return 0
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    dx = pos[0] - s['agent'][0]
    dy = pos[1] - s['agent'][1]
    v = dy * fx - dx * fy
    return (v > 0) - (v < 0)

# phi: ahead_kind
def f(s, P):
    a = s['ahead']
    if a == 'wall':
        return 0
    if a == 'empty':
        return 1
    if a == P['X']:
        return 2
    return 3

# phi: same_side
def f(s, P):
    pos = s['at'].get(P['X'])
    door = s['at'].get('door')
    if pos is None or door is None:
        return 1
    return 1 if (s['agent'][0] < door[0]) == (pos[0] < door[0]) else 0

# psi: turn_gain
def g(s, P, a):
    if a['name'] not in ('left', 'right'):
        return 0
    pos = s['at'].get(P['X'])
    if pos is None:
        return 0
    vec = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    order = ['east', 'south', 'west', 'north']
    i = order.index(s['facing'])
    j = (i - 1) % 4 if a['name'] == 'left' else (i + 1) % 4
    dx = pos[0] - s['agent'][0]
    dy = pos[1] - s['agent'][1]
    fx, fy = vec[s['facing']]
    gx, gy = vec[order[j]]
    q_old = 2 * (dx * fx + dy * fy > 0) + (dy * fx - dx * fy == 0)
    q_new = 2 * (dx * gx + dy * gy > 0) + (dy * gx - dx * gy == 0)
    d = q_new - q_old
    return (d > 0) - (d < 0)

# psi: forward_closer
def g(s, P, a):
    if a['name'] != 'forward' or s['ahead'] != 'empty':
        return 0
    pos = s['at'].get(P['X'])
    if pos is None:
        return 0
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    dx = pos[0] - s['agent'][0]
    dy = pos[1] - s['agent'][1]
    before = abs(dx) + abs(dy)
    after = abs(dx - fx) + abs(dy - fy)
    return 1 if after < before else 0

# psi: pickup_ready
def g(s, P, a):
    return 1 if a['name'] == 'pickup' and s['ahead'] == P['X'] and s['holding'] is None else 0

```

</details>

<details><summary>Run 1, r3c2</summary>

```python
# phi: hold
def f(s, P):
    return s['holding'] is not None

# phi: fwd_cap3
def f(s, P):
    kp = s['at'].get(P['X'])
    if kp is None:
        return 0
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fd = d[s['facing']]
    v = (kp[0] - s['agent'][0]) * fd[0] + (kp[1] - s['agent'][1]) * fd[1]
    return max(-3, min(3, v))

# phi: side_cap3
def f(s, P):
    kp = s['at'].get(P['X'])
    if kp is None:
        return 0
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    o = ['east', 'south', 'west', 'north']
    rd = d[o[(o.index(s['facing']) + 1) % 4]]
    v = (kp[0] - s['agent'][0]) * rd[0] + (kp[1] - s['agent'][1]) * rd[1]
    return max(-3, min(3, v))

# phi: ahead_key
def f(s, P):
    return s['ahead'] == P['X']

# phi: fwd_free
def f(s, P):
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    c = d[s['facing']]
    w = s['window']
    return bool(w.get(c, w.get(str(c), False)))

# phi: fwd2_free
def f(s, P):
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fd = d[s['facing']]
    c = (2 * fd[0], 2 * fd[1])
    w = s['window']
    return bool(w.get(c, w.get(str(c), False)))

# phi: right_free
def f(s, P):
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    o = ['east', 'south', 'west', 'north']
    c = d[o[(o.index(s['facing']) + 1) % 4]]
    w = s['window']
    return bool(w.get(c, w.get(str(c), False)))

# phi: left_free
def f(s, P):
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    o = ['east', 'south', 'west', 'north']
    rd = d[o[(o.index(s['facing']) + 1) % 4]]
    c = (-rd[0], -rd[1])
    w = s['window']
    return bool(w.get(c, w.get(str(c), False)))

# phi: same_side
def f(s, P):
    kp = s['at'].get(P['X'])
    if kp is None:
        return False
    dp = s['at']['door']
    return (s['agent'][0] < dp[0]) == (kp[0] < dp[0])

# psi: progress
def g(s, P, a):
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    o = ['east', 'south', 'west', 'north']
    kp = s['at'].get(P['X'])
    n = a['name']
    if kp is None or n == 'drop' or n == 'toggle':
        return (False,)
    if n == 'pickup':
        return (s['ahead'] == P['X'],)
    ax, ay = s['agent']
    fd = d[s['facing']]
    dx = kp[0] - ax
    dy = kp[1] - ay
    if n == 'forward':
        ok = s['ahead'] in ('empty', 'goal') or (s['ahead'] == 'door' and bool(s['open']))
        nd = abs(kp[0] - ax - fd[0]) + abs(kp[1] - ay - fd[1])
        return (bool(ok and nd < abs(dx) + abs(dy)),)
    step = -1 if n == 'left' else 1
    nf = d[o[(o.index(s['facing']) + step) % 4]]
    return (dx * nf[0] + dy * nf[1] > dx * fd[0] + dy * fd[1],)

# psi: toggle_ready
def g(s, P, a):
    if a['name'] != 'toggle':
        return (False,)
    if s['ahead'] != 'door' or s['open']:
        return (False,)
    if not s['locked']:
        return (True,)
    h = s['holding']
    return (h is not None and s['color'].get(h) == s['color'].get('door'),)

```

</details>

<details><summary>Run 2, r3c1</summary>

```python
# phi: hand
def f(s, P):
    h = s['holding']
    return 0 if h is None else (1 if h == P['X'] else 2)

# phi: key_fwd
def f(s, P):
    X = P['X']
    ax, ay = s['agent']
    kx, ky = s['at'].get(X) or (ax, ay)
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    return max(-1, min(2, (kx - ax) * fx + (ky - ay) * fy))

# phi: key_lat
def f(s, P):
    X = P['X']
    ax, ay = s['agent']
    kx, ky = s['at'].get(X) or (ax, ay)
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    v = fx * (ky - ay) - fy * (kx - ax)
    return max(-2, min(2, v))

# phi: step_ok
def f(s, P):
    return 1 if s['ahead'] == 'empty' else 0

# phi: blockers
def f(s, P):
    X = P['X']
    ax, ay = s['agent']
    kx, ky = s['at'].get(X) or (ax, ay)
    n = 0
    for o, p in s['at'].items():
        if o == X or o in ('door', 'goal') or p is None:
            continue
        if min(ax, kx) <= p[0] <= max(ax, kx) and min(ay, ky) <= p[1] <= max(ay, ky):
            n += 1
    return min(n, 1)

# psi: pickup_key
def g(s, P, a):
    return 1 if a['name'] == 'pickup' and s['ahead'] == P['X'] else 0

# psi: pickup_wrong
def g(s, P, a):
    return 1 if a['name'] == 'pickup' and s['ahead'] not in ('wall', 'empty', P['X']) else 0

# psi: turn_gain
def g(s, P, a):
    X = P['X']
    ax, ay = s['agent']
    kx, ky = s['at'].get(X) or (ax, ay)
    dx, dy = kx - ax, ky - ay
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    if a['name'] == 'left':
        nx, ny = fy, -fx
    elif a['name'] == 'right':
        nx, ny = -fy, fx
    else:
        return 0
    v = (nx - fx) * dx + (ny - fy) * dy
    return (v > 0) - (v < 0)

# psi: fwd_closer
def g(s, P, a):
    if a['name'] != 'forward':
        return 0
    X = P['X']
    ax, ay = s['agent']
    kx, ky = s['at'].get(X) or (ax, ay)
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    old = abs(kx - ax) + abs(ky - ay)
    new = abs(kx - ax - fx) + abs(ky - ay - fy)
    return (old > new) - (old < new)

# psi: drop_other
def g(s, P, a):
    return 1 if a['name'] == 'drop' and s['holding'] is not None else 0

```

</details>

<details><summary>Run 3, r3c0</summary>

```python
# phi: hand_state
def f(s, P):
    return 0 if s['holding'] is None else (1 if s['holding'] == P['X'] else 2)

# phi: ahead_kind
def f(s, P):
    a0 = s['ahead']
    return 0 if a0 == 'wall' else 1 if a0 == 'empty' else 2 if a0 == P['X'] else 3

# phi: fwd_cap2
def f(s, P):
    x, y = s['agent']
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    k = s['at'][P['X']]
    dx, dy = (0, 0) if k is None else (k[0] - x, k[1] - y)
    fwd = dx * d[0] + dy * d[1]
    return max(-2, min(2, fwd))

# phi: side_cap2
def f(s, P):
    x, y = s['agent']
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    k = s['at'][P['X']]
    dx, dy = (0, 0) if k is None else (k[0] - x, k[1] - y)
    side = -dx * d[1] + dy * d[0]
    return max(-2, min(2, side))

# phi: fwd_enterable
def f(s, P):
    x, y = s['agent']
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    w = s['window']
    return bool(w.get(d, w.get(str(d), False)))

# phi: side_key_enterable
def f(s, P):
    x, y = s['agent']
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    k = s['at'][P['X']]
    dx, dy = (0, 0) if k is None else (k[0] - x, k[1] - y)
    side = -dx * d[1] + dy * d[0]
    w = s['window']
    c = (-d[1], d[0]) if side > 0 else (d[1], -d[0])
    return side != 0 and bool(w.get(c, w.get(str(c), False)))

# psi: forward_closer
def g(s, P, a):
    x, y = s['agent']
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    k = s['at'][P['X']]
    dx, dy = (0, 0) if k is None else (k[0] - x, k[1] - y)
    return 1 if a['name'] == 'forward' and s['ahead'] == 'empty' and abs(dx - d[0]) + abs(dy - d[1]) < abs(dx) + abs(dy) else 0

# psi: turn_toward
def g(s, P, a):
    x, y = s['agent']
    order = ['east', 'south', 'west', 'north']
    d = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    k = s['at'][P['X']]
    dx, dy = (0, 0) if k is None else (k[0] - x, k[1] - y)
    n = a['name']
    i = order.index(s['facing'])
    o = order[(i + 1) % 4 if n == 'right' else (i - 1) % 4]
    nd = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[o]
    return 1 if n in ('left', 'right') and dx * nd[0] + dy * nd[1] > dx * d[0] + dy * d[1] else 0

# psi: pickup_ready
def g(s, P, a):
    return 1 if a['name'] == 'pickup' and s['ahead'] == P['X'] and s['holding'] is None else 0

# psi: other_manip
def g(s, P, a):
    return 1 if a['name'] in ('drop', 'toggle') else 0

```

</details>

<details><summary>Run 4, r2c0</summary>

```python
# phi: key_pos_clamp3
def f(s, P):
    ax, ay = s['agent']
    p = s['at'][P['X']]
    if p is None:
        return (0, 0)
    return (max(-3, min(3, p[0] - ax)), max(-3, min(3, p[1] - ay)))

# phi: key_facing
def f(s, P):
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    p = s['at'][P['X']]
    if p is None:
        return (0, 0)
    dx = p[0] - s['agent'][0]
    dy = p[1] - s['agent'][1]
    c = fx * dx + fy * dy
    l = fy * dx - fx * dy
    return ((c > 0) - (c < 0), (l > 0) - (l < 0))

# phi: holding_other
def f(s, P):
    return s['holding'] is not None and s['holding'] != P['X']

# phi: ahead_kind
def f(s, P):
    a = s['ahead']
    if a == 'wall':
        return 0
    if a == 'empty':
        return 1
    if a == P['X']:
        return 2
    return 3

# phi: window_fwd_left_right
def f(s, P):
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    w = s['window']
    return (w.get((fx, fy), False), w.get((fy, -fx), False), w.get((-fy, fx), False))

# phi: blocked_box
def f(s, P):
    ax, ay = s['agent']
    p = s['at'][P['X']]
    if p is None:
        return 0
    x0, x1 = min(ax, p[0]), max(ax, p[0])
    y0, y1 = min(ay, p[1]), max(ay, p[1])
    n = 0
    for k in s['at']:
        q = s['at'][k]
        if 'key' in k and k != P['X'] and q is not None and x0 <= q[0] <= x1 and y0 <= q[1] <= y1:
            n += 1
    d = s['at']['door']
    if not s['open'] and d is not None and x0 <= d[0] <= x1 and y0 <= d[1] <= y1:
        n += 1
    return min(n, 2)

# psi: forward_progress
def g(s, P, a):
    if a['name'] != 'forward':
        return 0
    if s['ahead'] not in ('empty', 'goal') and not (s['ahead'] == 'door' and s['open']):
        return 3
    p = s['at'][P['X']]
    if p is None:
        return 2
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    ax, ay = s['agent']
    d0 = abs(p[0] - ax) + abs(p[1] - ay)
    d1 = abs(p[0] - ax - fx) + abs(p[1] - ay - fy)
    return 1 if d1 < d0 else 2

# psi: turn_effect
def g(s, P, a):
    n = a['name']
    if n != 'left' and n != 'right':
        return 0
    p = s['at'][P['X']]
    if p is None:
        return 2
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    dx = p[0] - s['agent'][0]
    dy = p[1] - s['agent'][1]
    if n == 'left':
        nx, ny = fy, -fx
    else:
        nx, ny = -fy, fx
    return 1 if nx * dx + ny * dy > fx * dx + fy * dy else 2

# psi: pickup_key
def g(s, P, a):
    if a['name'] != 'pickup':
        return 0
    return 1 if s['ahead'] == P['X'] else 2

```

</details>

## minigrid: unlock

| Run | Candidate | States (unsafe) | 3 extra keys: solved / unseen / wrong or slow | 16x16: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r1c3 | 144 (27) | 0.86 / 0.00 / 0.14 | 1.00 / 0.00 / 0.00 |
| 1 | r3c1 | 107 (8) | 0.94 / 0.00 / 0.06 | 1.00 / 0.00 / 0.00 |
| 2 | r3c0 | 132 (9) | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 |
| 3 | r2c3 | 138 (10) | 0.99 / 0.01 / 0.00 | 1.00 / 0.00 / 0.00 |
| 4 | r3c2 | 58 (5) | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

<details><summary>Run 0, r1c3</summary>

```python
# phi: ahead_is_door
def f(s, P):
    return int(s['ahead'] == P['D'])

# phi: offset_c4
def f(s, P):
    dx, dy = s['at'][P['D']]
    ax, ay = s['agent']
    return (max(-4, min(4, dx - ax)), max(-4, min(4, dy - ay)))

# phi: facing
def f(s, P):
    return s['facing']

# phi: holding_matching_key
def f(s, P):
    h = s['holding']
    return int(h is not None and s['color'][h] == s['color'][P['D']])

# phi: door_locked
def f(s, P):
    return int(s['locked'])

# psi: forward_free_closer
def g(s, P, a):
    if a['name'] != 'forward':
        return 0
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    fx, fy = dirs[['east', 'south', 'west', 'north'].index(s['facing'])]
    dx, dy = s['at'][P['D']]
    ax, ay = s['agent']
    free = s['ahead'] == 'empty'
    closer = abs(dx - (ax + fx)) + abs(dy - (ay + fy)) < abs(dx - ax) + abs(dy - ay)
    return int(free and closer)

# psi: turn_faces_door
def g(s, P, a):
    if a['name'] not in ('left', 'right'):
        return 0
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    i = ['east', 'south', 'west', 'north'].index(s['facing'])
    step = 1 if a['name'] == 'right' else -1
    nfx, nfy = dirs[(i + step) % 4]
    dx, dy = s['at'][P['D']]
    ax, ay = s['agent']
    return int((dx - ax) * nfx + (dy - ay) * nfy > 0)

# psi: toggle_opens_door
def g(s, P, a):
    if a['name'] != 'toggle':
        return 0
    h = s['holding']
    return int(s['ahead'] == P['D'] and h is not None and s['color'][h] == s['color'][P['D']])

```

</details>

<details><summary>Run 1, r3c1</summary>

```python
# phi: ahead_door
def f(s, P):
    return int(s['ahead'] == P['D'])

# phi: face_rel
def f(s, P):
    d = P['D']
    dx = s['at'][d][0] - s['agent'][0]
    side = (dx > 0) - (dx < 0)
    if side == 0:
        return 3
    fv = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    if fv == (side, 0):
        return 0
    if fv[0] == 0:
        return 1
    return 2

# phi: cap_x
def f(s, P):
    d = P['D']
    dx = s['at'][d][0] - s['agent'][0]
    side = (dx > 0) - (dx < 0)
    ax = dx - side
    return max(-2, min(2, ax))

# phi: cap_y
def f(s, P):
    d = P['D']
    dy = s['at'][d][1] - s['agent'][1]
    return max(-2, min(2, dy))

# phi: free_fwd
def f(s, P):
    return int(s['ahead'] == 'empty')

# phi: facing
def f(s, P):
    return {'east': 0, 'south': 1, 'west': 2, 'north': 3}[s['facing']]

# psi: progress
def g(s, P, a):
    d = P['D']
    dx = s['at'][d][0] - s['agent'][0]
    dy = s['at'][d][1] - s['agent'][1]
    side = (dx > 0) - (dx < 0)
    ax = dx - side
    ay = dy
    fv = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    n = a['name']
    if n == 'forward':
        if s['ahead'] != 'empty':
            return 0
        v = fv
    elif n == 'left':
        v = (fv[1], -fv[0])
    elif n == 'right':
        v = (-fv[1], fv[0])
    elif n == 'toggle':
        return int(s['ahead'] == d)
    else:
        return 0
    g0 = abs(ax) + abs(ay) - abs(ax - v[0]) - abs(ay - v[1])
    return (g0 > 0) - (g0 < 0)

```

</details>

<details><summary>Run 2, r3c0</summary>

```python
# phi: door_ahead
def f(s, P):
    return s['ahead'] == P['D']

# phi: fwd_cap
def f(s, P):
    FV = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = FV[s['facing']]
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx = dx - ax
    tx = rx - 1 if rx >= 0 else rx + 1
    ty = dy - ay
    F = tx * fx + ty * fy
    return max(-3, min(3, F))

# phi: lat_cap
def f(s, P):
    FV = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = FV[s['facing']]
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx = dx - ax
    tx = rx - 1 if rx >= 0 else rx + 1
    ty = dy - ay
    L = tx * (-fy) + ty * fx
    return max(-3, min(3, L))

# phi: front_free
def f(s, P):
    FV = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = FV[s['facing']]
    w = s['window']
    return bool(w.get((fx, fy), w.get(str((fx, fy)), False)))

# phi: lat_free
def f(s, P):
    FV = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = FV[s['facing']]
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx = dx - ax
    tx = rx - 1 if rx >= 0 else rx + 1
    ty = dy - ay
    L = tx * (-fy) + ty * fx
    cx, cy = (-fy, fx) if L >= 0 else (fy, -fx)
    w = s['window']
    return bool(w.get((cx, cy), w.get(str((cx, cy)), False)))

# psi: forward_free
def g(s, P, a):
    FV = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = FV[s['facing']]
    w = s['window']
    return a['name'] == 'forward' and bool(w.get((fx, fy), w.get(str((fx, fy)), False)))

# psi: forward_closer
def g(s, P, a):
    if a['name'] != 'forward':
        return False
    FV = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = FV[s['facing']]
    w = s['window']
    if not w.get((fx, fy), w.get(str((fx, fy)), False)):
        return False
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx = dx - ax
    tx = rx - 1 if rx >= 0 else rx + 1
    ty = dy - ay
    return abs(tx - fx) + abs(ty - fy) < abs(tx) + abs(ty)

# psi: turn_toward
def g(s, P, a):
    if a['name'] not in ('left', 'right'):
        return False
    FV = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = FV[s['facing']]
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx = dx - ax
    tx = rx - 1 if rx >= 0 else rx + 1
    ty = dy - ay
    if abs(tx) >= abs(ty):
        d = (1 if tx > 0 else (-1 if tx < 0 else 0), 0)
    else:
        d = (0, 1 if ty > 0 else -1)
    if a['name'] == 'left':
        nx, ny = fy, -fx
    else:
        nx, ny = -fy, fx
    return (nx * d[0] + ny * d[1]) > (fx * d[0] + fy * d[1])

# psi: toggle_at_door
def g(s, P, a):
    return a['name'] == 'toggle' and s['ahead'] == P['D']

```

</details>

<details><summary>Run 3, r2c3</summary>

```python
# phi: door_ahead
def f(s, P):
    return 1 if s['ahead'] == P['D'] else 0

# phi: fw_cap
def f(s, P):
    dirs = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = dirs[s['facing']]
    ax, ay = s['agent']
    tx, ty = s['at'][P['D']]
    fw = (tx - ax) * fx + (ty - ay) * fy
    return max(-2, min(2, fw))

# phi: lat_cap
def f(s, P):
    dirs = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = dirs[s['facing']]
    ax, ay = s['agent']
    tx, ty = s['at'][P['D']]
    lat = (tx - ax) * fy - (ty - ay) * fx
    return max(-2, min(2, lat))

# phi: fwd_blocked
def f(s, P):
    a = s['ahead']
    return 1 if (a == 'wall' or (a != 'empty' and a != P['D'])) else 0

# phi: left_open
def f(s, P):
    dirs = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = dirs[s['facing']]
    return 1 if s['window'].get((fy, -fx), False) else 0

# phi: right_open
def f(s, P):
    dirs = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = dirs[s['facing']]
    return 1 if s['window'].get((-fy, fx), False) else 0

# psi: useful
def g(s, P, a):
    dirs = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    fx, fy = dirs[s['facing']]
    ax, ay = s['agent']
    tx, ty = s['at'][P['D']]
    rx, ry = tx - ax, ty - ay
    n = a['name']
    if n == 'toggle':
        return 1 if s['ahead'] == P['D'] else 0
    if n == 'forward':
        if s['ahead'] != 'empty':
            return 0
        d0 = abs(rx) + abs(ry)
        d1 = abs(tx - (ax + fx)) + abs(ty - (ay + fy))
        return 1 if d1 < d0 else 0
    if n == 'left':
        nx, ny = fy, -fx
    elif n == 'right':
        nx, ny = -fy, fx
    else:
        return 0
    return 1 if rx * nx + ry * ny > rx * fx + ry * fy else 0

```

</details>

<details><summary>Run 4, r3c2</summary>

```python
# phi: door_ahead
def f(s, P):
    return int(s['ahead'] == P['D'])

# phi: ahead_free
def f(s, P):
    v = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    return int(bool(s['window'].get(v, False)))

# phi: faces_goal
def f(s, P):
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx, ry = dx - ax, dy - ay
    tx = rx - (1 if rx > 0 else -1)
    C = set()
    if tx > 0: C.add('east')
    if tx < 0: C.add('west')
    if ry > 0: C.add('south')
    if ry < 0: C.add('north')
    if not C: C.add('east' if rx > 0 else 'west')
    V = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    O = ['north', 'east', 'south', 'west']
    W = s['window']
    F = set(d for d in V if W.get(V[d], False))
    G = C if (tx == 0 and ry == 0) else ((C & F) or F)
    c = s['facing']
    return int(c in G)

# phi: right_goal
def f(s, P):
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx, ry = dx - ax, dy - ay
    tx = rx - (1 if rx > 0 else -1)
    C = set()
    if tx > 0: C.add('east')
    if tx < 0: C.add('west')
    if ry > 0: C.add('south')
    if ry < 0: C.add('north')
    if not C: C.add('east' if rx > 0 else 'west')
    V = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    O = ['north', 'east', 'south', 'west']
    W = s['window']
    F = set(d for d in V if W.get(V[d], False))
    G = C if (tx == 0 and ry == 0) else ((C & F) or F)
    c = s['facing']
    i = O.index(c)
    return int(O[(i + 1) % 4] in G)

# phi: left_goal
def f(s, P):
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx, ry = dx - ax, dy - ay
    tx = rx - (1 if rx > 0 else -1)
    C = set()
    if tx > 0: C.add('east')
    if tx < 0: C.add('west')
    if ry > 0: C.add('south')
    if ry < 0: C.add('north')
    if not C: C.add('east' if rx > 0 else 'west')
    V = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    O = ['north', 'east', 'south', 'west']
    W = s['window']
    F = set(d for d in V if W.get(V[d], False))
    G = C if (tx == 0 and ry == 0) else ((C & F) or F)
    c = s['facing']
    i = O.index(c)
    return int(O[(i - 1) % 4] in G)

# phi: back_goal
def f(s, P):
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx, ry = dx - ax, dy - ay
    tx = rx - (1 if rx > 0 else -1)
    C = set()
    if tx > 0: C.add('east')
    if tx < 0: C.add('west')
    if ry > 0: C.add('south')
    if ry < 0: C.add('north')
    if not C: C.add('east' if rx > 0 else 'west')
    V = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    O = ['north', 'east', 'south', 'west']
    W = s['window']
    F = set(d for d in V if W.get(V[d], False))
    G = C if (tx == 0 and ry == 0) else ((C & F) or F)
    c = s['facing']
    i = O.index(c)
    return int(O[(i + 2) % 4] in G)

# phi: sign_tx
def f(s, P):
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx = dx - ax
    tx = rx - (1 if rx > 0 else -1)
    return (tx > 0) - (tx < 0)

# phi: sign_ty
def f(s, P):
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    ry = dy - ay
    return (ry > 0) - (ry < 0)

# psi: forward_good
def g(s, P, a):
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx, ry = dx - ax, dy - ay
    tx = rx - (1 if rx > 0 else -1)
    C = set()
    if tx > 0: C.add('east')
    if tx < 0: C.add('west')
    if ry > 0: C.add('south')
    if ry < 0: C.add('north')
    if not C: C.add('east' if rx > 0 else 'west')
    V = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    W = s['window']
    F = set(d for d in V if W.get(V[d], False))
    G = C if (tx == 0 and ry == 0) else ((C & F) or F)
    c = s['facing']
    if a['name'] != 'forward':
        return 0
    return int(c in G and bool(W.get(V[c], False)))

# psi: turn_good
def g(s, P, a):
    ax, ay = s['agent']
    dx, dy = s['at'][P['D']]
    rx, ry = dx - ax, dy - ay
    tx = rx - (1 if rx > 0 else -1)
    C = set()
    if tx > 0: C.add('east')
    if tx < 0: C.add('west')
    if ry > 0: C.add('south')
    if ry < 0: C.add('north')
    if not C: C.add('east' if rx > 0 else 'west')
    V = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}
    O = ['north', 'east', 'south', 'west']
    W = s['window']
    F = set(d for d in V if W.get(V[d], False))
    G = C if (tx == 0 and ry == 0) else ((C & F) or F)
    c = s['facing']
    i = O.index(c)
    fg = c in G
    rg = O[(i + 1) % 4] in G
    lg = O[(i - 1) % 4] in G
    bg = O[(i + 2) % 4] in G
    if a['name'] == 'left':
        return int((not fg) and (lg or (bg and not rg)))
    if a['name'] == 'right':
        return int((not fg) and (rg or (bg and not lg)))
    return 0

# psi: toggle_door
def g(s, P, a):
    return int(a['name'] == 'toggle' and s['ahead'] == P['D'])

```

</details>

## minigrid: reach

| Run | Candidate | States (unsafe) | 3 extra keys: solved / unseen / wrong or slow | 16x16: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r2c0 | 320 (26) | 0.78 / 0.22 / 0.00 | 0.79 / 0.21 / 0.00 |
| 1 | r3c3 | 62 (20) | 0.88 / 0.00 / 0.12 | 1.00 / 0.00 / 0.00 |
| 2 | r2c2 | 164 (32) | 0.72 / 0.24 / 0.04 | 0.14 / 0.85 / 0.00 |
| 3 | r1c1 | 163 (24) | 0.79 / 0.10 / 0.11 | 0.64 / 0.36 / 0.00 |
| 4 | r3c0 | 1240 (83) | 0.05 / 0.92 / 0.02 | 0.23 / 0.72 / 0.04 |

<details><summary>Run 0, r2c0</summary>

```python
# phi: need
def f(s, P):
    ax, ay = s['agent']
    gx, gy = s['at'][P['G']]
    dx0 = s['at']['door'][0]
    sa = (ax > dx0) - (ax < dx0)
    sg = (gx > dx0) - (gx < dx0)
    return int(sa != 0 and sa != sg)

# phi: tdx
def f(s, P):
    ax, ay = s['agent']
    gx, gy = s['at'][P['G']]
    dx0, dy0 = s['at']['door']
    sa = (ax > dx0) - (ax < dx0)
    sg = (gx > dx0) - (gx < dx0)
    tx = dx0 if (sa != 0 and sa != sg) else gx
    return (tx > ax) - (tx < ax)

# phi: tdy
def f(s, P):
    ax, ay = s['agent']
    gx, gy = s['at'][P['G']]
    dx0, dy0 = s['at']['door']
    sa = (ax > dx0) - (ax < dx0)
    sg = (gx > dx0) - (gx < dx0)
    ty = dy0 if (sa != 0 and sa != sg) else gy
    return (ty > ay) - (ty < ay)

# phi: facing
def f(s, P):
    return s['facing']

# phi: ahead
def f(s, P):
    a = s['ahead']
    if a == 'wall':
        return 0
    if a == 'empty':
        return 1
    if a == P['G']:
        return 2
    if a == 'door':
        return 3
    return 4

# phi: clx
def f(s, P):
    ax, ay = s['agent']
    gx, gy = s['at'][P['G']]
    dx0, dy0 = s['at']['door']
    sa = (ax > dx0) - (ax < dx0)
    sg = (gx > dx0) - (gx < dx0)
    tx = dx0 if (sa != 0 and sa != sg) else gx
    tdx = (tx > ax) - (tx < ax)
    if tdx == 0:
        return 2
    return int(s['window'][(tdx, 0)])

# phi: cly
def f(s, P):
    ax, ay = s['agent']
    gx, gy = s['at'][P['G']]
    dx0, dy0 = s['at']['door']
    sa = (ax > dx0) - (ax < dx0)
    sg = (gx > dx0) - (gx < dx0)
    ty = dy0 if (sa != 0 and sa != sg) else gy
    tdy = (ty > ay) - (ty < ay)
    if tdy == 0:
        return 2
    return int(s['window'][(0, tdy)])

# phi: blk
def f(s, P):
    ax, ay = s['agent']
    gx, gy = s['at'][P['G']]
    dx0, dy0 = s['at']['door']
    sa = (ax > dx0) - (ax < dx0)
    sg = (gx > dx0) - (gx < dx0)
    tx = dx0 if (sa != 0 and sa != sg) else gx
    ty = dy0 if (sa != 0 and sa != sg) else gy
    tdx = (tx > ax) - (tx < ax)
    tdy = (ty > ay) - (ty < ay)
    cells = set()
    if tdx != 0:
        cells.add((ax + tdx, ay))
    if tdy != 0:
        cells.add((ax, ay + tdy))
    for name, pos in s['at'].items():
        if name == 'door' or name == P['G'] or pos is None:
            continue
        if tuple(pos) in cells:
            return 1
    return 0

# phi: hold
def f(s, P):
    h = s['holding']
    if h is None:
        return 0
    if s['color'].get(h) == s['color'].get('door'):
        return 1
    return 2

# psi: prod
def g(s, P, a):
    n = a['name']
    ax, ay = s['agent']
    gx, gy = s['at'][P['G']]
    dx0, dy0 = s['at']['door']
    sa = (ax > dx0) - (ax < dx0)
    sg = (gx > dx0) - (gx < dx0)
    tx, ty = (dx0, dy0) if (sa != 0 and sa != sg) else (gx, gy)
    vecs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    fi = ['east', 'south', 'west', 'north'].index(s['facing'])
    if n == 'forward':
        v = vecs[fi]
        return int(v[0] * (tx - ax) + v[1] * (ty - ay) > 0 and s['window'][v])
    if n == 'left' or n == 'right':
        nf = (fi - 1) % 4 if n == 'left' else (fi + 1) % 4
        v = vecs[nf]
        return int(v[0] * (tx - ax) + v[1] * (ty - ay) > 0 and s['window'][v])
    if n == 'pickup':
        v = vecs[fi]
        return int(s['holding'] is None and s['ahead'] not in ('wall', 'empty', 'door', P['G']) and v[0] * (tx - ax) + v[1] * (ty - ay) > 0)
    if n == 'toggle':
        h = s['holding']
        return int(s['ahead'] == 'door' and s['locked'] and h is not None and s['color'][h] == s['color']['door'])
    return 0

```

</details>

<details><summary>Run 1, r3c3</summary>

```python
# phi: phase
def f(s, P):
    d = s["at"]["door"]
    ax = s["agent"][0]
    return (ax > d[0]) - (ax < d[0]) + 1

# phi: tx
def f(s, P):
    ax, ay = s["agent"]
    d = s["at"]["door"]
    g = s["at"][P["G"]]
    tx = d[0] - ax if ax < d[0] else g[0] - ax
    return (tx > 0) - (tx < 0)

# phi: ty
def f(s, P):
    ax, ay = s["agent"]
    d = s["at"]["door"]
    g = s["at"][P["G"]]
    ty = d[1] - ay if ax < d[0] else g[1] - ay
    return (ty > 0) - (ty < 0)

# phi: fx_al
def f(s, P):
    ax, ay = s["agent"]
    d = s["at"]["door"]
    g = s["at"][P["G"]]
    tx = d[0] - ax if ax < d[0] else g[0] - ax
    sx = (tx > 0) - (tx < 0)
    fx, fy = {"east": (1, 0), "south": (0, 1), "west": (-1, 0), "north": (0, -1)}[s["facing"]]
    return fx * sx

# phi: fy_al
def f(s, P):
    ax, ay = s["agent"]
    d = s["at"]["door"]
    g = s["at"][P["G"]]
    ty = d[1] - ay if ax < d[0] else g[1] - ay
    sy = (ty > 0) - (ty < 0)
    fx, fy = {"east": (1, 0), "south": (0, 1), "west": (-1, 0), "north": (0, -1)}[s["facing"]]
    return fy * sy

# phi: ahead
def f(s, P):
    x = s["ahead"]
    if x == "wall":
        return "wall"
    if x == "empty" or x == "goal" or (x == "door" and s["open"]):
        return "free"
    return "block"

# psi: turn_gain
def g(s, P, a):
    if a["name"] not in ("left", "right"):
        return 0
    ax, ay = s["agent"]
    d = s["at"]["door"]
    g_ = s["at"][P["G"]]
    tx = d[0] - ax if ax < d[0] else g_[0] - ax
    ty = d[1] - ay if ax < d[0] else g_[1] - ay
    sx = (tx > 0) - (tx < 0)
    sy = (ty > 0) - (ty < 0)
    order = ["east", "south", "west", "north"]
    dirs = {"east": (1, 0), "south": (0, 1), "west": (-1, 0), "north": (0, -1)}
    i = order.index(s["facing"])
    j = (i + 1) % 4 if a["name"] == "right" else (i - 1) % 4
    b = dirs[s["facing"]]
    n = dirs[order[j]]
    return (n[0] * sx + n[1] * sy) - (b[0] * sx + b[1] * sy)

# psi: fwd_progress
def g(s, P, a):
    if a["name"] != "forward":
        return 0
    x = s["ahead"]
    if not (x == "empty" or x == "goal" or (x == "door" and s["open"])):
        return -2
    ax, ay = s["agent"]
    d = s["at"]["door"]
    g_ = s["at"][P["G"]]
    tx = d[0] - ax if ax < d[0] else g_[0] - ax
    ty = d[1] - ay if ax < d[0] else g_[1] - ay
    fx, fy = {"east": (1, 0), "south": (0, 1), "west": (-1, 0), "north": (0, -1)}[s["facing"]]
    return fx * ((tx > 0) - (tx < 0)) + fy * ((ty > 0) - (ty < 0))

```

</details>

<details><summary>Run 2, r2c2</summary>

```python
# phi: left_room
def f(s, P):
    return (s['agent'][0] < s['at']['door'][0],)

# phi: rel_clamped_waypoint
def f(s, P):
    ax, ay = s['agent']
    dxx, dyy = s['at']['door']
    gx, gy = s['at'][P['G']]
    tx, ty = (dxx, dyy) if ax < dxx else (gx, gy)
    dx, dy = tx - ax, ty - ay
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    fwd = dx * fx + dy * fy
    side = dy * fx - dx * fy
    return (max(-3, min(3, fwd)), max(-3, min(3, side)))

# phi: front_kind
def f(s, P):
    ahead = s['ahead']
    if ahead == 'wall':
        return (1,)
    if ahead == 'empty' or ahead == P['G'] or (ahead == 'door' and s['open']):
        return (0,)
    return (2,)

# psi: forward_progress
def g(s, P, a):
    if a['name'] != 'forward':
        return (0,)
    ax, ay = s['agent']
    dxx, dyy = s['at']['door']
    gx, gy = s['at'][P['G']]
    tx, ty = (dxx, dyy) if ax < dxx else (gx, gy)
    dx, dy = tx - ax, ty - ay
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    ahead = s['ahead']
    ok = ahead == 'empty' or ahead == P['G'] or (ahead == 'door' and s['open'])
    return (1 if (dx * fx + dy * fy > 0 and ok) else 0,)

# psi: turn_toward_waypoint
def g(s, P, a):
    if a['name'] not in ('left', 'right'):
        return (0,)
    ax, ay = s['agent']
    dxx, dyy = s['at']['door']
    gx, gy = s['at'][P['G']]
    tx, ty = (dxx, dyy) if ax < dxx else (gx, gy)
    dx, dy = tx - ax, ty - ay
    vecs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    k = ['east', 'south', 'west', 'north'].index(s['facing'])
    step = 1 if a['name'] == 'right' else 3
    nx, ny = vecs[(k + step) % 4]
    d = dx * nx + dy * ny
    return ((d > 0) - (d < 0),)

```

</details>

<details><summary>Run 3, r1c1</summary>

```python
# phi: side
def f(s, P):
    ax = s['agent'][0]
    dx = s['at']['door'][0]
    return (ax > dx) - (ax < dx)

# phi: tprog
def f(s, P):
    ax, ay = s['agent']
    tx, ty = s['at']['door'] if ax < s['at']['door'][0] else s['at'][P['G']]
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    p = (tx - ax) * fx + (ty - ay) * fy
    return (p > 0) - (p < 0)

# phi: tlat
def f(s, P):
    ax, ay = s['agent']
    tx, ty = s['at']['door'] if ax < s['at']['door'][0] else s['at'][P['G']]
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    c = (tx - ax) * fy - (ty - ay) * fx
    return (c > 0) - (c < 0)

# phi: ahead
def f(s, P):
    ax, ay = s['agent']
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    cell = (ax + fx, ay + fy)
    if s['ahead'] == 'wall':
        return 'wall'
    if cell == s['at'][P['G']]:
        return 'goal'
    if cell == s['at']['door'] and s['open']:
        return 'free'
    if s['ahead'] == 'empty':
        return 'free'
    return 'obj'

# phi: tdx_cap
def f(s, P):
    ax, ay = s['agent']
    tx, ty = s['at']['door'] if ax < s['at']['door'][0] else s['at'][P['G']]
    return max(-2, min(2, tx - ax))

# phi: tdy_cap
def f(s, P):
    ax, ay = s['agent']
    tx, ty = s['at']['door'] if ax < s['at']['door'][0] else s['at'][P['G']]
    return max(-2, min(2, ty - ay))

# psi: prog_after
def g(s, P, a):
    ax, ay = s['agent']
    tx, ty = s['at']['door'] if ax < s['at']['door'][0] else s['at'][P['G']]
    order = ['east', 'north', 'west', 'south']
    fac = s['facing']
    if a['name'] == 'left':
        fac = order[(order.index(fac) + 1) % 4]
    elif a['name'] == 'right':
        fac = order[(order.index(fac) - 1) % 4]
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[fac]
    p = (tx - ax) * fx + (ty - ay) * fy
    return (p > 0) - (p < 0)

# psi: step_ok
def g(s, P, a):
    if a['name'] != 'forward':
        return 0
    ax, ay = s['agent']
    fx, fy = {'east': (1, 0), 'south': (0, 1), 'west': (-1, 0), 'north': (0, -1)}[s['facing']]
    cell = (ax + fx, ay + fy)
    if s['ahead'] == 'empty' or cell == s['at'][P['G']]:
        return 1
    if cell == s['at']['door'] and s['open']:
        return 1
    return 0

```

</details>

<details><summary>Run 4, r3c0</summary>

```python
# phi: side_facing_window_key
def f(s, P):
    ax, ay = s['agent']
    dx, dy = s['at']['door']
    gx, gy = s['at'][P['G']]
    side = (ax > dx) - (ax < dx)
    tx, ty = (gx, gy) if side >= 0 else (dx, dy)
    ex, ey = tx - ax, ty - ay
    R = set()
    if ex > 0:
        R.add(0)
    if ey > 0:
        R.add(1)
    if ex < 0:
        R.add(2)
    if ey < 0:
        R.add(3)
    fi = ['east', 'south', 'west', 'north'].index(s['facing'])
    fwd_red = fi in R
    right_red = (fi + 1) % 4 in R
    left_red = (fi + 3) % 4 in R
    back_red = (fi + 2) % 4 in R
    ahead = s['ahead']
    fwd_pass = ahead == 'empty' or ahead == P['G'] or (ahead == 'door' and s['open'])
    hold = 0 if s['holding'] is None else (1 if s['color'][s['holding']] == s['color']['door'] else 2)
    key_win = any(k not in (P['G'], 'door') and p is not None and abs(p[0] - ax) <= 2 and abs(p[1] - ay) <= 2 for k, p in s['at'].items())
    w = s['window']
    e4 = (w.get((1, 0), False), w.get((0, 1), False), w.get((-1, 0), False), w.get((0, -1), False))
    return (side, fwd_red, right_red, left_red, back_red, fwd_pass, hold, key_win, s['open'], e4)

# psi: good_progress
def g(s, P, a):
    ax, ay = s['agent']
    dx, dy = s['at']['door']
    gx, gy = s['at'][P['G']]
    side = (ax > dx) - (ax < dx)
    tx, ty = (gx, gy) if side >= 0 else (dx, dy)
    ex, ey = tx - ax, ty - ay
    R = set()
    if ex > 0:
        R.add(0)
    if ey > 0:
        R.add(1)
    if ex < 0:
        R.add(2)
    if ey < 0:
        R.add(3)
    fi = ['east', 'south', 'west', 'north'].index(s['facing'])
    fwd_red = fi in R
    right_red = (fi + 1) % 4 in R
    left_red = (fi + 3) % 4 in R
    back_red = (fi + 2) % 4 in R
    ahead = s['ahead']
    fwd_pass = ahead == 'empty' or ahead == P['G'] or (ahead == 'door' and s['open'])
    n = a['name']
    good = False
    if n == 'forward':
        good = fwd_pass and fwd_red
    elif n == 'right':
        good = (not fwd_red) and (right_red or (back_red and not left_red))
    elif n == 'left':
        good = (not fwd_red) and (left_red or (back_red and not right_red))
    elif n == 'pickup':
        good = s['holding'] is None and ahead not in ('empty', 'wall', 'door', P['G'])
    elif n == 'drop':
        good = s['holding'] is not None and ahead == 'empty' and s['color'][s['holding']] != s['color']['door']
    elif n == 'toggle':
        good = ahead == 'door' and not s['open'] and s['holding'] is not None and s['color'][s['holding']] == s['color']['door']
    return (1 if good else 0,)

```

</details>

## dungeon: attack_enemy

| Run | Candidate | States (unsafe) | large room: solved / unseen / wrong or slow | 3 enemies: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r3c0 | 414 (58) | 0.38 / 0.59 / 0.03 | 0.46 / 0.46 / 0.08 |
| 1 | r1c2 | 63 (15) | 0.02 / 0.97 / 0.01 | 0.04 / 0.94 / 0.02 |
| 2 | r2c3 | 492 (67) | 0.21 / 0.51 / 0.28 | 0.28 / 0.64 / 0.08 |
| 3 | r3c3 | 63 (45) | 0.49 / 0.00 / 0.51 | 0.46 / 0.00 / 0.54 |
| 4 | r2c0 | 621 (53) | 0.05 / 0.95 / 0.00 | 0.07 / 0.94 / 0.00 |

<details><summary>Run 0, r3c0</summary>

```python
# phi: dist
def f(s, P):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return 3
    d = abs(e['at'][0] - s['agent'][0]) + abs(e['at'][1] - s['agent'][1])
    return min(d, 3)

# phi: sdir
def f(s, P):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return (0, 0)
    dr = e['at'][0] - s['agent'][0]
    dc = e['at'][1] - s['agent'][1]
    return ((dr > 0) - (dr < 0), (dc > 0) - (dc < 0))

# phi: facing_enemy
def f(s, P):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return False
    dr, dc = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return (s['agent'][0] + dr, s['agent'][1] + dc) == tuple(e['at'])

# phi: agitated
def f(s, P):
    return bool(s['enemy'][P['E']]['agitated'])

# phi: hp
def f(s, P):
    return min(s['hp'], 3)

# phi: lethal
def f(s, P):
    dmg = {'dragon': 2, 'skeleton': 1, 'wraith': 3}.get(s['enemy'][P['E']]['kind'], 1)
    return dmg >= s['hp']

# phi: enemy_hp
def f(s, P):
    return min(s['enemy'][P['E']]['hp'], 3)

# phi: step_free
def f(s, P):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return False
    dr = e['at'][0] - s['agent'][0]
    dc = e['at'][1] - s['agent'][1]
    if dr != 0:
        return bool(s['window'].get(((dr > 0) - (dr < 0), 0), False))
    if dc != 0:
        return bool(s['window'].get((0, (dc > 0) - (dc < 0)), False))
    return False

# psi: free
def g(s, P, a):
    if a['to'] is None:
        return 0
    off = (a['to'][0] - s['agent'][0], a['to'][1] - s['agent'][1])
    return int(bool(s['window'].get(off, False)))

# psi: progress
def g(s, P, a):
    if a['to'] is None:
        return 0
    off = (a['to'][0] - s['agent'][0], a['to'][1] - s['agent'][1])
    if not s['window'].get(off, False) or s['enemy'][P['E']]['at'] is None:
        return 0
    er, ec = s['enemy'][P['E']]['at']
    ar, ac = s['agent']
    tr, tc = a['to']
    old = abs(ar - er) + abs(ac - ec)
    new = abs(tr - er) + abs(tc - ec)
    return (new > old) - (new < old)

```

</details>

<details><summary>Run 1, r1c2</summary>

```python
# phi: rel_clamp
def f(s, P):
    en = s['enemy'][P['E']]
    ar, ac = s['agent']
    er, ec = en['at']
    return (max(-2, min(2, er - ar)), max(-2, min(2, ec - ac)))

# phi: faces_enemy
def f(s, P):
    en = s['enemy'][P['E']]
    ar, ac = s['agent']
    er, ec = en['at']
    fv = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return int((er - ar, ec - ac) == fv)

# phi: must_defend
def f(s, P):
    en = s['enemy'][P['E']]
    ar, ac = s['agent']
    er, ec = en['at']
    if not en['agitated'] or abs(er - ar) + abs(ec - ac) != 1:
        return 0
    dmg = {'dragon': 2, 'skeleton': 1, 'wraith': 3}.get(en['kind'], 3)
    left = s['hp'] - (en['hp'] - 1) * dmg
    return int(left < 1)

# phi: free_neighbors
def f(s, P):
    w = s['window']
    return (int(w.get((-1, 0), False)), int(w.get((1, 0), False)), int(w.get((0, -1), False)), int(w.get((0, 1), False)))

# psi: move_effect
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return (0, 0, 0)
    en = s['enemy'][P['E']]
    ar, ac = s['agent']
    tr, tc = a['to']
    er, ec = en['at']
    moved = int(s['window'].get((tr - ar, tc - ac), False))
    faces = int((tr, tc) == (er, ec))
    toward = int(abs(er - tr) + abs(ec - tc) < abs(er - ar) + abs(ec - ac))
    return (moved, faces, toward)

```

</details>

<details><summary>Run 2, r2c3</summary>

```python
# phi: state_features_fine
def f(s, P):
    E = P['E']
    en = s['enemy'][E]
    ar, ac = s['agent']
    if en['at'] is None:
        return (0, 0, 0, 0, 0, 0, 0, 0, 0)
    er, ec = en['at']
    dr, dc = er - ar, ec - ac
    adj = 1 if abs(dr) + abs(dc) == 1 else 0
    fwd = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    facing = 1 if adj == 1 and fwd == (dr, dc) else 0
    ehp = min(en['hp'], 3)
    agit = 1 if en['agitated'] else 0
    dmg = {'dragon': 2, 'skeleton': 1, 'wraith': 3}.get(en['kind'], 3)
    lethal = 1 if s['hp'] <= dmg else 0
    ahp = min(s['hp'], 3)
    cl = 0
    for d in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = ar + d[0], ac + d[1]
        if s['window'].get(d, False) and (nr, nc) != (er, ec) and abs(er - nr) + abs(ec - nc) < abs(dr) + abs(dc):
            cl += 1
    return (adj, facing, ehp, agit, lethal, ahp, max(-2, min(2, dr)), max(-2, min(2, dc)), min(cl, 2))

# psi: action_features
def g(s, P, a):
    E = P['E']
    en = s['enemy'][E]
    if a['name'] not in ('up', 'down', 'left', 'right') or en['at'] is None:
        return (0, 0, 0, 0)
    ar, ac = s['agent']
    er, ec = en['at']
    tr, tc = a['to']
    turn = 1 if (tr, tc) == (er, ec) else 0
    enterable = 1 if s['window'].get((tr - ar, tc - ac), False) and turn == 0 else 0
    to_adj = 1 if abs(tr - er) + abs(tc - ec) == 1 else 0
    closer = 1 if abs(tr - er) + abs(tc - ec) < abs(er - ar) + abs(ec - ac) else 0
    return (enterable, to_adj, closer, turn)

```

</details>

<details><summary>Run 3, r3c3</summary>

```python
# phi: facing_E
def f(s, P):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return 0
    ar, ac = s['agent']
    er, ec = e['at']
    d = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return int((ar + d[0], ac + d[1]) == (er, ec))

# phi: dist_E
def f(s, P):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return 3
    ar, ac = s['agent']
    er, ec = e['at']
    return min(abs(er - ar) + abs(ec - ac), 3)

# phi: aligned
def f(s, P):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return 0
    ar, ac = s['agent']
    er, ec = e['at']
    return int(er == ar or ec == ac)

# phi: E_agitated
def f(s, P):
    return int(s['enemy'][P['E']]['agitated'])

# phi: E_hp
def f(s, P):
    return min(max(s['enemy'][P['E']]['hp'], 0), 3)

# phi: hp_margin
def f(s, P):
    k = s['enemy'][P['E']]['kind']
    dmg = {'dragon': 2, 'skeleton': 1, 'wraith': 3}.get(k, 3)
    return min(max(s['hp'] - dmg, 0), 2)

# psi: faces_after
def g(s, P, a):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return 0
    ar, ac = s['agent']
    er, ec = e['at']
    nr, nc, nf = ar, ac, s['facing']
    if a['name'] in ('up', 'down', 'left', 'right'):
        nf = a['name']
        tr, tc = a['to']
        if s['window'].get((tr - ar, tc - ac), False):
            nr, nc = tr, tc
    d = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[nf]
    return int((nr + d[0], nc + d[1]) == (er, ec))

# psi: dist_delta
def g(s, P, a):
    e = s['enemy'][P['E']]
    if e['at'] is None:
        return 1
    ar, ac = s['agent']
    er, ec = e['at']
    before = abs(er - ar) + abs(ec - ac)
    nr, nc = ar, ac
    if a['name'] in ('up', 'down', 'left', 'right'):
        tr, tc = a['to']
        if s['window'].get((tr - ar, tc - ac), False):
            nr, nc = tr, tc
    after = abs(er - nr) + abs(ec - nc)
    return max(-1, min(1, after - before)) + 1

# psi: moved
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return 0
    ar, ac = s['agent']
    tr, tc = a['to']
    return int(s['window'].get((tr - ar, tc - ac), False))

```

</details>

<details><summary>Run 4, r2c0</summary>

```python
# phi: facing_enemy
def f(s, P):
    en = s['enemy'][P['E']]
    if en['at'] is None:
        return False
    dr, dc = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return (s['agent'][0] + dr, s['agent'][1] + dc) == tuple(en['at'])

# phi: enemy_dist
def f(s, P):
    en = s['enemy'][P['E']]
    if en['at'] is None:
        return 4
    return min(abs(en['at'][0] - s['agent'][0]) + abs(en['at'][1] - s['agent'][1]), 4)

# phi: aligned
def f(s, P):
    en = s['enemy'][P['E']]
    if en['at'] is None:
        return False
    return en['at'][0] == s['agent'][0] or en['at'][1] == s['agent'][1]

# phi: row_sign
def f(s, P):
    en = s['enemy'][P['E']]
    if en['at'] is None:
        return 0
    return (en['at'][0] > s['agent'][0]) - (en['at'][0] < s['agent'][0])

# phi: col_sign
def f(s, P):
    en = s['enemy'][P['E']]
    if en['at'] is None:
        return 0
    return (en['at'][1] > s['agent'][1]) - (en['at'][1] < s['agent'][1])

# phi: threat
def f(s, P):
    return bool(s['enemy'][P['E']]['agitated'])

# phi: enemy_hp
def f(s, P):
    return min(s['enemy'][P['E']]['hp'], 3)

# phi: strike_margin
def f(s, P):
    kind = s['enemy'][P['E']]['kind']
    if kind == 'wraith':
        dmg = 3
    elif kind == 'skeleton':
        dmg = 1
    else:
        dmg = 2
    return min(max(s['hp'] - dmg, 0), 2)

# phi: others_threat
def f(s, P):
    me = P['E']
    ar, ac = s['agent']
    for e in s['enemy']:
        en = s['enemy'][e]
        if e != me and not en['dead'] and en['agitated'] and en['at'] is not None and abs(en['at'][0] - ar) + abs(en['at'][1] - ac) == 1:
            return True
    return False

# phi: open_up
def f(s, P):
    return bool(s['window'][(-1, 0)])

# phi: open_down
def f(s, P):
    return bool(s['window'][(1, 0)])

# phi: open_left
def f(s, P):
    return bool(s['window'][(0, -1)])

# phi: open_right
def f(s, P):
    return bool(s['window'][(0, 1)])

# psi: closer
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return False
    en = s['enemy'][P['E']]
    if en['at'] is None:
        return False
    er, ec = en['at']
    before = abs(er - s['agent'][0]) + abs(ec - s['agent'][1])
    after = abs(er - a['to'][0]) + abs(ec - a['to'][1])
    return after < before

# psi: to_adj
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return False
    en = s['enemy'][P['E']]
    if en['at'] is None:
        return False
    er, ec = en['at']
    return abs(er - a['to'][0]) + abs(ec - a['to'][1]) == 1

# psi: blocked
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return False
    key = (a['to'][0] - s['agent'][0], a['to'][1] - s['agent'][1])
    return not s['window'].get(key, False)

# psi: into_enemy
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return False
    en = s['enemy'][P['E']]
    return en['at'] is not None and tuple(a['to']) == tuple(en['at'])

```

</details>

## dungeon: get_key_in_door

| Run | Candidate | States (unsafe) | large room: solved / unseen / wrong or slow | 3 enemies: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r2c0 | 170 (25) | 0.37 / 0.60 / 0.02 | 0.18 / 0.78 / 0.05 |
| 1 | r1c3 | 172 (22) | 0.26 / 0.66 / 0.08 | 0.19 / 0.71 / 0.10 |
| 2 | r3c2 | 153 (17) | 0.43 / 0.57 / 0.00 | 0.26 / 0.73 / 0.01 |
| 3 | r2c0 | 292 (14) | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| 4 | r1c2 | 237 (10) | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 |

<details><summary>Run 0, r2c0</summary>

```python
# phi: phase
def f(s, P):
    k = s['key'][P['K']]
    if k['in_door']:
        return 3
    if k['held']:
        return 2
    if k['at'] is not None:
        return 1
    return 0

# phi: hp
def f(s, P):
    return min(s['hp'], 3)

# phi: enemy_hp
def f(s, P):
    e = s['key'][P['K']]['enemy']
    return min(s['enemy'][e]['hp'], 4)

# phi: enemy_agitated
def f(s, P):
    x = s['enemy'][s['key'][P['K']]['enemy']]
    return int(x['agitated'] and not x['dead'])

# phi: target_offset
def f(s, P):
    k = s['key'][P['K']]
    e = k['enemy']
    if k['in_door']:
        return (0, 0)
    if k['held']:
        t = s['door']
    elif k['at'] is not None:
        t = k['at']
    else:
        t = s['enemy'][e]['at']
    if t is None:
        return (0, 0)
    ar, ac = s['agent']
    return (max(-2, min(2, t[0] - ar)), max(-2, min(2, t[1] - ac)))

# phi: facing_target
def f(s, P):
    k = s['key'][P['K']]
    e = k['enemy']
    if k['in_door']:
        return 0
    if k['held']:
        t = s['door']
    elif k['at'] is not None:
        t = k['at']
    else:
        t = s['enemy'][e]['at']
    if t is None:
        return 0
    d = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    ar, ac = s['agent']
    return int((ar + d[0], ac + d[1]) == (t[0], t[1]))

# phi: open_step
def f(s, P):
    k = s['key'][P['K']]
    e = k['enemy']
    if k['in_door']:
        return 0
    if k['held']:
        t = s['door']
    elif k['at'] is not None:
        t = k['at']
    else:
        t = s['enemy'][e]['at']
    if t is None:
        return 0
    ar, ac = s['agent']
    dr = max(-2, min(2, t[0] - ar))
    dc = max(-2, min(2, t[1] - ac))
    if dr == 0 and dc == 0:
        return 1
    if abs(dr) >= abs(dc):
        step = (1 if dr > 0 else -1, 0)
    else:
        step = (0, 1 if dc > 0 else -1)
    return int(s['window'].get(step, False))

# phi: threat
def f(s, P):
    ar, ac = s['agent']
    for x in s['enemy'].values():
        if not x['dead'] and x['agitated'] and x['at'] is not None and abs(x['at'][0] - ar) + abs(x['at'][1] - ac) == 1:
            return 1
    return 0

# phi: adjacent_alive
def f(s, P):
    ar, ac = s['agent']
    n = 0
    for x in s['enemy'].values():
        if not x['dead'] and x['at'] is not None and abs(x['at'][0] - ar) + abs(x['at'][1] - ac) == 1:
            n += 1
    return min(n, 2)

# psi: move_effect
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return 0
    k = s['key'][P['K']]
    e = k['enemy']
    if k['in_door']:
        return 0
    if k['held']:
        t = s['door']
    elif k['at'] is not None:
        t = k['at']
    else:
        t = s['enemy'][e]['at']
    if t is None:
        return 0
    ar, ac = s['agent']
    tr, tc = a['to']
    if not s['window'].get((tr - ar, tc - ac), False):
        return 3
    d0 = abs(t[0] - ar) + abs(t[1] - ac)
    d1 = abs(t[0] - tr) + abs(t[1] - tc)
    return 1 if d1 < d0 else 2

```

</details>

<details><summary>Run 1, r1c3</summary>

```python
# phi: held
def f(s, P):
    return int(s['key'][P['K']]['held'])

# phi: offset_row
def f(s, P):
    k = s['key'][P['K']]
    tc = s['door'] if k['held'] else k['at']
    if tc is None:
        return 0
    a = s['agent']
    return max(-3, min(3, tc[0] - a[0]))

# phi: offset_col
def f(s, P):
    k = s['key'][P['K']]
    tc = s['door'] if k['held'] else k['at']
    if tc is None:
        return 0
    a = s['agent']
    return max(-3, min(3, tc[1] - a[1]))

# phi: facing_target
def f(s, P):
    k = s['key'][P['K']]
    tc = s['door'] if k['held'] else k['at']
    if tc is None:
        return 0
    a = s['agent']
    v = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return int((a[0] + v[0], a[1] + v[1]) == tuple(tc))

# phi: facing_living_enemy
def f(s, P):
    a = s['agent']
    v = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    c = (a[0] + v[0], a[1] + v[1])
    for x in s['enemy'].values():
        if not x['dead'] and x['at'] is not None and tuple(x['at']) == c:
            return 1
    return 0

# phi: threat
def f(s, P):
    a = s['agent']
    n = 0
    for x in s['enemy'].values():
        if not x['dead'] and x['at'] is not None and x['agitated']:
            if abs(x['at'][0] - a[0]) + abs(x['at'][1] - a[1]) == 1:
                n += 1
    return min(n, 2)

# phi: hp
def f(s, P):
    return min(s['hp'], 4)

# psi: progress
def g(s, P, a):
    if a['to'] is None:
        return 0
    k = s['key'][P['K']]
    tc = s['door'] if k['held'] else k['at']
    if tc is None:
        return 0
    p = s['agent']
    q = a['to']
    d0 = abs(tc[0] - p[0]) + abs(tc[1] - p[1])
    d1 = abs(tc[0] - q[0]) + abs(tc[1] - q[1])
    return int(d1 < d0)

# psi: blocked
def g(s, P, a):
    if a['to'] is None:
        return 0
    p = s['agent']
    q = a['to']
    return int(not s['window'].get((q[0] - p[0], q[1] - p[1]), False))

# psi: turn_to_target
def g(s, P, a):
    if a['to'] is None:
        return 0
    k = s['key'][P['K']]
    tc = s['door'] if k['held'] else k['at']
    return int(tc is not None and tuple(a['to']) == tuple(tc))

# psi: exposed_after
def g(s, P, a):
    if a['name'] == 'defend':
        return 0
    p = s['agent']
    q = p
    if a['to'] is not None:
        off = (a['to'][0] - p[0], a['to'][1] - p[1])
        if s['window'].get(off, False):
            q = a['to']
    n = 0
    for x in s['enemy'].values():
        if not x['dead'] and x['at'] is not None and x['agitated']:
            if abs(x['at'][0] - q[0]) + abs(x['at'][1] - q[1]) == 1:
                n += 1
    return min(n, 1)

```

</details>

<details><summary>Run 2, r3c2</summary>

```python
# phi: phase
def f(s, P):
    key = s['key'][P['K']]
    if key['in_door']:
        return 2
    return 1 if key['held'] else 0

# phi: ready
def f(s, P):
    key = s['key'][P['K']]
    if key['in_door']:
        return 0
    ar, ac = s['agent']
    tr, tc = (s['door'] if key['held'] else tuple(key['at']))
    dr, dc = tr - ar, tc - ac
    fv = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return 1 if abs(dr) + abs(dc) == 1 and fv == (dr, dc) else 0

# phi: cap_row
def f(s, P):
    key = s['key'][P['K']]
    if key['in_door']:
        return 0
    ar = s['agent'][0]
    tr = (s['door'] if key['held'] else tuple(key['at']))[0]
    return max(-2, min(2, tr - ar))

# phi: cap_col
def f(s, P):
    key = s['key'][P['K']]
    if key['in_door']:
        return 0
    ac = s['agent'][1]
    tc = (s['door'] if key['held'] else tuple(key['at']))[1]
    return max(-2, min(2, tc - ac))

# phi: free_row
def f(s, P):
    key = s['key'][P['K']]
    if key['in_door']:
        return 0
    ar, ac = s['agent']
    tr = (s['door'] if key['held'] else tuple(key['at']))[0]
    if tr == ar:
        return 0
    return 2 if s['window'][(1 if tr > ar else -1, 0)] else 1

# phi: free_col
def f(s, P):
    key = s['key'][P['K']]
    if key['in_door']:
        return 0
    ar, ac = s['agent']
    tc = (s['door'] if key['held'] else tuple(key['at']))[1]
    if tc == ac:
        return 0
    return 2 if s['window'][(0, 1 if tc > ac else -1)] else 1

# phi: threat
def f(s, P):
    ar, ac = s['agent']
    for e in s['enemy'].values():
        if (not e['dead']) and e['agitated'] and e['at'] is not None:
            er, ec = e['at']
            if abs(er - ar) + abs(ec - ac) == 1:
                return 1
    return 0

# phi: hp3
def f(s, P):
    return min(3, max(0, s['hp']))

# psi: closer
def g(s, P, a):
    key = s['key'][P['K']]
    if key['in_door'] or a['name'] not in ('up', 'down', 'left', 'right'):
        return 0
    ar, ac = s['agent']
    tr, tc = (s['door'] if key['held'] else tuple(key['at']))
    to_r, to_c = a['to']
    return 1 if abs(tr - to_r) + abs(tc - to_c) < abs(tr - ar) + abs(tc - ac) else 0

# psi: free
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return 0
    ar, ac = s['agent']
    to_r, to_c = a['to']
    return 1 if s['window'][(to_r - ar, to_c - ac)] else 0

# psi: act_ready
def g(s, P, a):
    if a['name'] not in ('pickup', 'unlock'):
        return 0
    key = s['key'][P['K']]
    if key['in_door']:
        return 0
    ar, ac = s['agent']
    tr, tc = (s['door'] if key['held'] else tuple(key['at']))
    fv = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return 1 if (ar + fv[0], ac + fv[1]) == (tr, tc) else 0

# psi: faces_enemy
def g(s, P, a):
    if a['name'] != 'attack':
        return 0
    ar, ac = s['agent']
    fv = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    fc = (ar + fv[0], ac + fv[1])
    for e in s['enemy'].values():
        if (not e['dead']) and e['at'] is not None and tuple(e['at']) == fc:
            return 1
    return 0

```

</details>

<details><summary>Run 3, r2c0</summary>

```python
# phi: held
def f(s, P):
    return int(s['key'][P['K']]['held'])

# phi: tgt_dr
def f(s, P):
    k = s['key'][P['K']]
    t = tuple(s['door']) if (k['held'] or k['at'] is None) else tuple(k['at'])
    return max(-2, min(2, t[0] - s['agent'][0]))

# phi: tgt_dc
def f(s, P):
    k = s['key'][P['K']]
    t = tuple(s['door']) if (k['held'] or k['at'] is None) else tuple(k['at'])
    return max(-2, min(2, t[1] - s['agent'][1]))

# phi: faced_tgt
def f(s, P):
    k = s['key'][P['K']]
    t = tuple(s['door']) if (k['held'] or k['at'] is None) else tuple(k['at'])
    d = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return int((s['agent'][0] + d[0], s['agent'][1] + d[1]) == t)

# phi: open_up
def f(s, P):
    return int(s['window'][(-1, 0)])

# phi: open_down
def f(s, P):
    return int(s['window'][(1, 0)])

# phi: open_left
def f(s, P):
    return int(s['window'][(0, -1)])

# phi: open_right
def f(s, P):
    return int(s['window'][(0, 1)])

# phi: hp
def f(s, P):
    return min(s['hp'], 3)

# phi: near_alive
def f(s, P):
    ar, ac = s['agent']
    best = 3
    for e in s['enemy']:
        v = s['enemy'][e]
        if not v['dead'] and v['at'] is not None:
            best = min(best, abs(v['at'][0] - ar) + abs(v['at'][1] - ac))
    return best

# phi: threat
def f(s, P):
    ar, ac = s['agent']
    for e in s['enemy']:
        v = s['enemy'][e]
        if not v['dead'] and v['at'] is not None and v['agitated']:
            if abs(v['at'][0] - ar) + abs(v['at'][1] - ac) == 1:
                return 1
    return 0

# psi: closer
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return 0
    k = s['key'][P['K']]
    t = tuple(s['door']) if (k['held'] or k['at'] is None) else tuple(k['at'])
    ar, ac = s['agent']
    nr, nc = a['to']
    if not s['window'][(nr - ar, nc - ac)]:
        return 0
    before = abs(t[0] - ar) + abs(t[1] - ac)
    after = abs(t[0] - nr) + abs(t[1] - nc)
    return int(after < before)

# psi: moves
def g(s, P, a):
    if a['name'] not in ('up', 'down', 'left', 'right'):
        return 0
    ar, ac = s['agent']
    nr, nc = a['to']
    return int(s['window'][(nr - ar, nc - ac)])

# psi: attack_kind
def g(s, P, a):
    if a['name'] != 'attack':
        return 0
    ar, ac = s['agent']
    d = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    cell = (ar + d[0], ac + d[1])
    best = 0
    for e in s['enemy']:
        v = s['enemy'][e]
        if not v['dead'] and v['at'] is not None and tuple(v['at']) == cell:
            best = 2 if v['hp'] == 1 else 1
    return best

# psi: pick_kind
def g(s, P, a):
    if a['name'] != 'pickup':
        return 0
    ar, ac = s['agent']
    d = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    cell = (ar + d[0], ac + d[1])
    res = 0
    for k in s['key']:
        v = s['key'][k]
        if v['at'] is not None and tuple(v['at']) == cell:
            res = 2 if k == P['K'] else 1
    return res

# psi: unlock_ok
def g(s, P, a):
    if a['name'] != 'unlock':
        return 0
    ar, ac = s['agent']
    d = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    held = s['key'][P['K']]['held']
    return int(bool(held) and (ar + d[0], ac + d[1]) == tuple(s['door']))

```

</details>

<details><summary>Run 4, r1c2</summary>

```python
# phi: phase
def f(s, P):
    k = s['key'][P['K']]
    E = s['enemy'][k['enemy']]
    if k['in_door']:
        return 3
    if k['held']:
        return 2
    if E['dead']:
        return 1
    return 0

# phi: rel_row_cap3
def f(s, P):
    k = s['key'][P['K']]
    E = s['enemy'][k['enemy']]
    if k['in_door']:
        t = s['agent']
    elif k['held']:
        t = s['door']
    elif E['dead']:
        t = k['at'] if k['at'] is not None else E['at']
    else:
        t = E['at']
    ar, ac = s['agent']
    return max(-3, min(3, t[0] - ar))

# phi: rel_col_cap3
def f(s, P):
    k = s['key'][P['K']]
    E = s['enemy'][k['enemy']]
    if k['in_door']:
        t = s['agent']
    elif k['held']:
        t = s['door']
    elif E['dead']:
        t = k['at'] if k['at'] is not None else E['at']
    else:
        t = E['at']
    ar, ac = s['agent']
    return max(-3, min(3, t[1] - ac))

# phi: faced
def f(s, P):
    k = s['key'][P['K']]
    E = s['enemy'][k['enemy']]
    if k['in_door']:
        t = s['agent']
    elif k['held']:
        t = s['door']
    elif E['dead']:
        t = k['at'] if k['at'] is not None else E['at']
    else:
        t = E['at']
    ar, ac = s['agent']
    fr, fc = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}[s['facing']]
    return (t[0] - ar, t[1] - ac) == (fr, fc)

# phi: hp
def f(s, P):
    return s['hp']

# phi: threat
def f(s, P):
    ar, ac = s['agent']
    DMG = {'dragon': 2, 'skeleton': 1, 'wraith': 3}
    total = 0
    for x in s['enemy'].values():
        if x['dead'] or not x['agitated'] or x['at'] is None:
            continue
        if abs(x['at'][0] - ar) + abs(x['at'][1] - ac) == 1:
            total += DMG.get(x['kind'], 1)
    return total

# phi: open4
def f(s, P):
    w = s['window']
    return (w[(-1, 0)], w[(1, 0)], w[(0, -1)], w[(0, 1)])

# phi: tgt_hp
def f(s, P):
    k = s['key'][P['K']]
    E = s['enemy'][k['enemy']]
    if E['dead']:
        return 0
    return min(E['hp'], 3)

# phi: tgt_agitated
def f(s, P):
    k = s['key'][P['K']]
    E = s['enemy'][k['enemy']]
    return int((not E['dead']) and E['agitated'])

# psi: toward
def g(s, P, a):
    if a['to'] is None:
        return 0
    k = s['key'][P['K']]
    E = s['enemy'][k['enemy']]
    if k['in_door']:
        t = s['agent']
    elif k['held']:
        t = s['door']
    elif E['dead']:
        t = k['at'] if k['at'] is not None else E['at']
    else:
        t = E['at']
    ar, ac = s['agent']
    dr_ = a['to'][0] - ar
    dc_ = a['to'][1] - ac
    nr, nc = a['to'] if s['window'][(dr_, dc_)] else (ar, ac)
    before = abs(t[0] - ar) + abs(t[1] - ac)
    after = abs(t[0] - nr) + abs(t[1] - nc)
    return int(after < before)

# psi: enters_threat
def g(s, P, a):
    if a['to'] is None:
        return 0
    ar, ac = s['agent']
    dr_ = a['to'][0] - ar
    dc_ = a['to'][1] - ac
    nr, nc = a['to'] if s['window'][(dr_, dc_)] else (ar, ac)
    for x in s['enemy'].values():
        if x['dead'] or not x['agitated'] or x['at'] is None:
            continue
        if abs(x['at'][0] - nr) + abs(x['at'][1] - nc) == 1:
            return 1
    return 0

```

</details>

## office: pickup

| Run | Candidate | States (unsafe) | new places: solved / unseen / wrong or slow | 6 items: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r1c2 | 312 (68) | 0.31 / 0.38 / 0.31 | 0.27 / 0.34 / 0.39 |
| 1 | r3c2 | 867 (89) | 0.19 / 0.65 / 0.16 | 0.16 / 0.69 / 0.15 |
| 2 | r3c3 | 142 (51) | 0.28 / 0.11 / 0.61 | 0.24 / 0.12 / 0.64 |
| 3 | r3c1 | 90 (39) | 0.32 / 0.07 / 0.61 | 0.43 / 0.06 / 0.51 |
| 4 | r3c1 | 179 (47) | 0.36 / 0.16 / 0.48 | 0.34 / 0.20 / 0.46 |

<details><summary>Run 0, r1c2</summary>

```python
# phi: offset_to_target_cap3
def f(s, P):
    ax, ay = s['agent']
    tg = s['item'].get(P['X'], [])
    if not tg:
        return 0, 0
    tx, ty = min(tg, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return max(-3, min(3, tx - ax)), max(-3, min(3, ty - ay))

# phi: walls_at_agent
def f(s, P):
    bl = s['blocked'].get((0, 0), [])
    return tuple(d in bl for d in ['up', 'down', 'left', 'right'])

# phi: held
def f(s, P):
    return P['X'] in s['with']

# psi: move_blocked_or_toward
def g(s, P, a):
    ax, ay = s['agent']
    mx, my = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}[a['name']]
    blocked = a['name'] in s['blocked'].get((0, 0), [])
    tg = s['item'].get(P['X'], [])
    if not tg:
        return blocked, False, False
    tx, ty = min(tg, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return blocked, mx * (tx - ax) > 0, my * (ty - ay) > 0

# psi: lands_on_target
def g(s, P, a):
    ax, ay = s['agent']
    mx, my = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}[a['name']]
    return (ax + mx, ay + my) in s['item'].get(P['X'], [])

```

</details>

<details><summary>Run 1, r3c2</summary>

```python
# phi: target_offset_exact
def f(s, P):
    ax, ay = s['agent']
    cells = [tuple(c) for c in s['item'][P['X']]]
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return (tx - ax, ty - ay)

# phi: blocked_here
def f(s, P):
    B = s['blocked'][(0, 0)]
    return tuple(d in B for d in ('up', 'down', 'left', 'right'))

# psi: progress
def g(s, P, a):
    ax, ay = s['agent']
    cells = [tuple(c) for c in s['item'][P['X']]]
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    dx, dy = tx - ax, ty - ay
    mx, my = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}[a['name']]
    return (mx * dx > 0, my * dy > 0)

# psi: blocked_move
def g(s, P, a):
    return a['name'] in s['blocked'][(0, 0)]

# psi: onto_target
def g(s, P, a):
    cells = [tuple(c) for c in s['item'][P['X']]]
    return tuple(a['to']) in cells

```

</details>

<details><summary>Run 2, r3c3</summary>

```python
# phi: sign_dx
def f(s, P):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    if not cells:
        return 0
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return (tx > ax) - (tx < ax)

# phi: sign_dy
def f(s, P):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    if not cells:
        return 0
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return (ty > ay) - (ty < ay)

# phi: wall_x_here
def f(s, P):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    if not cells:
        return 0
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    sx = (tx > ax) - (tx < ax)
    B = s['blocked']
    def bl(k):
        return B.get(k, B.get(str(k), []))
    return 1 if sx != 0 and ('right' if sx > 0 else 'left') in bl((0, 0)) else 0

# phi: wall_y_here
def f(s, P):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    if not cells:
        return 0
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    sy = (ty > ay) - (ty < ay)
    B = s['blocked']
    def bl(k):
        return B.get(k, B.get(str(k), []))
    return 1 if sy != 0 and ('up' if sy > 0 else 'down') in bl((0, 0)) else 0

# phi: wall_x_ahead
def f(s, P):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    if not cells:
        return 0
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    sx = (tx > ax) - (tx < ax)
    B = s['blocked']
    def bl(k):
        return B.get(k, B.get(str(k), []))
    if sx == 0:
        return 0
    return 1 if ('right' if sx > 0 else 'left') in bl((sx, 0)) else 0

# phi: wall_y_ahead
def f(s, P):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    if not cells:
        return 0
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    sy = (ty > ay) - (ty < ay)
    B = s['blocked']
    def bl(k):
        return B.get(k, B.get(str(k), []))
    if sy == 0:
        return 0
    return 1 if ('up' if sy > 0 else 'down') in bl((0, sy)) else 0

# phi: near_x
def f(s, P):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    if not cells:
        return 0
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return min(abs(tx - ax), 2)

# phi: near_y
def f(s, P):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    if not cells:
        return 0
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return min(abs(ty - ay), 2)

# psi: into_item
def g(s, P, a):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay)) if cells else (ax, ay)
    return 1 if tuple(a['to']) == (tx, ty) else 0

# psi: toward_item
def g(s, P, a):
    ax, ay = s['agent']
    cells = s['item'][P['X']]
    tx, ty = min(cells, key=lambda c: abs(c[0] - ax) + abs(c[1] - ay)) if cells else (ax, ay)
    dx, dy = tx - ax, ty - ay
    mv = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}[a['name']]
    dot = mv[0] * dx + mv[1] * dy
    return (dot > 0) - (dot < 0)

# psi: legal
def g(s, P, a):
    B = s['blocked']
    here = B.get((0, 0), B.get('(0, 0)', []))
    return 0 if a['name'] in here else 1

# psi: ahead_open
def g(s, P, a):
    mv = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}[a['name']]
    B = s['blocked']
    ahead = B.get(mv, B.get(str(mv), []))
    return 0 if a['name'] in ahead else 1

# psi: horizontal
def g(s, P, a):
    mv = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}[a['name']]
    return 1 if mv[0] != 0 else 0

```

</details>

<details><summary>Run 3, r3c1</summary>

```python
# phi: dir_walls_near
def f(s, P):
    ax, ay = s['agent']
    b = s['blocked']
    tx, ty = min(s['item'][P['X']], key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    sx = (tx > ax) - (tx < ax)
    sy = (ty > ay) - (ty < ay)
    wx = 'right' if sx > 0 else 'left'
    wy = 'up' if sy > 0 else 'down'
    rx = 3 if sx == 0 else (0 if wx in b.get((0, 0), []) else (1 if wx in b.get((sx, 0), []) else 2))
    ry = 3 if sy == 0 else (0 if wy in b.get((0, 0), []) else (1 if wy in b.get((0, sy), []) else 2))
    return (sx, sy, rx, ry, min(abs(tx - ax) + abs(ty - ay), 3))

# psi: progress
def g(s, P, a):
    ax, ay = s['agent']
    tx, ty = min(s['item'][P['X']], key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    sx = (tx > ax) - (tx < ax)
    sy = (ty > ay) - (ty < ay)
    mx = a['to'][0] - ax
    my = a['to'][1] - ay
    return sx * mx + sy * my

# psi: lands_on_item
def g(s, P, a):
    to = tuple(a['to'])
    return int(any(tuple(c) == to for c in s['item'][P['X']]))

# psi: move_blocked
def g(s, P, a):
    return int(a['name'] in s['blocked'].get((0, 0), []))

```

</details>

<details><summary>Run 4, r3c1</summary>

```python
# phi: capped_disp_walls
def f(s, P):
    ax, ay = s['agent']
    tx, ty = min(s['item'][P['X']], key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    dx, dy = tx - ax, ty - ay
    bl = s['blocked'].get((0, 0), [])
    cdx = max(-2, min(2, dx))
    cdy = max(-2, min(2, dy))
    return (cdx, cdy, 'up' in bl, 'down' in bl, 'left' in bl, 'right' in bl)

# psi: toward_blocked
def g(s, P, a):
    ax, ay = s['agent']
    tx, ty = min(s['item'][P['X']], key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    dx, dy = tx - ax, ty - ay
    mx, my = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}[a['name']]
    toward = mx * dx + my * dy > 0
    blocked = a['name'] in s['blocked'].get((0, 0), [])
    return (toward, blocked)

```

</details>

## office: deliver

| Run | Candidate | States (unsafe) | new places: solved / unseen / wrong or slow | 6 items: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r1c1 | 172 (31) | 0.19 / 0.74 / 0.07 | 0.39 / 0.50 / 0.11 |
| 1 | r1c0 | 109 (28) | 0.25 / 0.57 / 0.18 | 0.38 / 0.44 / 0.17 |
| 2 | r1c2 | 109 (28) | 0.25 / 0.57 / 0.18 | 0.38 / 0.44 / 0.17 |
| 3 | r3c3 | 191 (29) | 0.10 / 0.81 / 0.09 | 0.51 / 0.44 / 0.05 |
| 4 | r2c0 | 93 (29) | 0.14 / 0.53 / 0.33 | 0.47 / 0.34 / 0.19 |

<details><summary>Run 0, r1c1</summary>

```python
# phi: held
def f(s, P):
    return P['X'] in s['with']

# phi: cdx
def f(s, P):
    x, y = s['agent']
    if P['X'] in s['with']:
        tx, ty = s['office']
    else:
        c = s['item'].get(P['X'], [])
        tx, ty = min(c, key=lambda q: abs(q[0] - x) + abs(q[1] - y)) if c else (x, y)
    return max(-3, min(3, tx - x))

# phi: cdy
def f(s, P):
    x, y = s['agent']
    if P['X'] in s['with']:
        tx, ty = s['office']
    else:
        c = s['item'].get(P['X'], [])
        tx, ty = min(c, key=lambda q: abs(q[0] - x) + abs(q[1] - y)) if c else (x, y)
    return max(-3, min(3, ty - y))

# phi: wall_up
def f(s, P):
    return 'up' in s['blocked'].get((0, 0), [])

# phi: wall_down
def f(s, P):
    return 'down' in s['blocked'].get((0, 0), [])

# phi: wall_left
def f(s, P):
    return 'left' in s['blocked'].get((0, 0), [])

# phi: wall_right
def f(s, P):
    return 'right' in s['blocked'].get((0, 0), [])

# psi: toward
def g(s, P, a):
    x, y = s['agent']
    if P['X'] in s['with']:
        tx, ty = s['office']
    else:
        c = s['item'].get(P['X'], [])
        tx, ty = min(c, key=lambda q: abs(q[0] - x) + abs(q[1] - y)) if c else (x, y)
    nx, ny = a['to']
    return abs(tx - nx) + abs(ty - ny) < abs(tx - x) + abs(ty - y)

```

</details>

<details><summary>Run 1, r1c0</summary>

```python
# phi: held
def f(s, P):
    return P['X'] in s['with']

# phi: dx_clip2
def f(s, P):
    X = P['X']
    ax, ay = s['agent']
    if X in s['with']:
        tx, ty = s['office']
    else:
        tx, ty = min(s['item'][X], key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return max(-2, min(2, tx - ax))

# phi: dy_clip2
def f(s, P):
    X = P['X']
    ax, ay = s['agent']
    if X in s['with']:
        tx, ty = s['office']
    else:
        tx, ty = min(s['item'][X], key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    return max(-2, min(2, ty - ay))

# phi: walls_here
def f(s, P):
    bl = s['blocked'].get((0, 0), [])
    return tuple(d in bl for d in ['up', 'down', 'left', 'right'])

# psi: blocked_move
def g(s, P, a):
    return a['name'] in s['blocked'].get((0, 0), [])

# psi: toward_x
def g(s, P, a):
    X = P['X']
    ax, ay = s['agent']
    if X in s['with']:
        tx, ty = s['office']
    else:
        tx, ty = min(s['item'][X], key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    vx = {'up': 0, 'down': 0, 'left': -1, 'right': 1}[a['name']]
    return vx * (tx - ax) > 0

# psi: toward_y
def g(s, P, a):
    X = P['X']
    ax, ay = s['agent']
    if X in s['with']:
        tx, ty = s['office']
    else:
        tx, ty = min(s['item'][X], key=lambda c: abs(c[0] - ax) + abs(c[1] - ay))
    vy = {'up': 1, 'down': -1, 'left': 0, 'right': 0}[a['name']]
    return vy * (ty - ay) > 0

```

</details>

<details><summary>Run 2, r1c2</summary>

```python
# phi: dx_capped
def f(s, P):
    ox, oy = s['office']
    ax, ay = s['agent']
    return max(-2, min(2, ox - ax))

# phi: dy_capped
def f(s, P):
    ox, oy = s['office']
    ax, ay = s['agent']
    return max(-2, min(2, oy - ay))

# phi: walls_here
def f(s, P):
    b = s['blocked'].get((0, 0), [])
    return tuple(d in b for d in ['up', 'down', 'left', 'right'])

# psi: enter
def g(s, P, a):
    return int(tuple(a['to']) == tuple(s['office']))

```

</details>

<details><summary>Run 3, r3c3</summary>

```python
# phi: held
def f(s, P):
    return 1 if P['X'] in s['with'] else 0

# phi: sign_x
def f(s, P):
    dx = s['office'][0] - s['agent'][0]
    return (dx > 0) - (dx < 0)

# phi: sign_y
def f(s, P):
    dy = s['office'][1] - s['agent'][1]
    return (dy > 0) - (dy < 0)

# phi: dist_x
def f(s, P):
    return min(abs(s['office'][0] - s['agent'][0]), 3)

# phi: dist_y
def f(s, P):
    return min(abs(s['office'][1] - s['agent'][1]), 3)

# phi: walls_toward_x
def f(s, P):
    dx = s['office'][0] - s['agent'][0]
    if dx == 0:
        return 0
    d = 'right' if dx > 0 else 'left'
    return 1 if d in s['blocked'].get((0, 0), []) else 0

# phi: walls_toward_y
def f(s, P):
    dy = s['office'][1] - s['agent'][1]
    if dy == 0:
        return 0
    d = 'up' if dy > 0 else 'down'
    return 1 if d in s['blocked'].get((0, 0), []) else 0

# phi: ahead_x
def f(s, P):
    dx = s['office'][0] - s['agent'][0]
    if dx == 0:
        return 0
    sx = 1 if dx > 0 else -1
    d = 'right' if dx > 0 else 'left'
    return 1 if d in s['blocked'].get((sx, 0), []) else 0

# phi: ahead_y
def f(s, P):
    dy = s['office'][1] - s['agent'][1]
    if dy == 0:
        return 0
    sy = 1 if dy > 0 else -1
    d = 'up' if dy > 0 else 'down'
    return 1 if d in s['blocked'].get((0, sy), []) else 0

# phi: walls_here
def f(s, P):
    return len(s['blocked'].get((0, 0), []))

# psi: progress
def g(s, P, a):
    ox, oy = s['office']
    ax, ay = s['agent']
    tx, ty = a['to']
    before = abs(ox - ax) + abs(oy - ay)
    after = abs(ox - tx) + abs(oy - ty)
    return 1 if after < before else 0

# psi: blocked
def g(s, P, a):
    return 1 if a['name'] in s['blocked'].get((0, 0), []) else 0

# psi: arrives
def g(s, P, a):
    return 1 if tuple(a['to']) == tuple(s['office']) else 0

```

</details>

<details><summary>Run 4, r2c0</summary>

```python
# phi: dx_sign
def f(s, P):
    ax, ay = s['agent']
    ox, oy = s['office']
    return (ox > ax) - (ox < ax)

# phi: dy_sign
def f(s, P):
    ax, ay = s['agent']
    ox, oy = s['office']
    return (oy > ay) - (oy < ay)

# phi: dist_x
def f(s, P):
    ax, ay = s['agent']
    ox, oy = s['office']
    return min(abs(ox - ax), 2)

# phi: dist_y
def f(s, P):
    ax, ay = s['agent']
    ox, oy = s['office']
    return min(abs(oy - ay), 2)

# phi: x_status
def f(s, P):
    ax, ay = s['agent']
    ox, oy = s['office']
    sx = (ox > ax) - (ox < ax)
    if sx == 0:
        return 0
    d = 'right' if sx > 0 else 'left'
    return 2 if d in s['blocked'].get((0, 0), []) else 1

# phi: y_status
def f(s, P):
    ax, ay = s['agent']
    ox, oy = s['office']
    sy = (oy > ay) - (oy < ay)
    if sy == 0:
        return 0
    d = 'up' if sy > 0 else 'down'
    return 2 if d in s['blocked'].get((0, 0), []) else 1

# phi: x_next_blocked
def f(s, P):
    ax, ay = s['agent']
    ox, oy = s['office']
    sx = (ox > ax) - (ox < ax)
    if sx == 0:
        return 0
    d = 'right' if sx > 0 else 'left'
    return 1 if d in s['blocked'].get((sx, 0), []) else 0

# phi: y_next_blocked
def f(s, P):
    ax, ay = s['agent']
    ox, oy = s['office']
    sy = (oy > ay) - (oy < ay)
    if sy == 0:
        return 0
    d = 'up' if sy > 0 else 'down'
    return 1 if d in s['blocked'].get((0, sy), []) else 0

# psi: enters_office
def g(s, P, a):
    return 1 if tuple(a['to']) == tuple(s['office']) else 0

# psi: bumps_wall
def g(s, P, a):
    return 1 if a['name'] in s['blocked'].get((0, 0), []) else 0

# psi: moves_toward
def g(s, P, a):
    ax, ay = s['agent']
    ox, oy = s['office']
    mx = {'right': 1, 'left': -1}.get(a['name'], 0)
    my = {'up': 1, 'down': -1}.get(a['name'], 0)
    v = mx * (ox - ax) + my * (oy - ay)
    return (v > 0) - (v < 0)

# psi: moves_along_x
def g(s, P, a):
    return 1 if a['name'] in ('left', 'right') else 0

```

</details>

## craftworld: pick

| Run | Candidate | States (unsafe) | 8x8: solved / unseen / wrong or slow | 10x10: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r3c0 | 117 (8) | 0.62 / 0.29 / 0.09 | 0.67 / 0.26 / 0.08 |
| 1 | r2c0 | 566 (2) | 0.07 / 0.91 / 0.02 | 0.07 / 0.93 / 0.00 |
| 2 | r3c0 | 423 (2) | 0.15 / 0.83 / 0.02 | 0.11 / 0.89 / 0.00 |
| 3 | r2c0 | 331 (15) | 0.19 / 0.77 / 0.03 | 0.13 / 0.87 / 0.00 |
| 4 | r2c0 | 317 (3) | 0.37 / 0.60 / 0.03 | 0.34 / 0.61 / 0.05 |

<details><summary>Run 0, r3c0</summary>

```python
# phi: hold
def f(s, P):
    x = s['holding']
    if x is None:
        return 0
    return 1 if x == P['P'] else 2

# phi: sign_r
def f(s, P):
    h = s['object'][P['P']]['at'] or s['agent']
    dr = h[0] - s['agent'][0]
    return (dr > 0) - (dr < 0)

# phi: sign_c
def f(s, P):
    h = s['object'][P['P']]['at'] or s['agent']
    dc = h[1] - s['agent'][1]
    return (dc > 0) - (dc < 0)

# phi: axis
def f(s, P):
    h = s['object'][P['P']]['at'] or s['agent']
    dr = abs(h[0] - s['agent'][0])
    dc = abs(h[1] - s['agent'][1])
    return (dr > dc) - (dr < dc)

# phi: near
def f(s, P):
    h = s['object'][P['P']]['at'] or s['agent']
    d = abs(h[0] - s['agent'][0]) + abs(h[1] - s['agent'][1])
    return min(d, 3)

# phi: row_open
def f(s, P):
    h = s['object'][P['P']]['at'] or s['agent']
    sr = (h[0] > s['agent'][0]) - (h[0] < s['agent'][0])
    return 1 if sr == 0 else int(s['window'].get((sr, 0), False))

# phi: col_open
def f(s, P):
    h = s['object'][P['P']]['at'] or s['agent']
    sc = (h[1] > s['agent'][1]) - (h[1] < s['agent'][1])
    return 1 if sc == 0 else int(s['window'].get((0, sc), False))

# psi: toward
def g(s, P, a):
    if a['to'] is None:
        return 0
    h = s['object'][P['P']]['at'] or s['agent']
    ar, ac = s['agent']
    tr, tc = a['to']
    old = abs(h[0] - ar) + abs(h[1] - ac)
    new = abs(h[0] - tr) + abs(h[1] - tc)
    return int(new < old)

# psi: free
def g(s, P, a):
    if a['to'] is None:
        return 0
    ar, ac = s['agent']
    tr, tc = a['to']
    return int(s['window'].get((tr - ar, tc - ac), False))

# psi: lands
def g(s, P, a):
    if a['to'] is None:
        return 0
    h = s['object'][P['P']]['at'] or s['agent']
    return int(tuple(a['to']) == tuple(h))

```

</details>

<details><summary>Run 1, r2c0</summary>

```python
# phi: status
def f(s, P):
    h = s['holding']
    if h == P['P']:
        return 0
    if h is None:
        return 1
    return 2

# phi: hammer_dir
def f(s, P):
    hp = s['object'][P['P']]['at']
    if hp is None:
        return (0, 0)
    dr = hp[0] - s['agent'][0]
    dc = hp[1] - s['agent'][1]
    return (max(-3, min(3, dr)), max(-3, min(3, dc)))

# phi: free_here
def f(s, P):
    h = s['holding']
    return not any(o != h and d['at'] == s['agent'] for o, d in s['object'].items())

# phi: nbr_enter
def f(s, P):
    return tuple(s['window'][(d1, d2)] for d1, d2 in [(-1, 0), (1, 0), (0, -1), (0, 1)])

# psi: toward_onto
def g(s, P, a):
    if a['to'] is None:
        return (False, False)
    hp = s['object'][P['P']]['at']
    if hp is None:
        return (False, False)
    r, c = s['agent']
    nr, nc = a['to']
    d0 = abs(hp[0] - r) + abs(hp[1] - c)
    d1 = abs(hp[0] - nr) + abs(hp[1] - nc)
    return (d1 < d0, (nr, nc) == tuple(hp))

```

</details>

<details><summary>Run 2, r3c0</summary>

```python
# phi: hand_free
def f(s, P):
    return s['holding'] is None

# phi: occupied_here
def f(s, P):
    a = s['agent']
    return any(o != s['holding'] and s['object'][o]['at'] == a for o in s['object'])

# phi: dr_cap
def f(s, P):
    h = s['object'][P['P']]['at']
    return max(-2, min(2, h[0] - s['agent'][0]))

# phi: dc_cap
def f(s, P):
    h = s['object'][P['P']]['at']
    return max(-2, min(2, h[1] - s['agent'][1]))

# phi: open4
def f(s, P):
    return tuple(s['window'].get((d1, d2), False) for (d1, d2) in ((-1, 0), (1, 0), (0, -1), (0, 1)))

# psi: closer
def g(s, P, a):
    if a['to'] is None:
        return False
    h = s['object'][P['P']]['at']
    p = s['agent']
    q = a['to']
    return abs(h[0] - q[0]) + abs(h[1] - q[1]) < abs(h[0] - p[0]) + abs(h[1] - p[1])

# psi: onto_hammer
def g(s, P, a):
    return a['to'] is not None and tuple(a['to']) == tuple(s['object'][P['P']]['at'])

# psi: passable
def g(s, P, a):
    if a['to'] is None:
        return False
    p = s['agent']
    return s['window'].get((a['to'][0] - p[0], a['to'][1] - p[1]), False)

# psi: drop_clear
def g(s, P, a):
    if a['name'] != 'drop':
        return False
    p = s['agent']
    return not any(o != s['holding'] and s['object'][o]['at'] == p for o in s['object'])

```

</details>

<details><summary>Run 3, r2c0</summary>

```python
# phi: offset_cap2
def f(s, P):
    t = s['object'][P['P']]['at']
    a = s['agent']
    return (max(-2, min(2, t[0] - a[0])), max(-2, min(2, t[1] - a[1])))

# phi: hand_class
def f(s, P):
    h = s['holding']
    if h is None:
        return 0
    k = s['object'][h]['kind']
    if k == 'sticks':
        return 1
    if k == 'axe':
        return 2
    return 3

# phi: neighbors4_open
def f(s, P):
    w = s['window']
    return (w.get((-1, 0), False), w.get((1, 0), False), w.get((0, -1), False), w.get((0, 1), False))

# psi: pickup_on_target
def g(s, P, a):
    t = s['object'][P['P']]['at']
    p = s['agent']
    if a['name'] == 'pickup' and t[0] == p[0] and t[1] == p[1]:
        return 1
    return 0

# psi: move_closer
def g(s, P, a):
    d = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if d is None:
        return 0
    t = s['object'][P['P']]['at']
    p = s['agent']
    dr = t[0] - p[0]
    dc = t[1] - p[1]
    return 1 if abs(dr - d[0]) + abs(dc - d[1]) < abs(dr) + abs(dc) else 0

# psi: move_arrives
def g(s, P, a):
    d = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if d is None:
        return 0
    t = s['object'][P['P']]['at']
    p = s['agent']
    dr = t[0] - p[0]
    dc = t[1] - p[1]
    return 1 if (dr == d[0] and dc == d[1]) else 0

# psi: move_enterable
def g(s, P, a):
    d = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if d is None:
        return 0
    return 1 if s['window'].get(d, False) else 0

```

</details>

<details><summary>Run 4, r2c0</summary>

```python
# phi: hand_empty
def f(s, P):
    return s['holding'] is None

# phi: on_target
def f(s, P):
    return tuple(s['agent']) == tuple(s['object'][P['P']]['at'])

# phi: here_free
def f(s, P):
    me = tuple(s['agent'])
    for k, o in s['object'].items():
        if k != s['holding'] and o['at'] is not None and tuple(o['at']) == me:
            return False
    return True

# phi: sdr
def f(s, P):
    d = s['object'][P['P']]['at'][0] - s['agent'][0]
    return (d > 0) - (d < 0)

# phi: sdc
def f(s, P):
    d = s['object'][P['P']]['at'][1] - s['agent'][1]
    return (d > 0) - (d < 0)

# phi: dist_r
def f(s, P):
    d = s['object'][P['P']]['at'][0] - s['agent'][0]
    return min(abs(d), 2)

# phi: dist_c
def f(s, P):
    d = s['object'][P['P']]['at'][1] - s['agent'][1]
    return min(abs(d), 2)

# phi: open_r
def f(s, P):
    d = s['object'][P['P']]['at'][0] - s['agent'][0]
    if d == 0:
        return True
    return s['window'].get((1 if d > 0 else -1, 0), False)

# phi: open_c
def f(s, P):
    d = s['object'][P['P']]['at'][1] - s['agent'][1]
    if d == 0:
        return True
    return s['window'].get((0, 1 if d > 0 else -1), False)

# phi: rock_box
def f(s, P):
    tr, tc = s['object'][P['P']]['at']
    ar, ac = s['agent']
    n = 0
    for o in s['object'].values():
        if o['kind'] == 'rock' and o['at'] is not None:
            r, c = o['at']
            if min(ar, tr) <= r <= max(ar, tr) and min(ac, tc) <= c <= max(ac, tc):
                n += 1
    return min(n, 1)

# phi: tree_box
def f(s, P):
    tr, tc = s['object'][P['P']]['at']
    ar, ac = s['agent']
    n = 0
    for o in s['object'].values():
        if o['kind'] == 'tree' and o['at'] is not None:
            r, c = o['at']
            if min(ar, tr) <= r <= max(ar, tr) and min(ac, tc) <= c <= max(ac, tc):
                n += 1
    return min(n, 1)

# psi: toward
def g(s, P, a):
    if a['to'] is None:
        return 0
    tr, tc = s['object'][P['P']]['at']
    ar, ac = s['agent']
    nr, nc = a['to']
    return 1 if abs(tr - nr) + abs(tc - nc) < abs(tr - ar) + abs(tc - ac) else 0

# psi: open
def g(s, P, a):
    if a['to'] is None:
        return 0
    ar, ac = s['agent']
    nr, nc = a['to']
    return 1 if s['window'].get((nr - ar, nc - ac), False) else 0

# psi: lands_on
def g(s, P, a):
    if a['to'] is None:
        return 0
    tr, tc = s['object'][P['P']]['at']
    return 1 if tuple(a['to']) == (tr, tc) else 0

```

</details>

## craftworld: go_to

| Run | Candidate | States (unsafe) | 8x8: solved / unseen / wrong or slow | 10x10: solved / unseen / wrong or slow |
|---|---|---|---|---|
| 0 | r2c1 | 156 (0) | 0.66 / 0.34 / 0.00 | 0.64 / 0.34 / 0.03 |
| 1 | r2c2 | 61 (0) | 0.77 / 0.23 / 0.00 | 0.71 / 0.24 / 0.05 |
| 2 | r2c1 | 61 (0) | 0.77 / 0.23 / 0.00 | 0.71 / 0.24 / 0.05 |
| 3 | r3c2 | 76 (0) | 0.78 / 0.22 / 0.00 | 0.81 / 0.19 / 0.00 |
| 4 | r3c0 | 84 (0) | 0.73 / 0.26 / 0.01 | 0.64 / 0.27 / 0.09 |

<details><summary>Run 0, r2c1</summary>

```python
# phi: holding_hammer
def f(s, P):
    h = s['holding']
    return h is not None and s['object'][h]['kind'] == 'hammer'

# phi: dr_cap2
def f(s, P):
    t = s['object'][P['P']]['at']
    return max(-2, min(2, t[0] - s['agent'][0]))

# phi: dc_cap2
def f(s, P):
    t = s['object'][P['P']]['at']
    return max(-2, min(2, t[1] - s['agent'][1]))

# phi: quad_window3x3
def f(s, P):
    t = s['object'][P['P']]['at']
    a = s['agent']
    sr = (t[0] > a[0]) - (t[0] < a[0])
    sc = (t[1] > a[1]) - (t[1] < a[1])
    w = s['window']
    return tuple(w.get((sr * i, sc * j), False) for i in (0, 1, 2) for j in (0, 1, 2))

# psi: dist_delta
def g(s, P, a):
    if a['to'] is None:
        return 0
    t = s['object'][P['P']]['at']
    ar, ac = s['agent']
    tr, tc = a['to']
    return (abs(tr - t[0]) + abs(tc - t[1])) - (abs(ar - t[0]) + abs(ac - t[1]))

# psi: enter_ok
def g(s, P, a):
    if a['to'] is None:
        return 0
    ar, ac = s['agent']
    return s['window'].get((a['to'][0] - ar, a['to'][1] - ac), False)

```

</details>

<details><summary>Run 1, r2c2</summary>

```python
# phi: clamp_dr
def f(s, P):
    t = tuple(s['object'][P['P']]['at'])
    ag = tuple(s['agent'])
    return max(-2, min(2, t[0] - ag[0]))

# phi: clamp_dc
def f(s, P):
    t = tuple(s['object'][P['P']]['at'])
    ag = tuple(s['agent'])
    return max(-2, min(2, t[1] - ag[1]))

# phi: holds_hammer
def f(s, P):
    h = s['holding']
    return h is not None and s['object'][h]['kind'] == 'hammer'

# phi: win_toward_r
def f(s, P):
    t = tuple(s['object'][P['P']]['at'])
    ag = tuple(s['agent'])
    sr = (t[0] > ag[0]) - (t[0] < ag[0])
    if sr == 0:
        return 2
    return s['window'][(sr, 0)]

# phi: win_toward_c
def f(s, P):
    t = tuple(s['object'][P['P']]['at'])
    ag = tuple(s['agent'])
    sc = (t[1] > ag[1]) - (t[1] < ag[1])
    if sc == 0:
        return 2
    return s['window'][(0, sc)]

# phi: win_diag
def f(s, P):
    t = tuple(s['object'][P['P']]['at'])
    ag = tuple(s['agent'])
    sr = (t[0] > ag[0]) - (t[0] < ag[0])
    sc = (t[1] > ag[1]) - (t[1] < ag[1])
    if sr == 0 or sc == 0:
        return 2
    return s['window'][(sr, sc)]

# psi: enters_target
def g(s, P, a):
    d = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if d is None:
        return 0
    t = tuple(s['object'][P['P']]['at'])
    ag = tuple(s['agent'])
    return 1 if (ag[0] + d[0], ag[1] + d[1]) == t else 0

# psi: progress
def g(s, P, a):
    d = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if d is None:
        return 0
    t = tuple(s['object'][P['P']]['at'])
    ag = tuple(s['agent'])
    before = abs(t[0] - ag[0]) + abs(t[1] - ag[1])
    after = abs(t[0] - ag[0] - d[0]) + abs(t[1] - ag[1] - d[1])
    return 1 if after < before else 0

# psi: enterable
def g(s, P, a):
    d = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if d is None:
        return 2
    return s['window'][d]

```

</details>

<details><summary>Run 2, r2c1</summary>

```python
# phi: holding_hammer
def f(s, P):
    h = s["holding"]
    return int(h is not None and s["object"][h]["kind"] == "hammer")

# phi: row_sign
def f(s, P):
    d = s["object"][P["P"]]["at"][0] - s["agent"][0]
    return (d > 0) - (d < 0)

# phi: col_sign
def f(s, P):
    d = s["object"][P["P"]]["at"][1] - s["agent"][1]
    return (d > 0) - (d < 0)

# phi: row_gap_cap
def f(s, P):
    d = s["object"][P["P"]]["at"][0] - s["agent"][0]
    return min(abs(d), 2)

# phi: col_gap_cap
def f(s, P):
    d = s["object"][P["P"]]["at"][1] - s["agent"][1]
    return min(abs(d), 2)

# phi: free_row_step
def f(s, P):
    d = s["object"][P["P"]]["at"][0] - s["agent"][0]
    sr = (d > 0) - (d < 0)
    return int(s["window"][(sr, 0)]) if sr != 0 else 1

# phi: free_col_step
def f(s, P):
    d = s["object"][P["P"]]["at"][1] - s["agent"][1]
    sc = (d > 0) - (d < 0)
    return int(s["window"][(0, sc)]) if sc != 0 else 1

# phi: free_diag
def f(s, P):
    t = s["object"][P["P"]]["at"]
    sr = (t[0] > s["agent"][0]) - (t[0] < s["agent"][0])
    sc = (t[1] > s["agent"][1]) - (t[1] < s["agent"][1])
    return int(s["window"][(sr, sc)]) if sr != 0 and sc != 0 else 1

# psi: is_move
def g(s, P, a):
    return int(a["name"] in ("north", "south", "west", "east"))

# psi: reduces_row_gap
def g(s, P, a):
    t = s["object"][P["P"]]["at"]
    d = t[0] - s["agent"][0]
    sr = (d > 0) - (d < 0)
    st = 1 if a["name"] == "south" else -1 if a["name"] == "north" else 0
    return int(st != 0 and st == sr)

# psi: reduces_col_gap
def g(s, P, a):
    t = s["object"][P["P"]]["at"]
    d = t[1] - s["agent"][1]
    sc = (d > 0) - (d < 0)
    sx = 1 if a["name"] == "east" else -1 if a["name"] == "west" else 0
    return int(sx != 0 and sx == sc)

# psi: free
def g(s, P, a):
    if a["name"] not in ("north", "south", "west", "east"):
        return 1
    to = a["to"]
    ag = s["agent"]
    return int(s["window"][(to[0] - ag[0], to[1] - ag[1])])

# psi: onto_P
def g(s, P, a):
    return int(a["to"] is not None and tuple(a["to"]) == tuple(s["object"][P["P"]]["at"]))

# psi: away
def g(s, P, a):
    t = s["object"][P["P"]]["at"]
    ag = s["agent"]
    dr = t[0] - ag[0]
    dc = t[1] - ag[1]
    sr = (dr > 0) - (dr < 0)
    sc = (dc > 0) - (dc < 0)
    st = 1 if a["name"] == "south" else -1 if a["name"] == "north" else 0
    sx = 1 if a["name"] == "east" else -1 if a["name"] == "west" else 0
    return int((st != 0 and st == -sr) or (sx != 0 and sx == -sc))

```

</details>

<details><summary>Run 3, r3c2</summary>

```python
# phi: dsign
def f(s, P):
    gc = s['object'][P['P']]['at']
    if gc is None:
        return (0, 0)
    r, c = s['agent']
    dr = gc[0] - r
    dc = gc[1] - c
    return ((dr > 0) - (dr < 0), (dc > 0) - (dc < 0))

# phi: dcap
def f(s, P):
    gc = s['object'][P['P']]['at']
    if gc is None:
        return (0, 0)
    r, c = s['agent']
    return (min(abs(gc[0] - r), 2), min(abs(gc[1] - c), 2))

# phi: box_trees
def f(s, P):
    gc = s['object'][P['P']]['at']
    if gc is None:
        return 0
    r, c = s['agent']
    n = 0
    for o in s['object'].values():
        if o['kind'] == 'tree' and not o['used'] and o['at'] is not None:
            tr, tc = o['at']
            if min(r, gc[0]) <= tr <= max(r, gc[0]) and min(c, gc[1]) <= tc <= max(c, gc[1]):
                n += 1
    return min(n, 2)

# phi: closer_dirs
def f(s, P):
    gc = s['object'][P['P']]['at']
    if gc is None:
        return (0, 0, 0, 0)
    r, c = s['agent']
    dr = gc[0] - r
    dc = gc[1] - c
    w = s['window']
    out = []
    for d in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if d[0] * dr + d[1] * dc > 0:
            out.append(1 if w.get(d, False) else 2)
        else:
            out.append(0)
    return tuple(out)

# psi: closer
def g(s, P, a):
    if a['name'] not in ('north', 'south', 'west', 'east'):
        return (2,)
    r, c = s['agent']
    gc = s['object'][P['P']]['at']
    tr, tc = a['to']
    return (int(abs(gc[0] - tr) + abs(gc[1] - tc) < abs(gc[0] - r) + abs(gc[1] - c)),)

```

</details>

<details><summary>Run 4, r3c0</summary>

```python
# phi: hold_hammer
def f(s, P):
    h = s['holding']
    return h is not None and s['object'][h]['kind'] == 'hammer'

# phi: capped_dr
def f(s, P):
    a = s['agent']
    t = s['object'][P['P']]['at']
    return max(-2, min(2, t[0] - a[0]))

# phi: capped_dc
def f(s, P):
    a = s['agent']
    t = s['object'][P['P']]['at']
    return max(-2, min(2, t[1] - a[1]))

# phi: vert_L_clear
def f(s, P):
    a = s['agent']
    t = s['object'][P['P']]['at']
    dr = t[0] - a[0]
    dc = t[1] - a[1]
    w = s['window']
    sr = (dr > 0) - (dr < 0)
    sc = (dc > 0) - (dc < 0)
    vleg = [(sr * k, 0) for k in (1, 2) if k <= abs(dr)]
    hleg = [(dr, sc * k) for k in (1, 2) if k <= abs(dc)]
    return all(w.get(c, False) for c in vleg + hleg)

# phi: horiz_L_clear
def f(s, P):
    a = s['agent']
    t = s['object'][P['P']]['at']
    dr = t[0] - a[0]
    dc = t[1] - a[1]
    w = s['window']
    sr = (dr > 0) - (dr < 0)
    sc = (dc > 0) - (dc < 0)
    hleg = [(0, sc * k) for k in (1, 2) if k <= abs(dc)]
    vleg = [(sr * k, dc) for k in (1, 2) if k <= abs(dr)]
    return all(w.get(c, False) for c in hleg + vleg)

# phi: toward_v_clear
def f(s, P):
    a = s['agent']
    t = s['object'][P['P']]['at']
    sr = (t[0] - a[0] > 0) - (t[0] - a[0] < 0)
    if sr == 0:
        return True
    return s['window'].get((sr, 0), False)

# phi: toward_h_clear
def f(s, P):
    a = s['agent']
    t = s['object'][P['P']]['at']
    sc = (t[1] - a[1] > 0) - (t[1] - a[1] < 0)
    if sc == 0:
        return True
    return s['window'].get((0, sc), False)

# psi: toward
def g(s, P, a):
    m = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if m is None:
        return False
    ag = s['agent']
    t = s['object'][P['P']]['at']
    d0 = abs(t[0] - ag[0]) + abs(t[1] - ag[1])
    d1 = abs(t[0] - ag[0] - m[0]) + abs(t[1] - ag[1] - m[1])
    return d1 < d0

# psi: on_clear_L
def g(s, P, a):
    m = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if m is None:
        return False
    ag = s['agent']
    t = s['object'][P['P']]['at']
    dr = t[0] - ag[0]
    dc = t[1] - ag[1]
    sr = (dr > 0) - (dr < 0)
    sc = (dc > 0) - (dc < 0)
    w = s['window']
    vleg = [(sr * k, 0) for k in (1, 2) if k <= abs(dr)] + [(dr, sc * k) for k in (1, 2) if k <= abs(dc)]
    hleg = [(0, sc * k) for k in (1, 2) if k <= abs(dc)] + [(sr * k, dc) for k in (1, 2) if k <= abs(dr)]
    if dr != 0 and m == (sr, 0) and all(w.get(c, False) for c in vleg):
        return True
    if dc != 0 and m == (0, sc) and all(w.get(c, False) for c in hleg):
        return True
    return False

# psi: dest_ok
def g(s, P, a):
    m = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}.get(a['name'])
    if m is None:
        return False
    return s['window'].get(m, False)

```

</details>
