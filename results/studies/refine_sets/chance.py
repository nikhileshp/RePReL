"""How often random placements of two enemies in the small room contain what shows that the other
enemy's cell matters: two problems with the same types and the same cell of E, and another cell of
Q. Checked against need.py."""
import numpy as np

from reprel.domains import dungeon as du
from reprel.rddl.grid_domains import where

KINDS = [(1, 1, 0), (0, 1, 1), (1, 0, 1)]
DOM = {k: du.DungeonDomain(layout="small", dragons=k[0], skeletons=k[1], wraiths=k[2])
       for k in KINDS}


def cells(k: tuple, seed: int) -> tuple:
    at = where(DOM[k].reset(np.random.default_rng(seed)))
    return tuple(at[e] for e in DOM[k].enemies)


def shows(seeds: list[int]) -> bool:
    for k in KINDS:
        x = {cells(k, s) for s in seeds}
        if any(a != b and (a[0] == b[0] or a[1] == b[1]) for a in x for b in x):
            return True
    return False


def draw(d: int, n: int) -> list[int]:
    return [s if d == 0 and s < 1 else 700_000 + 1000 * d + s for s in range(n)]


print("floor cells", len(DOM[KINDS[0]].floor))
for d, n in [(0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (0, 4), (1, 4), (0, 8)]:
    print("as in need.py: draw", d, "pairs", n, shows(draw(d, n)))
for n in (1, 2, 3, 4, 5, 6, 8, 10):
    print(n, "placements per pair of types,", 9 + 6 * n, "problems:",
          np.mean([shows([800_000 + 100 * d + s for s in range(n)]) for d in range(400)]))
