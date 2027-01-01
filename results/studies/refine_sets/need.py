"""For vary.py's training problems: transitions that stay unexplained when every other candidate
predicate is kept and only one is left out. 0 means that the others give it away, so that no test on
these problems has to find it.    python need.py OPERATOR PREDICATE PAIRS DOORS DRAW"""
import sys

from vary import gd, gm, ab, instances

op, out, pairs, doors, draw = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
t = gm.lifted_table(gm.Train(gd.Env(gd.DUNGEON, op, instances(op, pairs, doors, draw))))
psi = list(gm.LIFTED)
phi = [c.name for c in t.cols if c.kind == "state"]
assert out in phi
n = len(t.rows)
every = ab.n_conflicting(t.rows, phi, psi)
left = ab.n_conflicting(t.rows, [p for p in phi if p != out], psi)
print(op, out, f"pairs {pairs} doors {doors} draw {draw}", "rows", n, "all kept:", every, "without it:", left,
      flush=True)
