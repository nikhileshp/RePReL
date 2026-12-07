"""Office 1g diagnosis (README 3e results): why at(X,Location) is never added.

Reads the stored round-1 trajectories of 1g seed 3000 (no run). For pickup and deliver: the
values of at(X,Location) and the distinct other-item parts (hidden) with each; reward pairs
that differ only in at(X,Location) among the in-scope predicates, split by equal or different
other-item part; the same with the other items static positions (at(Q,...)) ignored.
Run from the repository root:
    PYTHONHASHSEED=0 uv run python results/dynabs/exp1/office/diagnosis.py
"""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "scripts")
from dynabs_exp1_coverage import _table
L = Path("results/dynabs/exp1/office/raw/1g_office_3000")
for op in ("pickup", "deliver"):
    t, a = _table(L / f"round_1_{op}"); values = list(t.values)
    cols = list(t.columns); s = a["scope"]
    print(op, cols, int(s.sum()), "rows in scope")
    j = cols.index("at(X,Location)")
    vals = defaultdict(set)
    buckets = defaultdict(set)
    for now, act, h, r in zip(a["now"][s], a["action"][s], a["hidden"][s], a["reward"][s]):
        v = values[int(now)]
        vals[v[j]].add(int(h))
        rest = tuple(x for i, x in enumerate(v) if i != j)
        buckets[(rest, int(act))].add((v[j], int(h), round(float(r), 2)))
    print("  at(X) values -> distinct hidden parts:", {k: len(h) for k, h in vals.items()})
    same_h = diff_h = 0
    for rows in buckets.values():
        rows = list(rows)
        for x in range(len(rows)):
            for y in range(x + 1, len(rows)):
                if rows[x][0] != rows[y][0] and rows[x][2] != rows[y][2]:
                    if rows[x][1] == rows[y][1]: same_h += 1
                    else: diff_h += 1
    print("  reward pairs differing only in at(X): same hidden", same_h, "different hidden", diff_h)
    hv = t.hidden_values
    inv = {i: k for k, i in hv.items()}
    print("  example hidden parts:", [inv[i] for i in list(vals[next(iter(vals))])[:2]])

print("--- hidden part without the other items' static positions")
t, a = _table(L / "round_1_pickup"); values = list(t.values); cols = list(t.columns); s = a["scope"]
inv = {i: k for k, i in t.hidden_values.items()}
def dyn(h):
    return tuple(tuple(x for x in part if not x.startswith("at(Q")) for part in sorted(inv[h], key=lambda p: [x for x in p if x.startswith("at(Q")]))
def dynset(h):
    return frozenset(x for part in inv[h] for x in part if not x.startswith("at(Q"))
j = cols.index("at(X,Location)")
buckets = defaultdict(set)
for now, act, h, r in zip(a["now"][s], a["action"][s], a["hidden"][s], a["reward"][s]):
    v = values[int(now)]
    buckets[(tuple(x for i, x in enumerate(v) if i != j), int(act))].add((v[j], dynset(int(h)), round(float(r), 2)))
same = 0
for rows in buckets.values():
    rows = list(rows)
    for x in range(len(rows)):
        for y in range(x + 1, len(rows)):
            if rows[x][0] != rows[y][0] and rows[x][2] != rows[y][2] and rows[x][1] == rows[y][1]:
                same += 1
print("reward pairs differing only in at(X), equal non-static other-item part (count of with/delivered atoms):", same)
