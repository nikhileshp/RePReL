"""Office: how many abstract states are unsafe as local features get finer? Offset to the target plus the walls within a radius; Q* learned from sampled data, RDDL Office. office_*_exact.txt: the same with exact Q* on the old Python simulator (PR #6 at 26695a61).
score = (uncovered training states, abstract states, unsafe abstract states).
Run from the root of branch claude/project-thread-1m95s9 (PR #6) with GRID_SAMPLED=1."""
import sys
sys.path.insert(0, '.')
from reprel.rddl import grid_run as gr, grid_domains as gd, grid_propose as gp
op = sys.argv[1]; tr = gr.training("office", op); g = gd.grid("office")
def mk(cap, rad):
    memo = {}
    def code(e, m):
        k = (id(e), m)
        if k not in memo:
            i, s = e.members[m]; v = gp.view(e.dom, s); p = e.binding(m); a = v["agent"]
            X = p["X"]; have = X in v["with"]
            cs = [v["office"]] if op == "deliver" else (v["item"][X] or [a])
            t = min(cs, key=lambda c: (abs(c[0]-a[0])+abs(c[1]-a[1]), c))
            d = [max(-cap, min(cap, t[j]-a[j])) for j in (0, 1)]
            w = tuple(tuple(sorted(v["blocked"][(x, y)])) for x in range(-rad, rad+1) for y in range(-rad, rad+1)) if rad >= 0 else ()
            memo[k] = (repr((d, have, w)), [repr(q["name"]) for q in gp.acts(e, m, True)])
        return memo[k]
    return code
tests = [(t, gr.test_env("office", op, t)) for t in g.tests]
tests = [(t, e, gr.test_starts(e, gr.OUT/"starts"/f"office_{op}_{t.replace(' ', '_')}.json")) for t, e in tests]
print(op, "training states", tr.n)
for cap, rad in ((1, 0), (2, 0), (3, 0), (99, 0), (99, 1), (99, 2)):
    c = mk(cap, rad); sc = tr.score(c); v = gr.Values(tr, c)
    print(f"offset cap {cap}, walls radius {rad}: score {sc}", {t: gr.zero_shot(v, e, s) for t, e, s in tests}, flush=True)
