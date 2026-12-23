import json, os, collections
D = os.path.expanduser("~/cw_diag_dirp"); A = os.path.expanduser("~/cw_alltypes_rl/dqn_q3")
def curve(f):
    r = [json.loads(l) for l in open(f) if l.strip()]
    v = [x["success"] for x in r]
    i = max(range(len(v)), key=v.__getitem__)
    return sum(v[-5:]) / 5, v[i], r[i]["step"], r[-1]["step"]
out = ["# Diagnostic runs (~/cw_diag_dirp), eps floor 0.3, 2M steps", "",
       "| run | seed | last-5 | peak@step | final step | plain refinedrop last-5 / peak (all-types batch) |", "|---|---|---|---|---|---|"]
for s in range(5):
    l5, pk, at, fin = curve(f"{D}/runs/dirp_{s}/progress.jsonl")
    o5, opk, _, _ = curve(f"{A}/refinedrop_{s}/progress.jsonl")
    out.append(f"| refinedrop+dirP | {s} | {l5:.2f} | {pk:.2f}@{at//1000}k | {fin//1000}k | {o5:.2f} / {opk:.2f} |")
l5, pk, at, fin = curve(f"{D}/runs/forge_2/progress.jsonl"); o5, opk, _, _ = curve(f"{A}/forge_2/progress.jsonl")
out.append(f"| forge (rerun) | 2 | {l5:.2f} | {pk:.2f}@{at//1000}k | {fin//1000}k | original forge s2: {o5:.2f} / {opk:.2f} |")
out += ["", "## forge s2: failed eval episodes by the operator active at the end (20 episodes per eval)", "",
        "| step | success | failed in pick | failed in go_to | other | go_to started | on-hammer states | pickup taken | greedy pickup | mean Q(pickup) | mean max Q | max Q - Q(pickup) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
def f(x): return "-" if x is None else f"{x:.3f}"
prog = [json.loads(l) for l in open(f"{D}/runs/forge_2/progress.jsonl") if l.strip()]
ops = [json.loads(l) for l in open(f"{D}/runs/forge_2/ops.jsonl") if l.strip()]
tot = collections.Counter()
for p, o in zip(prog, ops):
    c = collections.Counter(); pt = o.get("pick_on_target", {})
    for k, n in o["failed_in"].items(): c[k.split("(")[0]] += n; tot[k] += n
    if p["step"] % 200000 < 20000 or p is prog[-1]:
        out.append(f"| {p['step']//1000}k | {o['success']:.2f} | {c['pick']} | {c['go_to']} | {sum(c.values())-c['pick']-c['go_to']} | {o['started'].get('go_to',0)} | {pt.get('n',0)} | {f(pt.get('taken_pickup'))} | {f(pt.get('greedy_pickup'))} | {f(pt.get('q_pickup'))} | {f(pt.get('q_max'))} | {f(pt.get('gap'))} |")
out += ["", "Totals over all evals (failed episodes by grounded operator): " + json.dumps(dict(tot.most_common()))]
dt = collections.Counter()
for s in range(5):
    for l in open(f"{D}/runs/dirp_{s}/ops.jsonl"):
        for k, n in json.loads(l)["failed_in"].items(): dt[k.split("(")[0]] += n
out.append("refinedrop+dirP, all seeds and evals, failed episodes by operator: " + json.dumps(dict(dt)))
open(f"{D}/summary.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
