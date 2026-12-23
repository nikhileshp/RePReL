import json, os
R = os.path.expanduser("~/cw_rel_rl/dqn_q3"); A = os.path.expanduser("~/cw_alltypes_rl/dqn_q3")
def curve(f):
    if not os.path.exists(f): return None
    pts = []
    for l in open(f):
        if l.strip():
            q = json.loads(l); pts = [p for p in pts if p["step"] < q["step"]] + [q]
    v = [p["success"] for p in pts]; i = max(range(len(v)), key=v.__getitem__)
    return sum(v[-5:]) / min(5, len(v)), v[i], pts[i]["step"], pts[-1]["step"]
print("| condition | " + " | ".join(f"s{s} last5 / peak@step" for s in range(5)) + " | mean last5 | mean peak | earlier (no --dqn-columns) mean last5 / peak |")
print("|---" * 9 + "|")
for n in ["forge", "refinedrop"]:
    cells, l5s, pks, ol, op = [], [], [], [], []
    for s in range(5):
        c = curve(f"{R}/{n}_{s}/progress.jsonl"); o = curve(f"{A}/{n}_{s}/progress.jsonl")
        if c is None: cells.append("missing"); continue
        tag = "" if c[3] >= 2_000_000 else f" (at {c[3]//1000}k)"
        cells.append(f"{c[0]:.2f} / {c[1]:.2f}@{c[2]//1000}k{tag} (was {o[0]:.2f} / {o[1]:.2f})")
        l5s.append(c[0]); pks.append(c[1]); ol.append(o[0]); op.append(o[1])
    m = lambda x: f"{sum(x)/len(x):.2f}" if x else "-"
    print(f"| {n} | " + " | ".join(cells) + f" | {m(l5s)} | {m(pks)} | {m(ol)} / {m(op)} |")
