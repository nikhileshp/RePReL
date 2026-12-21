"""Last-5 mean and peak success per condition and seed for ~/cw_alltypes_rl/dqn_q3."""
import json, os, statistics as st
D = os.path.expanduser("~/cw_alltypes_rl/dqn_q3")
rows = ["| condition | " + " | ".join(f"s{s} last5 / peak@step" for s in range(5)) + " | mean last5 | mean peak |",
        "|---" * 8 + "|"]
for n in ["forge", "expert", "none", "refine50k", "refinedrop"]:
    l5s, pks, cells = [], [], []
    for s in range(5):
        f = f"{D}/{n}_{s}/progress.jsonl"
        if not os.path.exists(f):
            cells.append("missing"); continue
        pts = {}
        for line in open(f):
            r = json.loads(line); pts[r["step"]] = r["success"]   # dedupe re-logged points
        steps = sorted(pts); vals = [pts[k] for k in steps]
        l5 = sum(vals[-5:]) / len(vals[-5:]); pk = max(vals)
        l5s.append(l5); pks.append(pk)
        done = "" if os.path.exists(f"{D}/{n}_{s}/curves.json") else " (unfinished)"
        cells.append(f"{l5:.2f} / {pk:.2f}@{steps[vals.index(pk)] // 1000}k{done}")
    rows.append(f"| {n} | " + " | ".join(cells) + f" | {st.mean(l5s):.2f} | {st.mean(pks):.2f} |")
print("\n".join(rows))
