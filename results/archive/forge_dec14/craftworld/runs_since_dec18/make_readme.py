"""Builds README.md tables from the progress.jsonl files in this folder (no other input)."""
import json, statistics, time
from pathlib import Path
H = Path(__file__).parent
BATCHES = [
 ("eps03_dec19", "dqn_q3", ["none", "expert", "refine50k", "forge", "refinedrop"],
  "origin/FORGE 87e648af (~/cw_swap/repo), before the all-types fix",
  "eps floor 0.3 rerun of the Q3 comparison. Abstractions built before the all-types fix (some CraftWorld variables missing)."),
 ("alltypes_dec20", "dqn_q3", ["none", "expert", "refine50k", "forge", "refinedrop"],
  "origin/forge-heldout-value-test 66eb3e48 + uncommitted all-types nodes.py fix (nodes_alltypes.patch)",
  "Same as eps03 after the all-types fix: refine50k_alltypes/s0 refinement, run3 selections (pick r2c1, go_to r2c0). none and expert do not use the refined abstraction; they were rerun and their eval curves are step-for-step identical to eps03_dec19 (training is deterministic per seed)."),
 ("dirp_diag_dec20", "runs", ["dirp", "forge"],
  "as alltypes_dec20 (66eb3e48 + nodes_alltypes.patch), wrapped by opslog.py (per-operator eval log, ops.jsonl)",
  "Diagnostic: dirp = refinedrop with direction(P,Dir) added back (specs/refinedrop_dirp.json); forge = seed-2 rerun of alltypes forge with pick-on-target pickup/Q logging."),
 ("dqncolumns_dec21", "dqn_q3", ["forge", "refinedrop"],
  "origin/forge-tuple-relative-encoder 9648d90e + nodes_alltypes.patch",
  "forge and refinedrop as alltypes_dec20 plus --dqn-columns (tuple keys encoded relative to the agent)."),
]
ENC = {"none": "ego_fixed 15x15 grid, all atoms (reprel_none), --dqn-dim 3006",
       "expert": "ego_fixed 15x15 grid, expert abstraction (reprel_dfoci), --dqn-dim 3006",
       "refine50k": "ego_fixed 15x15 grid, refined kept atoms (largo --pick pddl), --dqn-dim 3006",
       "forge": "fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378",
       "refinedrop": "fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378",
       "dirp": "fixed-size tuples, as refinedrop"}

def curve(f):
    pts = {}
    for l in f.read_text().splitlines():
        if l.strip():
            q = json.loads(l); pts = {k: v for k, v in pts.items() if k < q["step"]}; pts[q["step"]] = q
    return [pts[k] for k in sorted(pts)]

L = ["# CraftWorld build_house DQN runs since Dec 18, 2026", "",
     "build_house, 8x8 board, 7 base + 8-14 extra objects, 300-step episodes, 2M environment steps, "
     "epsilon 0.75 -> 0.3 floor over 2000 episodes (EPS_END=0.3), eval every ~20k steps with 20 episodes at eval epsilon 0.01. "
     "last-5 = mean success of the last 5 evals (~1.92M-2M); peak = best single eval. Numbers below are computed by "
     "make_readme.py from the progress.jsonl files in this folder.", "",
     "Each run: progress.jsonl (eval curve), curves.json, summary.md; batch folders also hold the run script, specs and the "
     "batch summary.md / plot. Checkpoints and agents are not included (2-4 GB each, outside the repo).", "",
     "**Not included:** the transfer / generalization batch (make_bread; more objects; 10x10 and 12x12 boards; "
     "zero-shot and few-shot) is still running as of Dec 21 and will be added when it finishes. "
     "The 3-seed swap / diagnostic runs of Dec 18-19 (~/cw_swap) are also not included.", "",
     "## Summary", "", "| batch | condition | seeds | mean last-5 | mean peak | per-seed last-5 | steps | eps floor | encoder |",
     "|---|---|---|---|---|---|---|---|---|"]
details = []
for b, sub, conds, code, note in BATCHES:
    times = []
    for c in conds:
        runs = sorted((H / b / sub).glob(f"{c}_*/progress.jsonl"))
        cs = [curve(f) for f in runs]
        times += [p["t"] for cv in cs for p in cv if "t" in p]
        l5 = [statistics.mean(p["success"] for p in cv[-5:]) for cv in cs]
        pk = [max(p["success"] for p in cv) for cv in cs]
        steps = {cv[-1]["step"] for cv in cs}
        seeds = [f.parent.name.split("_")[-1] for f in runs]
        L.append(f"| {b} | {c} | {','.join(seeds)} | **{statistics.mean(l5):.2f}** | {statistics.mean(pk):.2f} | "
                 + " ".join(f"{x:.2f}" for x in l5) + f" | {min(steps):,}-{max(steps):,} | 0.3 | {ENC[c]} |")
    t0, t1 = (time.strftime("%Y-%m-%d %H:%M", time.localtime(x)) for x in (min(times), max(times)))
    details += [f"### {b}", "", f"- Code: {code}", f"- Ran: {t0} to {t1} (local time, from eval timestamps)", f"- {note}", ""]
L += ["", "## Batches", ""] + details
(H / "README.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
