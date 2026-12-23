"""Repair prompt for the CraftWorld proposer (Nick, Dec 14 16:23Z).

Instead of asking for new ideas each round, show the best candidates so far (lost optimal
action <= THRESH, at most TOP), explain each of their variables, show their failures as short
state differences, and ask for repairs of those candidates.

    python reprel/forge/proposer/repair_prompt.py --op pick --round 1
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RES = Path("results/archive/forge_dec14/proposer")
VALUE_TOL = 0.15  # as batch.VALUE_TOL
BATCH = RES / "batch"
THRESH, TOP, N_CAND = 0.05, 3, 4


def runs(op: str) -> list[Path]:
    return [p for p in sorted(BATCH.glob(f"cw_{op}*/run*"))
            if re.fullmatch(rf"cw_{op}(_grid|_repair)?", p.parent.name)]


def candidates(op: str) -> list[dict]:
    out = []
    for run in runs(op):
        for f in sorted(f for f in run.glob("r*/results.json") if re.fullmatch(r"r\d+", f.parent.name)):
            for r in json.loads(f.read_text()):
                d = f.parent / f"c{r['idx']}"
                if r.get("lost") is None or r.get("errors"):
                    continue
                r = dict(r, dir=d, label=f"{run.parent.name}/{f.parent.name}/c{r['idx']}")
                out.append(r)
    return out


def key(ans: dict) -> tuple:
    return (tuple(sorted(ans.get("keep", []))),
            tuple(sorted(e["code"].strip() for e in ans.get("new", []))))


def top(op: str) -> list[dict]:
    latest: dict = {}  # same proposal evaluated twice: the latest (stricter) result counts
    for r in candidates(op):
        ans = json.loads((r["dir"] / "answer.json").read_text())
        latest[key(ans)] = r | {"answer": ans}
    ranked = sorted(latest.values(), key=lambda r: (not r.get("passes"), r["lost"],
                                                    len(r.get("held_back") or []),
                                                    r.get("states_heldout") or r["states"]))
    return [r for r in ranked if r["lost"] <= THRESH][:TOP]


def cell(s: str) -> tuple[int, int]:
    _, r, c = s.split("_")
    return int(r), int(c)


def diff(ex: dict) -> list[str]:
    """Short description of a lost-optimal-action case: A and B look the same to the
    candidate but need different actions."""
    a, b = ex["state A"], ex["state B"]

    def objs(st):  # noqa: ANN001, ANN202
        d = {}
        for o in st["objects"]:
            name, _, loc = o.split()
            d[name] = cell(loc)
        return d
    oa, ob = objs(a), objs(b)
    ag_a, ag_b = oa["agent"], ob["agent"]
    rel = lambda p, ag: (p[0] - ag[0], p[1] - ag[1])  # noqa: E731
    p = a["binding"].get("P")
    lines = [f"    task {ex['task']}; agent at row {ag_a[0]}, col {ag_a[1]} in A"
             + ("" if ag_a == ag_b else f", row {ag_b[0]}, col {ag_b[1]} in B")
             + f"; P = {p} at offset {rel(oa[p], ag_a) if p in oa else '?'} in A"
             + ("" if p not in ob or rel(ob[p], ag_b) == rel(oa.get(p, (0, 0)), ag_a)
                else f", {rel(ob[p], ag_b)} in B")]
    def view(st, o, ag):  # noqa: ANN001, ANN202
        held = {f[8:-1] for f in st["facts"] if f.startswith("holding(")}
        chopped = {f[8:-1] for f in st["facts"] if f.startswith("chopped(")}
        built = {f[6:-1] for f in st["facts"] if f.startswith("built(")}
        baked = {f[6:-1] for f in st["facts"] if f.startswith("baked(")}
        g = {}
        for n, (r, c) in o.items():
            if n == "agent" or n in held:
                continue
            ch = "P" if n == p else {"axe": "a", "hammer": "h", "rock": "r", "tree": "t",
                                     "sticks": "s", "wheat": "w", "bread": "b"}.get(n.split("_")[0], "?")
            if n in chopped or n in built or n in baked:
                ch = ch.upper()
            g[(r, c)] = ch
        rows = []
        for dr in range(-2, 3):
            row = ""
            for dc in range(-2, 3):
                r, c = ag[0] + dr, ag[1] + dc
                ch = "#" if not (0 <= r < 8 and 0 <= c < 8) else g.get((r, c), ".")
                row += ("[" + ch + "]") if (dr, dc) == (0, 0) else (" " + ch + " ")
            rows.append(row)
        return rows
    va, vb = view(a, oa, ag_a), view(b, ob, ag_b)
    lines.append("    5x5 view around the agent (agent's cell in [ ]), A | B:")
    lines += [f"      {x} | {y}" for x, y in zip(va, vb)]
    far = [n for n in set(oa) | set(ob) if n != "agent" and n != p
           and (n not in oa or n not in ob or rel(oa[n], ag_a) != rel(ob[n], ag_b))
           and min(max(abs(x) for x in rel(q, ag)) for q, ag in
                   ((oa.get(n), ag_a), (ob.get(n), ag_b)) if q is not None) > 2]
    if far:
        lines.append(f"    ({len(far)} other objects farther than 2 cells also differ)")
    fa, fb = set(a["facts"]), set(b["facts"])
    if fa != fb:
        lines.append(f"    facts only in A: {sorted(fa - fb) or 'none'}; only in B: {sorted(fb - fa) or 'none'}")
    if "value gap" in ex:  # common optimal action, different optimal value
        lines.append(f"    optimal actions: A {a['optimal actions']}, B {b['optimal actions']} "
                     f"(both allow '{ex['common optimal action']}'), but V* is {a['V*']} in A "
                     f"and {b['V*']} in B: B is about {round(ex['value gap'] / 0.1)} steps "
                     f"further from finishing")
        return lines
    lines.append(f"    optimal actions: A {a['optimal actions']}, B {b['optimal actions']}; "
                 f"your state picks '{ex['action your state chooses']}' in both, losing "
                 f"{ex['value lost in state B']} in B")
    return lines


def describe(i: int, r: dict, op: str) -> list[str]:
    ans = r["answer"]
    lines = [f"Candidate {chr(64 + i)} (from {r['label']}): "
             f"{r.get('states_heldout') or r['states']} abstract states, loses the optimal "
             f"action in {r['lost']:.1%} of audited states" + (
                 f" and {r['lost_heldout']:.1%} of the second sample"
                 if r.get("lost_heldout") is not None else "") + (
                 f", {r['vgap']} + {r.get('vgap_heldout')} abstract states with a V* gap"
                 if r.get("vgap") is not None else "") +
             f", max Q* gap {r['eps']}, mean Q* deviation {r.get('dev')}" + (
                 f"; counterexamples left that need {r['held_back']}" if r.get("held_back")
                 else "; no counterexample left"),
             f"  keeps: {ans.get('keep', [])}"]
    for e in ans.get("new", []):
        lines += [f"  new variable {e['name']}: {e.get('reason', '')}",
                  "    " + e["code"].strip().replace("\n", "\n    ")]
    try:
        au = json.loads((r["dir"] / "audit.json").read_text())
    except (OSError, json.JSONDecodeError):
        au = {}
    try:
        ah = json.loads((r["dir"] / "audit_heldout.json").read_text())
    except (OSError, json.JSONDecodeError):
        ah = {}
    exs = (au.get("examples", [])[:3] + ah.get("examples", []))[:4]
    if exs:
        lines.append(f"  Failures: pairs of states that get the SAME values of all of this "
                     f"candidate's variables but need different actions ({len(exs)} shown):")
        for k, ex in enumerate(exs, 1):
            lines.append(f"   case {k}:")
            lines += diff(ex)
    vex = (au.get("value gap examples", [])[:2] + ah.get("value gap examples", []))[:3]
    if vex:
        lines.append(f"  Value gaps: pairs of states that get the SAME values of all of this "
                     f"candidate's variables and share an optimal action, but whose optimal "
                     f"values differ by more than {au.get('value tolerance')} "
                     f"({len(vex)} shown):")
        for k, ex in enumerate(vex, 1):
            lines.append(f"   case {k}:")
            lines += diff(ex)
    try:
        st = json.loads((r["dir"] / "step2.json").read_text())
    except (OSError, json.JSONDecodeError):
        st = {}
    new_names = {e["name"] for e in ans.get("new", [])}
    exs2 = sorted(st.get("examples", []), key=lambda e: (e["target"] not in new_names,
                                                         e["target"] not in ("R", "beta")))
    seen_t: set = set()
    for e in [e for e in exs2 if not (e["target"] in seen_t or seen_t.add(e["target"]))][:4]:
        lines.append(f"  Counterexample: same values of this candidate's variables, action "
                     f"'{e['action']}', but '{e['target']}' next takes {e['target next value']}; "
                     f"the two rows differ in {e['needs']} = {e['needed atom values']}, which the "
                     f"candidate does not have")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", required=True, choices=["pick", "go_to"])
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    base = (RES / "craftworld" / "grid_r1" / f"prompt_{a.op}.txt").read_text()
    base = base[:base.rindex("Task: write up to 3")].rstrip()
    best = top(a.op)
    lines = [base, "",
             "--- How proposals are judged ---",
             "A proposal passes if (a) its variables, with the ones it keeps, predict the reward, "
             "termination and their own next values on logged data (no counterexample). A new variable "
             "whose value depends only on the agent's cell and the 8 cells around it (for example "
             "what blocks each move) is a local observation like the sensors and need not "
             "predict its own next value; any other new variable must predict its own next "
             "value from the kept and new variables, (b) no abstract state loses the optimal action "
             "(checked with exact optimal values on two samples of states, the second from other "
             "episodes), and (c) states merged into one abstract state that share an optimal "
             f"action have optimal values at most {VALUE_TOL} apart on both samples (one step "
             "costs 0.1). Among passing proposals the one with the fewest abstract states, "
             "counted on the second sample, wins.",
             "",
             "--- Best candidates so far (start from these) ---",
             (f"Candidate A passes with {best[0].get('states_heldout') or best[0]['states']} "
              "abstract states. Repair the "
              "candidates so they pass with FEWER abstract states: make a variable coarser where "
              "the failures shown do not need its detail, or fix the failing candidates."
              if best and best[0].get("passes") else
              "None has passed. Earlier rounds kept starting over with new ideas and lost what "
              "worked. This time, REPAIR these candidates: keep what they have and add or change "
              "only what is needed to fix the failures shown."),
             "In the 5x5 views: P = this subtask's object, a = axe, h = hammer, r = rock, "
             "t = tree, s = sticks, w = wheat, b = bread (upper case = chopped tree, built sticks "
             "or baked wheat), # = outside the grid, . = empty; held objects are not drawn (see "
             "the facts).", ""]
    for i, r in enumerate(best, 1):
        lines += describe(i, r, a.op) + [""]
    lines += [
        "Task: give " + str(N_CAND) + " repaired candidates. Each one must:",
        "  - start from one of the candidates above (say which in \"base\": A, B or C),",
        "  - keep all of that candidate's kept and new variables (you may fix their code), and "
        "drop one only if you replace it with a variable that holds at least the same "
        "information,",
        "  - if the counterexamples left are all about one variable's own next value, you may "
        "instead drop that variable when the other variables already hold what it is used for,",
        "  - add or change at most 3 variables, each aimed at the failure cases and "
        "counterexamples shown for that candidate (say which in \"reason\"),",
        "  - take a number of values that does not grow with the number of objects, and not "
        "search or plan (no loops that expand cells or paths).",
        "Each new variable is a Python function `def <name>(v: dict) -> Hashable:` that only "
        "reads `v` and uses builtins (no imports), returning ints, strings, None, or tuples of "
        "these.",
        "",
        "Reply with one valid JSON object and nothing else:",
        '{"candidates": [{"base": "A", "keep": [<names of current variables to keep>], "new": [{"name": "<name>", "code": '
        '"<the full function source>", "reason": "<one line>"}]}, ...]}',
        "List under \"new\" the full code of EVERY non-current variable the candidate uses, "
        "including the base candidate's variables you keep unchanged."]
    out = Path(a.out_dir or BATCH / f"cw_{a.op}_repair" / "run1" / f"r{a.round}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_text("\n".join(lines) + "\n")
    print(out / "prompt.txt", [r["label"] for r in best])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
