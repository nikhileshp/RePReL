"""Batch proposer loop (CLARA-style): each round asks for several candidates, evaluates each
(check, exact audit, step-2 refinement on the same data) and feeds back a ranked list of
every candidate so far, with the number of abstract states to beat.

Selection rule (Nick, Dec 14, 13:55Z: deviation threshold; 14:20Z: stricter Test): Test = no
counterexample left (new variables' own next values INCLUDED unless the variable is a local
observation of the agent's 3x3 window (local.py), like the sensors; a
counterexample counts only when step 2 must add a held-back multi-grounding atom to fix it) and
no lost optimal action at O and at O+1 (Box World); then mean Q*
deviation <= DEV_MAX (average over reachable states of max_a |Q*(s,a) - mean Q* of its
abstract state|); then fewer abstract states; then smaller max Q* gap (epsilon, reported as
the worst-case guarantee). The baseline to beat is Refine+Drop when it passes the Test.

CraftWorld Test, branch forge-heldout-value-test (Nick, Dec 20): FORGE's CraftWorld pick passed
the Test above yet lost the optimal action on 800 states from other episodes (holding the axe
vs empty-handed), and 13 of its merged groups kept a common optimal action with V* about 0.2
(two steps) apart. So for the cw_* tasks:
  1. held-out sample: the exact-Q* audit also runs on a second sample (other episodes,
     HELDOUT_SEED, its own cache); passing needs no lost optimal action on it too. Its
     examples are fed back like the others; report final numbers on a third seed.
  2. value check: a merged group with a common optimal action whose V* spread exceeds
     VALUE_TOL fails (approximate a*-irrelevance), on both samples; its examples are fed back.
  3. "fewer abstract states" is counted on the held-out sample. No hard cap: on 800 held-out
     pick states every abstraction but nearest_state has 0.92-0.97 keys per state (Expert
     0.92), and go_to abstractions near 1.0 train fine, so a key/state cap would not separate
     good from bad abstractions.
Compute both Q* caches once before round 1 (evaluation runs candidates in parallel):
  uv run python reprel/forge/craftworld_audit.py --operator pick --cache \
      results/archive/forge_dec14/craftworld/audit/qstar_pick.pkl --spec "R+D=results/archive/forge_dec14/craftworld/refine50k/s0/refine_drop_spec.json" --out /tmp/a
  uv run python reprel/forge/craftworld_audit.py --operator pick --seed 1 --cache \
      results/archive/forge_dec14/craftworld/audit/qstar_pick_heldout.pkl --spec "R+D=results/archive/forge_dec14/craftworld/refine50k/s0/refine_drop_spec.json" --out /tmp/a
  (and the same for go_to)

  python reprel/forge/proposer/batch.py prompt --task bw_pick_key --dir RUN --round 1
  (proposer writes RUN/r1/answer.json = {"candidates": [{"keep": [...], "new": [...]}, ...]})
  python reprel/forge/proposer/batch.py eval   --task bw_pick_key --dir RUN --round 1
  python reprel/forge/proposer/batch.py select --task bw_pick_key --dir RUN
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
RES = Path("results/archive/forge_dec14/proposer")

TASKS = {
    "bw_pick_key": dict(
        domain="boxworld", op="pick_key", n=2, state=RES / "boxworld_bfB/state.json",
        prompt=RES / "boxworld_bfB/r1/prompt_pick_key.txt", exempt=["neighbor(Dir,Sensed)"],
        baseline=("Refine+Drop", 1867, 0.404, 0.0054), grouped=False, n_plus=3),
    "bw_unlock": dict(
        domain="boxworld", op="unlock", n=2, state=RES / "boxworld_bfB/state.json",
        prompt=RES / "boxworld_bfB/r1/prompt_unlock.txt", exempt=["neighbor(Dir,Sensed)"],
        baseline=("Refine+Drop", 1084, 0.799, 0.0091), grouped=False, n_plus=3),
    # Taxi: Refine+Drop (at(P), at(taxi)) leaves counterexamples, so it fails the Test.
    "taxi_pickup": dict(
        domain="taxi", op="pickup", n=3, state=RES / "taxi_haiku_r4/inputs.json",
        prompt=RES / "taxi_haiku_r4/r4_prompt_pickup.txt", exempt=[],
        baseline=None, grouped=True, n_plus=4),
    # CraftWorld (build house): the exact reachable-state audit does not scale, so the Test
    # uses exact Q* at sampled states (reprel/forge/craftworld_audit.py, cached Q*). Sensor
    # atoms (neighbor, direction, agent-at) are observed each step, so exempt in step 2.
    # Refine+Drop loses the optimal action in pick (0.4% of sampled states): no baseline.
    "cw_pick": dict(
        domain="craftworld", op="pick", n=0, state=RES / "craftworld/state_pick.json",
        prompt=RES / "craftworld/r1/prompt_pick.txt",
        exempt=["neighbor(Dir,Sensed)", "agent-at(Sensed)", "direction(P,Dir)",
                "direction(axe_1,Dir)"],
        baseline=None, grouped=False,
        qstar="results/archive/forge_dec14/craftworld/audit/qstar_pick.pkl"),
    "cw_go_to": dict(
        domain="craftworld", op="go_to", n=0, state=RES / "craftworld/state_go_to.json",
        prompt=RES / "craftworld/r1/prompt_go_to.txt",
        exempt=["neighbor(Dir,Sensed)", "agent-at(Sensed)", "direction(P,Dir)",
                "direction(axe_1,Dir)", "direction(hammer_1,Dir)"],
        baseline=None, grouped=False,
        qstar="results/archive/forge_dec14/craftworld/audit/qstar_go_to.pkl"),
    # Nick, Dec 14 15:16Z: CraftWorld again with the DQN's agent-centred grid readable
    # (propose.craftworld_grid_column), on top of the Refine+Drop and dropped atoms.
    "cw_pick_grid": dict(
        domain="craftworld", op="pick", n=0, state=RES / "craftworld/state_pick_grid.json",
        prompt=RES / "craftworld/grid_r1/prompt_pick.txt",
        exempt=["neighbor(Dir,Sensed)", "agent-at(Sensed)", "direction(P,Dir)",
                "direction(axe_1,Dir)"],
        baseline=None, grouped=False, no_search=True,
        qstar="results/archive/forge_dec14/craftworld/audit/qstar_pick.pkl"),
    "cw_go_to_grid": dict(
        domain="craftworld", op="go_to", n=0, state=RES / "craftworld/state_go_to_grid.json",
        prompt=RES / "craftworld/grid_r1/prompt_go_to.txt",
        exempt=["neighbor(Dir,Sensed)", "agent-at(Sensed)", "direction(P,Dir)",
                "direction(axe_1,Dir)", "direction(hammer_1,Dir)"],
        baseline=None, grouped=False, no_search=True,
        qstar="results/archive/forge_dec14/craftworld/audit/qstar_go_to.pkl"),
    # Nick, Dec 14 16:23Z: repair rounds. Start from the best candidates so far (lost optimal
    # action <= 5%, top 3), explain their variables and failures, ask for repairs only
    # (prompt built by repair_prompt.py; same inputs and Test as the grid tasks).
    "cw_pick_repair": dict(
        domain="craftworld", op="pick", n=0, state=RES / "craftworld/state_pick_grid.json",
        prompt=RES / "craftworld/grid_r1/prompt_pick.txt",
        exempt=["neighbor(Dir,Sensed)", "agent-at(Sensed)", "direction(P,Dir)",
                "direction(axe_1,Dir)"],
        baseline=None, grouped=False, no_search=True,
        qstar="results/archive/forge_dec14/craftworld/audit/qstar_pick.pkl"),
    "cw_go_to_repair": dict(
        domain="craftworld", op="go_to", n=0, state=RES / "craftworld/state_go_to_grid.json",
        prompt=RES / "craftworld/grid_r1/prompt_go_to.txt",
        exempt=["neighbor(Dir,Sensed)", "agent-at(Sensed)", "direction(P,Dir)",
                "direction(axe_1,Dir)", "direction(hammer_1,Dir)"],
        baseline=None, grouped=False, no_search=True,
        qstar="results/archive/forge_dec14/craftworld/audit/qstar_go_to.pkl"),
}
# Nick, Dec 14: no planner inside proposed predicates. With the whole grid readable, Haiku
# started writing breadth-first searches (route length, first move of a shortest route); the
# grid prompts now forbid it and such code is rejected before evaluation (no_search tasks).
SEARCH = re.compile(r"\bwhile\b|deque|heapq|frontier|queue|visited|\bbfs\b|shortest")
BATCH = 4
# Both domains' step reward is -0.1, so 0.02 is a fifth of one step's cost. In the Box World
# trade-off runs every candidate at or below it learned well (0.71-0.80) and every one above it
# (deviation >= 0.055) learned worse, so the threshold sits in that gap.
DEV_MAX = 0.02
# Step cost is -0.1, so V* of states one step apart differ by about 0.1 and two steps by 0.2:
# 0.15 lets merged states differ by one step. On 800 held-out pick states (seed 12) 0.05 and
# 0.15 flag the same groups (FORGE 13, Refine+Drop 11, Expert 0); 0.25 flags none of them.
VALUE_TOL = 0.15
HELDOUT_SEED = 1
for _t, _c in TASKS.items():
    if _c["domain"] == "craftworld":
        _c.update(value_tol=VALUE_TOL, heldout_seed=HELDOUT_SEED,
                  qstar_heldout=_c["qstar"].replace(".pkl", "_heldout.pkl"))


def py(cfg: dict, script: str, args: list[str]) -> list[str]:
    """Command running one proposer script; Taxi goes through the grouped others(Q) patch."""
    if not cfg["grouped"]:
        return ["uv", "run", "python", str(HERE / script), *args]
    code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import grouped; grouped.patch(); "
            f"import propose, {script[:-3]} as m; ")
    if script == "refine_proposal.py":
        code += "m.base_columns = propose.base_columns; m.spec_columns = propose.spec_columns; "
    code += f"sys.exit(m.main({args!r}))"
    return ["uv", "run", "python", "-c", code]


def evaluate(cfg: dict, d: Path, cand: dict) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    op = cfg["op"]
    if cfg.get("no_search"):
        bad = [e.get("name") for e in cand.get("new", []) if SEARCH.search(e.get("code", ""))]
        if bad:
            (d / "answer.json").write_text(json.dumps({op: cand} | cand, indent=1))
            return {"keep": cand.get("keep", []), "new": [e.get("name") for e in cand.get("new", [])],
                    "errors": [f"rejected: {bad} search or plan (planner predicate)"],
                    "passes": False}
    (d / "answer.json").write_text(json.dumps({op: cand} | cand, indent=1))
    res: dict = {"keep": cand.get("keep", []), "new": [e.get("name") for e in cand.get("new", [])]}

    def run(script, args, log):  # noqa: ANN001, ANN202
        with open(d / log, "w") as f:
            return subprocess.run(py(cfg, script, args), stdout=f, stderr=subprocess.STDOUT).returncode

    chk = ["check", "--domain", cfg["domain"], "--operator", op, "--features", str(cfg["state"]),
           "--answer", str(d / "answer.json"), "--out", str(d / "spec.json")]
    if cfg["grouped"]:
        rc = subprocess.run(["uv", "run", "python", str(HERE / "run_grouped.py"), *chk],
                            stdout=open(d / "check.log", "w"), stderr=subprocess.STDOUT).returncode
    else:
        rc = run("propose.py", chk, "check.log")
    if not (d / "spec.json").exists():
        res["errors"] = [(d / "check.log").read_text()[-600:]]
        res["passes"] = False
        return res
    if rc:
        log = (d / "check.log").read_text()
        res["errors"] = [ln.strip() for ln in log.splitlines() if "Error" in ln][:3] or [log[-400:]]
    if cfg.get("qstar"):
        vt = ["--value-tol", str(cfg["value_tol"])] if cfg.get("value_tol") else []
        with open(d / "audit.log", "w") as f:
            subprocess.run(["uv", "run", "python", str(HERE.parent / "craftworld_audit.py"),
                            "--operator", op, "--spec", f"proposal={d / 'spec.json'}",
                            "--feedback", "proposal", "--feedback-out", str(d / "audit.json"),
                            "--cache", cfg["qstar"], "--out", str(d / "audit_md"), *vt],
                           stdout=f, stderr=subprocess.STDOUT)
        if cfg.get("qstar_heldout"):  # same audit on states from other episodes
            with open(d / "audit_heldout.log", "w") as f:
                subprocess.run(["uv", "run", "python", str(HERE.parent / "craftworld_audit.py"),
                                "--operator", op, "--spec", f"proposal={d / 'spec.json'}",
                                "--seed", str(cfg["heldout_seed"]),
                                "--feedback", "proposal",
                                "--feedback-out", str(d / "audit_heldout.json"),
                                "--cache", cfg["qstar_heldout"],
                                "--out", str(d / "audit_heldout_md"), *vt],
                               stdout=f, stderr=subprocess.STDOUT)
    else:
        run("audit_feedback.py", ["--domain", cfg["domain"], "--operator", op, "--spec",
                                  str(d / "spec.json"), "--passengers", str(cfg["n"]), "--out",
                                  str(d / "audit.json")], "audit.log")
    # Dec 14 14:20Z/14:45Z (Nick): invented variables' own next values are checked unless the
    # variable is a local observation (a function of the agent's 3x3 window), like the sensors.
    exempt = ";".join(cfg["exempt"])
    if cfg.get("n_plus"):  # optimal-action check also with one more object (held-out size)
        run("audit_feedback.py", ["--domain", cfg["domain"], "--operator", op, "--spec",
                                  str(d / "spec.json"), "--passengers", str(cfg["n_plus"]),
                                  "--out", str(d / "audit_plus.json")], "audit_plus.log")
    run("refine_proposal.py", ["--domain", cfg["domain"], "--operator", op, "--n", str(cfg["n"]),
                               "--spec", str(d / "spec.json"), "--exempt", exempt,
                               "--local-check", ";".join(n for n in res["new"] if n),
                               "--out", str(d / "step2.json")], "step2.log")
    try:
        au = json.loads((d / "audit.json").read_text())
        st = json.loads((d / "step2.json").read_text())
    except (OSError, json.JSONDecodeError):
        res["errors"] = res.get("errors", []) + ["evaluation failed (see logs)"]
        res["passes"] = False
        return res
    res.update(states=au["abstract states"], lost=au["share"], eps=au.get("max Q* gap"),
               vgap=au.get("abstract states with a value gap"),
               dev=au.get("mean Q* deviation"),
               held_back=st.get("held back added", []),
               errors=res.get("errors", []) + list(au.get("code errors", {})) +
               list(st.get("code errors", {})))
    if cfg.get("n_plus"):
        try:
            ap = json.loads((d / "audit_plus.json").read_text())
            res["lost_plus"] = ap["share"]
        except (OSError, json.JSONDecodeError, KeyError):
            res["lost_plus"] = None
    if cfg.get("qstar_heldout"):
        try:
            ah = json.loads((d / "audit_heldout.json").read_text())
            res.update(lost_heldout=ah["share"], states_heldout=ah["abstract states"],
                       keys_per_state_heldout=ah.get("keys per state"),
                       vgap_heldout=ah.get("abstract states with a value gap"))
        except (OSError, json.JSONDecodeError, KeyError):
            res.update(lost_heldout=None, states_heldout=None, vgap_heldout=None)
    res["passes"] = (not res["errors"] and res["lost"] == 0 and not res["held_back"]
                     and (not cfg.get("n_plus") or res.get("lost_plus") == 0)
                     and (not cfg.get("qstar_heldout") or res.get("lost_heldout") == 0)
                     and (not cfg.get("value_tol") or
                          (res.get("vgap") == 0 and res.get("vgap_heldout") == 0)))
    return res


def history(run: Path) -> list[dict]:
    out = []
    for f in sorted(run.glob("r*/results.json")):
        out += json.loads(f.read_text())
    return out


def size(r: dict) -> int:
    """Abstract states used for "fewer abstract states": on the held-out sample if audited."""
    return r.get("states_heldout") or r.get("states", 10**9)


def rank_key(r: dict) -> tuple:
    return (not r.get("passes"), r.get("lost", 1.0) if r.get("lost") is not None else 1.0,
            len(r.get("held_back", [])) if "held_back" in r else 99,
            size(r), r.get("eps") or 0.0)


def best(cfg: dict, hist: list[dict]):  # noqa: ANN201
    passing = sorted((r for r in hist if r.get("passes") and r.get("dev") is not None
                      and r["dev"] <= DEV_MAX), key=lambda r: (size(r), r["eps"]))
    b = cfg["baseline"]
    if passing and (b is None or b[3] > DEV_MAX or
                    (size(passing[0]), passing[0]["eps"]) < (b[1], b[2])):
        return passing[0]
    return None


def cmd_prompt(a) -> int:  # noqa: ANN001
    cfg, run = TASKS[a.task], Path(a.dir)
    base = cfg["prompt"].read_text().rstrip()
    base = base[:base.rindex("Reply with one JSON object")].rstrip()
    hist = history(run)
    b = cfg["baseline"]
    top = best(cfg, hist)
    lines = [base, "", "--- How proposals are judged ---",
             "A proposal passes if (a) your variables, together with the ones you keep, predict "
             "the reward, termination and their own next values on logged data (no "
             "counterexample; this includes your new variables' own next values, unless the variable "
             "only reads the agent's cell and the 8 cells around it: a variable whose next value "
             "cannot be predicted without the positions of all objects fails), and "
             "(b) no abstract state loses the optimal action (checked exactly by value "
             "iteration, on the training size and on one more object).",
             f"Among passing proposals whose average Q* deviation within abstract states is at "
             f"most {DEV_MAX}, the one with the FEWEST abstract states wins."]
    if cfg.get("qstar_heldout"):
        lines[-2:-1] = [lines[-2].replace(
            "(checked exactly by value iteration, on the training size and on one more object).",
            "(exact Q* at sampled states), checked on two samples: the main one and a "
            "second one from other episodes.")]
        lines.insert(-1, f"(c) merged states that share an optimal action also have nearly "
                         f"the same optimal value: V* may differ by at most {cfg['value_tol']} "
                         f"(one step costs 0.1), on both samples. States that differ in V* by "
                         f"more must get different values of your variables.")
        lines[-1] = lines[-1] + (" Abstract states are counted on the second sample.")
    if top is not None:
        lines.append(f"Best passing so far: {size(top)} abstract states (average Q* "
                     f"deviation {top['dev']}). Find a passing proposal with fewer abstract states "
                     f"and average deviation at most {DEV_MAX}.")
    elif b is not None:
        lines.append(f"The current state already passes with {b[1]} abstract states (average Q* "
                     f"deviation {b[3]}). Only a passing proposal with fewer abstract states and "
                     f"average deviation at most {DEV_MAX} is useful.")
    else:
        lines.append("No proposal has passed yet; the current state leaves counterexamples.")
    if hist:
        lines += ["", "--- All candidates so far, best first ---"]
        for i, r in enumerate(sorted(hist, key=rank_key)[:8], 1):
            lines.append(f"{i}. round {r['round']} #{r['idx']}: keep {r['keep']}, new "
                         f"{r['new']} -> " + (
                             "passes, " if r.get("passes") else "fails, ") + (
                             f"{size(r)} abstract states, lost optimal action in "
                             f"{r['lost']:.1%} of states" + (
                                 f" ({r['lost_heldout']:.1%} on the second sample)"
                                 if r.get("lost_heldout") is not None else "") + (
                                 f", {r.get('vgap')} + {r.get('vgap_heldout')} abstract states "
                                 f"with a V* gap" if cfg.get("value_tol") else "") +
                             f", Q* gap {r['eps']}, counterexamples "
                             f"need {r['held_back'] or 'nothing'}" if "states" in r else
                             f"errors: {r.get('errors')}"))
        last = max(r["round"] for r in hist)
        lines += ["", f"--- Details for round {last} ---"]
        sys.path.insert(0, str(HERE))
        for r in [r for r in hist if r["round"] == last]:
            d = run / f"r{last}" / f"c{r['idx']}"
            lines.append(f"Candidate #{r['idx']} code:")
            ans = json.loads((d / "answer.json").read_text())
            lines += [e["code"] for e in ans.get("new", [])]
            if r.get("errors"):
                lines.append(f"  code errors: {r['errors']}")
            try:
                st = json.loads((d / "step2.json").read_text())
                au = json.loads((d / "audit.json").read_text())
            except (OSError, json.JSONDecodeError):
                continue
            ex = [e for e in st.get("examples", [])
                  if not e["target"].startswith(("at(", "direction(", "neighbor(Dir,Q"))] \
                or st.get("examples", [])
            for e in ex[:2]:
                lines.append("  counterexample (same values of your variables and action, "
                             "different next value of 'target'; differ only in 'needs'): " +
                             json.dumps({k: e[k] for k in ("target", "action",
                                         "proposed values (same in both)", "target next value",
                                         "needs", "needed atom values")}, default=str))
            for e in au.get("examples", [])[:2]:
                lines.append("  lost optimal action: " + json.dumps(e, default=str))
            try:
                ah = json.loads((d / "audit_heldout.json").read_text())
            except (OSError, json.JSONDecodeError):
                ah = {}
            for e in ah.get("examples", [])[:2]:
                lines.append("  lost optimal action (second sample): " +
                             json.dumps(e, default=str))
            for src, tag in ((au, ""), (ah, " (second sample)")):
                for e in src.get("value gap examples", [])[:2]:
                    lines.append(f"  same optimal action but V* gap above "
                                 f"{cfg.get('value_tol')}{tag}: " + json.dumps(e, default=str))
            try:
                ap = json.loads((d / "audit_plus.json").read_text())
            except (OSError, json.JSONDecodeError):
                ap = {}
            for e in ap.get("examples", [])[:2]:
                lines.append(f"  lost optimal action with {cfg['n_plus']} objects: " +
                             json.dumps(e, default=str))
    lines += ["", f"Give {BATCH} DIFFERENT candidate proposals (different ideas, not small "
              "variations), each meeting criteria 1-3. Reply with one JSON object and nothing "
              "else:",
              '{"candidates": [{"keep": [<names of current variables to keep>], "new": '
              '[{"name": "<name>", "code": "<the function source>", "reason": "<one line>"}]}, '
              '...]}']
    out = run / f"r{a.round}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_text("\n".join(lines) + "\n")
    print(out / "prompt.txt")
    return 0


def cmd_eval(a) -> int:  # noqa: ANN001
    cfg, run = TASKS[a.task], Path(a.dir)
    rd = run / f"r{a.round}"
    cands = json.loads((rd / "answer.json").read_text())["candidates"][:BATCH]
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda ic: evaluate(cfg, rd / f"c{ic[0]}", ic[1]), enumerate(cands)))
    for i, r in enumerate(res):
        r.update(round=a.round, idx=i)
    with ThreadPoolExecutor(a.jobs) as ex:  # drop step on failing candidates
        res += [x for x in ex.map(lambda r: with_drop(cfg, rd, r),
                                  [r for r in res if not r.get("passes")]) if x]
    (rd / "results.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(json.dumps(r))
    return 0


def cmd_retest(a) -> int:  # noqa: ANN001
    """Re-run step 2 and the audits of every saved candidate under the current Test; keeps the
    old verdict as passes_v1. Then select."""
    cfg, run = TASKS[a.task], Path(a.dir)
    for f in sorted(run.glob("r*/results.json")):
        res = json.loads(f.read_text())
        todo = [r for r in res if (f.parent / f"c{r['idx']}" / "spec.json").exists()]

        def one(r):  # noqa: ANN001, ANN202
            d = f.parent / f"c{r['idx']}"
            cand = json.loads((d / "answer.json").read_text())
            new = evaluate(cfg, d, {k: v for k, v in cand.items() if k in ("keep", "new")})
            return r, new
        with ThreadPoolExecutor(a.jobs) as ex:
            for r, new in ex.map(one, todo):
                r.setdefault("passes_v1", r.get("passes"))
                r.update({k: v for k, v in new.items() if k not in ("round", "idx")})
        f.write_text(json.dumps(res, indent=1))
        print(f, [(r["idx"], r.get("passes"), r.get("held_back"), r.get("lost_plus"))
                  for r in res], flush=True)
    return cmd_select(a)


def drop_root(d: Path, cand: dict) -> str | None:
    """Drop step (Nick, Dec 14 17:13Z): if every counterexample left traces back to ONE invented
    variable's own next value (the only non-held-back target whose parents needed a held-back
    atom), return that variable's name, else None."""
    try:
        st = json.loads((d / "step2.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    held = set(st.get("held back added", []))
    if not held:
        return None
    roots = {t for t, v in st.get("targets", {}).items()
             if t not in held and not v.get("exempt") and set(v.get("parents", [])) & held}
    new = {e.get("name") for e in cand.get("new", [])}
    return roots.pop() if len(roots) == 1 and roots <= new else None


def with_drop(cfg: dict, rd: Path, r: dict) -> dict | None:
    """Evaluate candidate r with its root variable dropped (dir c<idx>d)."""
    d = rd / f"c{r['idx']}"
    cand = json.loads((d / "answer.json").read_text())
    cand = {k: v for k, v in cand.items() if k in ("keep", "new")}
    name = drop_root(d, cand)
    if name is None:
        return None
    var = {"keep": [k for k in cand.get("keep", []) if k != name],
           "new": [e for e in cand.get("new", []) if e.get("name") != name]}
    out = evaluate(cfg, rd / f"c{r['idx']}d", var)
    out.update(round=r["round"], idx=f"{r['idx']}d", dropped=name, base=r["idx"])
    return out


def cmd_dropstep(a) -> int:  # noqa: ANN001
    """Apply the drop step to every saved candidate that fails only through one invented
    variable's counterexamples; appends the variants to results.json, then selects."""
    cfg, run = TASKS[a.task], Path(a.dir)
    for f in sorted(run.glob("r*/results.json")):
        res = json.loads(f.read_text())
        have = {str(r["idx"]) for r in res}
        todo = [r for r in res if not r.get("passes") and not str(r["idx"]).endswith("d")
                and f"{r['idx']}d" not in have and (f.parent / f"c{r['idx']}").exists()]
        with ThreadPoolExecutor(a.jobs) as ex:
            new = [x for x in ex.map(lambda r: with_drop(cfg, f.parent, r), todo) if x]
        res += new
        f.write_text(json.dumps(res, indent=1))
        print(f, [(x["idx"], x["dropped"], x.get("states"), x.get("lost"), x.get("passes"))
                  for x in new], flush=True)
    return cmd_select(a)


def cmd_rescore(a) -> int:  # noqa: ANN001
    """Re-audit passing candidates (adds mean Q* deviation to results.json), then select."""
    cfg, run = TASKS[a.task], Path(a.dir)
    for f in sorted(run.glob("r*/results.json")):
        res = json.loads(f.read_text())
        for r in res:
            if r.get("passes") and r.get("dev") is None:
                d = f.parent / f"c{r['idx']}"
                subprocess.run(py(cfg, "audit_feedback.py", [
                    "--domain", cfg["domain"], "--operator", cfg["op"], "--spec",
                    str(d / "spec.json"), "--passengers", str(cfg["n"]), "--out",
                    str(d / "audit.json")]), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                r["dev"] = json.loads((d / "audit.json").read_text()).get("mean Q* deviation")
        f.write_text(json.dumps(res, indent=1))
    return cmd_select(a)


def cmd_select(a) -> int:  # noqa: ANN001
    cfg, run = TASKS[a.task], Path(a.dir)
    hist = history(run)
    top = best(cfg, hist)
    sel = ({"selected": "proposal", **top} if top else
           {"selected": cfg["baseline"][0] if cfg["baseline"] else "Refine only (fallback)"})
    sel["candidates evaluated"] = len(hist)
    sel["passing"] = sum(bool(r.get("passes")) for r in hist)
    (run / "selected.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prompt", "eval", "select", "rescore", "retest", "dropstep"])
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--dir", required=True)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args(argv)
    return {"prompt": cmd_prompt, "eval": cmd_eval, "select": cmd_select,
            "rescore": cmd_rescore, "retest": cmd_retest,
            "dropstep": cmd_dropstep}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
