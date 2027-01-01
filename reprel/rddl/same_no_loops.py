"""The loop with "no loops" in place of pi* safety: what every candidate is tested for, ranked by
and told about (results/studies/no_loops/PLAN.md). Rounds 2 and 3 of the saved runs are asked again.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_no_loops show DOMAIN OP RUN         # the prompt of round 2, no LLM
    python -m reprel.rddl.same_no_loops run [jobs]       # at most 160 Haiku calls, around 140
    python -m reprel.rddl.same_no_loops judge DOMAIN [jobs] [side] # the test on every candidate
    python -m reprel.rddl.same_no_loops table

The test, on the training data alone: the policy takes in every abstract state the abstract action
with the highest mean Q-value; among equal ground actions it draws one at random. An abstract state
has a loop if one of its training states lies on a loop that the policy never leaves: it comes back
to the same ground state, and no draw leads to the operator's end. It has a wrong end if an action
taken there makes the operator fail. Coming back to the same ABSTRACT state is no error ("one step
closer" stays in one abstract state all the way), and neither is a loop that a random draw ends.
"lost": the share of training states from which the policy can get into such a loop or fail.
"can_loop": the same if every loop counts (reported only).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import shutil
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import d2l_slack as ds
from . import goal_reaching as gl
from . import grid_methods as gm
from . import prompt_ablation as pa
from . import same_d2l_slack as sd
from . import same_exact as se
from . import same_measures
from . import same_no_feedback as nf
from . import same_planar as sl
from . import same_prompt as sp
from . import same_validate as sv
from . import same_validate_d2l as vd

HOME = Path("results/studies/no_loops")
OUT, MOST = HOME / "proposals", 160 if nf.VERSION == "through" else 140  # "around": no Taxi
EXAMPLES, SHOWN = 3, 4
# also show why the agent takes the action that starts the loop (same_cause.py, PLAN_AROUND.md)
CAUSE = nf.VERSION == "around" or os.environ.get("LOOP_CAUSE") == "1"
GOAL = ("Goal: the agent takes in every abstract state the abstract action with the highest mean "
        "Q-value over the training states in it. From every training state this must end the "
        "subtask: the agent must never get into a loop of states that it does not leave, and never "
        "fail the subtask. The way need not be the shortest. Use as few abstract "
        "states as possible.")
DATA: dict = {}


def data(dom: str, op: str) -> tuple[gm.Train, ds.Problem]:
    if (dom, op) not in DATA:
        train = vd.training(dom, op)
        DATA[dom, op] = train, gl.problem(train, dom in se.OPS)
    return DATA[dom, op]


# ------------------------------------------------------------------ the test
def judge(dom: str, op: str, cand: dict) -> dict:
    train, p = data(dom, op)
    code = se.llm_code(dom, cand) if dom in se.OPS else sp.gp.candidate_code(cand)
    x, b = gl.groups(train, code)
    q = np.round(np.bincount(b, weights=train.row_q) / np.bincount(b), 9)
    top = np.full(train.n, -np.inf)
    np.maximum.at(top, train.row_m, q[b])
    good = q[b] == top[train.row_m]
    alive = p.dist[:p.n] < ds.DEAD
    rows = np.flatnonzero(good)
    shut = ~reaches(p, rows, (p.to[rows] == -1) | (p.to[rows] >= p.n)) & alive
    lost = (reaches(p, rows, p.to[rows] == -2, shut) | shut) & alive
    inside = rows[(p.to[rows] >= 0) & (p.to[rows] < p.n)]
    graph = coo_matrix((np.ones(len(inside)), (p.state[inside], p.to[inside])), (p.n, p.n))
    part = connected_components(graph, connection="strong")[1]
    turn = np.bincount(part)[part] > 1
    turn[p.state[inside][p.state[inside] == p.to[inside]]] = True
    fails = np.zeros(p.n, bool)
    fails[p.state[rows[p.to[rows] == -2]]] = True
    turn, fails = turn & shut, fails & alive
    out = {"abstract_states": int(x.max()) + 1, "loops": len(np.unique(x[turn])),
           "wrong_ends": len(np.unique(x[fails])), "lost": float(lost.sum() / alive.sum()),
           "can_loop": float(ds.check(p, good, 2)["never"].sum() / alive.sum())}
    out["bad"] = len(np.unique(x[turn | fails]))
    names = [f["name"] for f in cand.get("phi", [])]

    def say(m: int, r: int) -> dict:
        a = code(train.env, m)[0]
        state = _state(dom, op, m)
        return {"abstract state": f"{names} = {a}", **state,
                "action taken": _action(dom, op, m, r - int(train.first[m]))}
    some, used = [], set()
    count = np.bincount(x[turn], minlength=out["abstract_states"])
    for c in np.argsort(-count, kind="stable"):
        if not count[c] or len(some) == EXAMPLES:
            break
        ways = [w for m in np.flatnonzero(turn & (x == c))[:50] if (w := cycle(p, good, int(m)))]
        way = min(ways, key=len)
        if (key := frozenset(p.state[way].tolist())) not in used:
            used.add(key)
            some.append({"loop": len(way), "states": [say(int(p.state[r]), int(r))
                                                      for r in way[:SHOWN]]})
            if CAUSE:
                some[-1]["cause"] = cause(train, p, x, b, q, way, say)
    count = np.bincount(x[fails], minlength=out["abstract_states"])
    for c in np.argsort(-count, kind="stable"):
        if not count[c] or len(some) == EXAMPLES:
            break
        r = next(int(r) for r in rows if p.to[r] == -2 and fails[p.state[r]]
                 and x[p.state[r]] == c)
        some.append({"loop": 0, "states": [say(int(p.state[r]), r)]})
    return {**out, "examples": some}


def cause(train: gm.Train, p: ds.Problem, x: np.ndarray, b: np.ndarray, q: np.ndarray,
          way: list[int], say) -> list[str]:  # noqa: ANN001
    """Why the policy takes the first action of the loop ``way`` that is not optimal, as a training
    state of the same abstract state: the one in which that abstract action is optimal, the other
    one is not, and the gap between them is largest; if there is none, the one in which the abstract
    action that is optimal in the loop loses the most. Nothing if the two actions are merged."""
    first = train.first
    r = next((int(r) for r in way if not train.row_opt[r]), None)
    if r is None:
        return []
    m = int(p.state[r])
    o = max((k for k in range(first[m], first[m + 1]) if train.row_opt[k]), key=lambda k: q[b[k]])
    if b[o] == b[r]:
        return []
    best = np.maximum.reduceat(train.row_q, first[:-1])
    right, wrong = (-np.inf, -1), (0.0, -1)
    for k in np.flatnonzero(x == x[m]):
        rows = range(first[k], first[k + 1])
        mine, other = ([i for i in rows if b[i] == c] for c in (b[r], b[o]))
        for i in mine:
            if train.row_opt[i] and not any(train.row_opt[j] for j in other):
                loss = best[k] - np.mean([train.row_q[j] for j in other]) if other else 0.0
                right = max(right, (float(loss), i))
        for i in other:
            wrong = max(wrong, (float(best[k] - train.row_q[i]), i))
    i = right[1] if right[1] >= 0 else wrong[1]
    if i < 0:
        return []
    a, c = say(m, r)["action taken"], say(m, o)["action taken"]
    there = say(int(p.state[i]), i)
    act = there.pop("action taken")
    old, how = (a, "optimal, which raises") if right[1] >= 0 else (c, "bad, which lowers")
    same = "" if act == old else f"is the same abstract action as {old} and "
    what = f"{act} {same}is {how} the mean of {old}"
    return [f"Why the agent takes {a} there and not the optimal {c}: over the "
            f"{int((x == x[m]).sum())} training states in this abstract state, the abstract action "
            f"of {a} has mean Q-value {q[b[r]]:.2f} and that of {c} {q[b[o]]:.2f}. One of these "
            f"states is the following. In it, {what}:", json.dumps(there, default=list)]


def reaches(p: ds.Problem, rows: np.ndarray, hit: np.ndarray, start: np.ndarray | None = None
            ) -> np.ndarray:
    """[state] whether some draw of the policy's ``rows`` leads to a row that ``hit`` marks or to a
    state in ``start``."""
    to = p.to[rows]
    inside = (to >= 0) & (to < p.n)
    out = np.zeros(p.n, bool) if start is None else start.copy()
    while True:
        new = out.copy()
        new[p.state[rows[hit | (inside & out[np.clip(to, 0, p.n - 1)])]]] = True
        if (new == out).all():
            return out
        out = new


def cycle(p: ds.Problem, good: np.ndarray, m: int) -> list[int]:
    """The rows of a shortest loop of the policy through state ``m``."""
    first = np.searchsorted(p.state, np.arange(p.n + 1))
    came: dict[int, int] = {}
    todo = deque([m])
    while todo:
        s = todo.popleft()
        for r in range(first[s], first[s + 1]):
            t = int(p.to[r])
            if not good[r] or not 0 <= t < p.n or t in came:
                continue
            came[t] = r
            if t == m:
                way = [r]
                while p.state[way[-1]] != m:
                    way.append(came[int(p.state[way[-1]])])
                return way[::-1]
            todo.append(t)
    return []


def _state(dom: str, op: str, m: int) -> dict:
    train, _ = data(dom, op)
    if dom not in se.OPS:
        return sp._state(train, m)  # noqa: SLF001
    s = train.env.members[m][1]
    opt = train.row_opt[train.first[m]:train.first[m + 1]]
    names = [sl._say(dom, s, a) for a in train.env.act_names[m]]  # noqa: SLF001
    key = train.env.names[m][0]
    return {"P": key[key.index("(") + 1:-1], "s": sl._shown(dom, sl.view(dom, s)),  # noqa: SLF001
            "optimal": [a for a, o in zip(names, opt, strict=True) if o],
            "not optimal": [a for a, o in zip(names, opt, strict=True) if not o]}


def _action(dom: str, op: str, m: int, r: int) -> str:
    train, _ = data(dom, op)
    if dom in se.OPS:
        return sl._say(dom, train.env.members[m][1], train.env.act_names[m][r])  # noqa: SLF001
    x = _state(dom, op, m)
    opt = train.row_opt[train.first[m]:train.first[m + 1]]
    return x["optimal" if opt[r] else "not optimal"][sum(bool(o) == bool(opt[r]) for o in opt[:r])]


# ------------------------------------------------------------------ the prompt
def rank(h: dict) -> tuple:
    """Candidates that pass by abstract states, then the others by "lost", then errors: the rule of
    ``grid_propose.rank`` with the new test."""
    t = h.get("test")
    if t is None:
        return (9,)
    return (0, t["abstract_states"]) if t["bad"] == 0 else (1, t["lost"])


def history(run: Path, dom: str, op: str) -> list[dict]:
    """Every candidate of a run with its test, best first. The tests are kept next to the scores."""
    name, out = pa.tag(dom, op), []
    for f in sorted(run.glob(f"r*/scores_{name}.json")):
        cands = json.loads((f.parent / f"answer_{name}.json").read_text())["candidates"]
        scores = json.loads(f.read_text())
        t = f.with_name(f"no_loops_{name}.json")
        if not t.exists():
            t.write_text(json.dumps([None if "error" in r else judge(dom, op, c)
                                     for c, r in zip(cands, scores, strict=True)],
                                    indent=1, default=str))
        out += [{"round": int(f.parent.name[1:]), "index": i, "cand": c, "result": r, "test": e}
                for i, (c, r, e) in enumerate(zip(cands, scores, json.loads(t.read_text()),
                                                  strict=True))]
    return sorted(out, key=rank)


def swap(text: str, pattern: str, new: str) -> str:
    out, n = re.subn(pattern, lambda _: new, text)
    if n != 1:
        raise ValueError(f"{n} places for {pattern!r}")
    return out


def prompt(dom: str, op: str, run: Path) -> str:
    """The prompt of the pi* loop with the goal, the scores and the examples of this test."""
    text = (sl.prompt if dom in se.OPS else sp.prompt)(dom, op, nf.VERSION, run)
    text = text[:text.index("\nEarlier candidates, best first")]
    text = swap(text, r"Goal: in every abstract state some abstract action must be optimal.*", GOAL)
    text = swap(text, r", \d+ of them unsafe\.", ".")
    text = swap(text, r"it depends on concrete cells or objects, or is not safe\.",
                "it depends on concrete cells or objects.")
    lines = ["", "Earlier candidates, best first (bad = abstract states in which the agent goes "
             "round a loop forever or fails the subtask):"]
    hist = history(run, dom, op)
    for h in hist[:8]:
        t, r, tag = h["test"], h["result"], f"- r{h['round']}c{h['index']}"
        if t is None:
            lines.append(f"{tag}: ERROR {r['error']}")
            continue
        lines.append(
            f"{tag}: state {[f['name'] for f in h['cand'].get('phi', [])]}, action "
            f"{[f['name'] for f in h['cand'].get('psi', [])]}: {t['abstract_states']} states, bad "
            f"{t['bad']}, from {100 * t['lost']:.1f}% of the training states the agent can get "
            f"into a loop forever or fail, mean dev {r['mean_dev']:.3g}" + (
                f"; {100 * r['new']:.1f}% of the states on the largest training maps are in an "
                "abstract state that never occurs on the smaller training maps"
                if "new" in r else ""))
    top = next((h for h in hist if h["test"] and h["test"]["bad"]), None)
    if top:
        lines += ["", f"Loops and failures of candidate r{top['round']}c{top['index']}, the best "
                  "one that has any (for each state: its abstract state, the optimal actions and "
                  "the action that the agent takes):"]
        for e in top["test"]["examples"]:
            n = e["loop"]
            some = f" The first {SHOWN} of its states" if n > SHOWN else " Its states"
            lines.append((f"Loop: after {n} step{'s' * (n > 1)} the agent is back in the first "
                          f"state.{some}, in order:") if n else "Failure: this action fails the "
                         "subtask:")
            lines += [json.dumps(s, default=list) for s in e["states"]] + e.get("cause", [])
    return text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the calls
def calls() -> int:
    return len(list(OUT.glob(f"*/*/{nf.VERSION}/run*/r[23]/reply_*.json")))


def chain(job: tuple) -> str:
    dom, op, n = job
    sd.setup(dom)
    run, name = OUT / dom / op / nf.VERSION / f"run{n}", pa.tag(dom, op)
    try:
        if not (run / "r1").exists():
            shutil.copytree(nf.home("feedback", dom) / dom / op / nf.VERSION / f"run{n}" / "r1",
                            run / "r1")
        for r in (2, 3):
            rd = run / f"r{r}"
            f = rd / f"answer_{name}.json"
            if (rd / f"scores_{name}.json").exists():
                continue
            if not f.exists():
                if calls() >= MOST:
                    raise RuntimeError(f"{MOST} calls are used")
                text = prompt(dom, op, run)
                rd.mkdir(parents=True, exist_ok=True)
                (rd / f"prompt_{name}.txt").write_text(text)
                f.write_text(json.dumps(pa.ask(text, rd, name), indent=1))
            res = [nf.score(dom, op, c) for c in json.loads(f.read_text())["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
        history(run, dom, op)  # the test of round 3
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def run_all(jobs: int) -> None:
    ops = [(d, o) for d in nf.OPS for o in nf.OPS[d]]
    for d, o in ops:
        sd.setup(d)
        nf.ready(d, o)
        data(d, o)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, [(d, o, n) for n in range(5) for d, o in ops]):
            print(line, flush=True)
    print(calls(), "calls", flush=True)


def _judge(j: tuple) -> tuple:
    side, dom, op, n, h = j
    t = judge(dom, op, h["cand"])
    return f"{n}|{op}|{sv.cid(h)}", {k: v for k, v in t.items() if k != "examples"}


def judge_all(dom: str, jobs: int, side: str = "feedback") -> None:
    f = HOME / "test" / side / f"{dom}.json"
    res = sv.read(f)
    sd.setup(dom)
    if dom not in se.OPS:
        same_measures.remember()
    for op in nf.OPS[dom]:
        data(dom, op)
    todo = [(side, dom, op, n, h) for op in nf.OPS[dom] for n in range(5)
            for h in nf.history(side, dom, op, n)
            if nf.works(h) and f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs) as pool:
        for k, r in pool.imap_unordered(_judge, todo):
            res[k] = r
            sv.write(f, res)
    for op in nf.OPS[dom]:
        r = [v for k, v in res.items() if k.split("|")[1] == op]
        print(dom, op, len(r), "candidates,", sum(v["bad"] == 0 for v in r), "pass, lost",
              round(float(np.mean([v["lost"] for v in r])), 3), flush=True)


def table() -> None:
    """Whole task on the fresh maps: which feedback the LLM got (rows) by which test comes before
    the validation maps in the pick (columns)."""
    whole: dict = {}
    for dom in nf.OPS:
        old, new = (sv.read(nf.HOME / f"{t}/{dom}.json") for t in ("test", "test_loops"))
        ids = {**sv.read(nf.HOME / f"test/{dom}_picks.json"),
               **sv.read(nf.HOME / f"test_loops/{dom}_picks.json")}
        if not old or not new:
            print(dom, "is not complete")
            continue
        res = old | new
        sides = ("feedback", "none", "loops")
        for name in (s + mark for mark in ("", "*", "+") for s in sides):
            whole.setdefault(name, {})[dom] = nf.whole(
                res, ids, [f"{name}_{n}" for n in range(5)], dom)
    words = {"none": "none", "feedback": "pi*", "loops": "no loops"}
    print("| Domain | " + " | ".join(
        f"feedback {words[k.rstrip('*+')]}, test "
        f"{'no loops' if k.endswith('+') else 'pi*' if k.endswith('*') else 'none'}"
        for k in whole) + " |\n|" + "---|" * (len(whole) + 1))
    for dom in next(iter(whole.values())):
        print(f"| {dom} | " + " | ".join(f"{nf.middle(w[dom]):.3f}" for w in whole.values()) + " |")
    print("| mean | " + " | ".join(
        f"{np.mean([nf.middle(x) for x in w.values()]):.3f}" for w in whole.values()) + " |")
    for a, b in (("loops", "feedback"), ("loops", "none"), ("feedback", "none"),
                 ("loops+", "feedback*"), ("feedback+", "feedback*"), ("feedback+", "feedback"),
                 ("feedback*", "feedback")):
        print(f"{a} minus {b}: " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*nf.both(
            [[x - y for x, y in zip(whole[a][d], whole[b][d], strict=True)] for d in whole[a]])))


def strict() -> None:
    """Only candidates that pass the test are validated or tested (Nick, Dec 31, 03:41 UTC): a run
    with an operator without one has failed. The other runs' picks are those of "+"."""
    sides = ("none", "feedback", "loops")
    print("| Domain | " + " | ".join(f"{w}: complete runs | {w}: whole task" for w in (
        "no feedback", "pi*", "no loops")) + " |\n|" + "---|" * 7)
    means: dict = {s: [] for s in sides}
    for dom in nf.OPS:
        res, ids = ({**sv.read(nf.HOME / f"test/{dom}{x}.json"),
                     **sv.read(nf.HOME / f"test_loops/{dom}{x}.json")} for x in ("", "_picks"))
        cells = []
        for side in sides:
            t = sv.read(HOME / "test" / side / f"{dom}.json")
            full = [n for n in range(5) if all(any(
                r["bad"] == 0 for k, r in t.items() if k.startswith(f"{n}|{op}|"))
                for op in nf.OPS[dom])]
            means[side].append(sum(nf.middle(nf.whole(res, ids, [f"{side}+_{n}"], dom))
                                   for n in full) / 5)
            cells += [f"{len(full)}/5", f"{means[side][-1]:.3f}"]
        print(f"| {dom} | " + " | ".join(cells) + " |")
    print("| mean | " + " | ".join(f" | {np.mean(means[s]):.3f}" for s in sides) + " |")


def begun(dom: str) -> dict[str, bool]:
    """run|operator|candidate -> whether the policy gets into no loop and no failure from the
    training states in which a training plan begins the operator (Nick, Dec 31, 05:21 UTC). Taxi:
    every training state, the stricter test. The five domains that ``learning_rate/loop_free.py`` of
    the larger-maps study tested come from there (``plan_starts/shared.json``)."""
    every = sv.read(HOME / "test/feedback" / f"{dom}.json")
    if dom == "taxi":
        return {k: r["bad"] == 0 for k, r in every.items()}
    if dom != "office":
        return {k.split("|", 1)[1]: r["plan_starts"] == 0 for k, r in sv.read(
            HOME / "plan_starts/shared.json").items() if k.startswith(dom + "|")}
    f, out = HOME / "plan_starts" / f"{dom}.json", {}
    if f.exists():
        return sv.read(f)
    sd.setup(dom)
    for op in nf.OPS[dom]:
        train, p = data(dom, op)
        plan = np.zeros(train.n, bool)
        plan[list(train.episodes())] = True
        for n in range(5):
            for h in filter(nf.works, nf.history("feedback", dom, op, n)):
                x, b = gl.groups(train, sp.gp.candidate_code(h["cand"]))
                q = np.round(np.bincount(b, weights=train.row_q) / np.bincount(b), 9)
                top = np.full(train.n, -np.inf)
                np.maximum.at(top, train.row_m, q[b])
                alive, rows = p.dist[:p.n] < ds.DEAD, np.flatnonzero(q[b] == top[train.row_m])
                shut = ~reaches(p, rows, (p.to[rows] == -1) | (p.to[rows] >= p.n)) & alive
                lost = (reaches(p, rows, p.to[rows] == -2, shut) | shut) & alive
                k = f"{n}|{op}|{sv.cid(h)}"
                if abs(lost.sum() / alive.sum() - every[k]["lost"]) > 1e-9:
                    raise RuntimeError(f"{k}: not the share of the main test")
                out[k] = not lost[plan].any()
    sv.write(f, out)
    return out


def plan_picks(dom: str) -> dict[int, dict[str, dict] | None]:
    """Of the candidates that pass ``begun``: highest success on the validation maps, then the
    fewest abstract states, then the earlier one. None: an operator has none, the run failed."""
    ok, val, out = begun(dom), nf.shares("feedback", dom), {}
    size = sv.read(HOME / "test/feedback" / f"{dom}.json")
    for n in range(5):
        got = {}
        for op in nf.OPS[dom]:
            hs = [(-round(val[k]["done"], 2), size[k]["abstract_states"], h["round"], h["index"], h)
                  for h in nf.history("feedback", dom, op, n)
                  if nf.works(h) and ok[k := f"{n}|{op}|{sv.cid(h)}"]]
            if hs:
                got[op] = min(hs, key=lambda x: x[:4])[4]
        out[n] = got if len(got) == len(nf.OPS[dom]) else None
    return out


def plan_table() -> None:
    """The current pick next to the picks of ``plan_picks``; a run that is not complete counts 0."""
    print("| Domain | current pick | complete runs | loop-free from plan starts | same runs, "
          "current pick |\n|---|---|---|---|---|")
    means = []
    for dom in nf.OPS:
        (res, ids), (res2, ids2) = ([sv.read(nf.HOME / f"{t}/{dom}{x}.json")
                                     for x in ("", "_picks")] for t in ("test", "test_plans"))
        full = [n for n in range(5) if f"plans_{n}" in ids2]
        tests = sum(k.startswith(ids["feedback_0"] + "|") for k in res)
        if any(sum(k.startswith(ids2[f"plans_{n}"] + "|") for k in res2) < tests for n in full):
            print(f"| {dom} | not scored completely |")
            continue
        now = [nf.middle(nf.whole(res, ids, [f"feedback_{n}"], dom)) for n in range(5)]
        got = [nf.middle(nf.whole(res2, ids2, [f"plans_{n}"], dom)) for n in full]
        means.append((np.mean(now), sum(got) / 5))
        print(f"| {dom} | {means[-1][0]:.3f} | {len(full)}/5 | {means[-1][1]:.3f} | "
              + (f"{np.mean(got):.3f} against {np.mean([now[n] for n in full]):.3f}" if full
                 else "") + " |")
    print("| mean | " + " |  | ".join(f"{x:.3f}" for x in np.mean(means, 0)) + " |  |")


def sizes() -> None:
    """The picks (validation maps only) on the training data, mean over runs per operator: abstract
    states, share of states from which the policy surely reaches the end, and in how many runs one
    of the 12 candidates does so from every state, with the fewest abstract states among those."""
    print("| Operator | Feedback | Abstract states | Reaches the end | Runs with a candidate that "
          "always does | Its fewest abstract states |\n|---|---|---|---|---|---|")
    for dom in nf.OPS:
        for side, word in (("none", "none"), ("feedback", "pi*"), ("loops", "no loops")):
            test = sv.read(HOME / "test" / side / f"{dom}.json")
            if not test or (side == "loops" and not (nf.HOME / f"validation_loops/{dom}.json"
                                                     ).exists()):
                continue
            got = nf.picks(side, dom)
            for op in nf.OPS[dom]:
                mine = [test[f"{n}|{op}|{sv.cid(p[op])}"] for n, p in got.items() if p]
                least = [min((r["abstract_states"] for k, r in test.items()
                              if k.startswith(f"{n}|{op}|") and not r["bad"]), default=None)
                         for n in range(5)]
                least = [x for x in least if x is not None]
                print(f"| {dom} {op} | {word} | {np.mean([r['abstract_states'] for r in mine]):.0f}"
                      f" | {1 - np.mean([r['lost'] for r in mine]):.3f} | {len(least)}/5 | "
                      f"{np.mean(least) if least else float('nan'):.0f} |")


def main(argv: list[str]) -> int:
    if not nf.gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    if argv[0] == "run":
        run_all(int(argv[1]) if len(argv) > 1 else 2)
    elif argv[0] == "table":
        nf.MARK = "|twice" if "twice" in argv else ""
        table()
    elif argv[0] == "sizes":
        sizes()
    elif argv[0] == "strict":
        strict()
    elif argv[0] == "plans":
        plan_table()
    elif argv[0] == "judge":
        judge_all(argv[1], int(argv[2]) if len(argv) > 2 else 4, *argv[3:])
    else:
        dom, op, n = argv[1:]
        sd.setup(dom)
        old = nf.home("feedback", dom) / dom / op / nf.VERSION / f"run{n}"
        tmp = HOME / f"show_{dom}_{op}_{n}"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(old / "r1", tmp / "r1")
        same = (sl.prompt if dom in se.OPS else sp.prompt)(dom, op, nf.VERSION, tmp)
        saved = (old / "r2" / f"prompt_{pa.tag(dom, op)}.txt").read_text()
        print("the pi* prompt is the saved one:", same.strip() == saved.strip())
        print(prompt(dom, op, tmp))
        shutil.rmtree(tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
