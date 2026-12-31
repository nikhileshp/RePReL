"""Edit the best candidate instead of writing new ones (results/studies/edit_best/PLAN.md): Box
World's unlock, ten runs, three sides that share round 1.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_edit check           # the saved prompts come out again, no LLM
    python -m reprel.rddl.same_edit show RUN ROUND  # the prompt of "edit" on a saved run, no LLM
    python -m reprel.rddl.same_edit run [jobs]      # at most 45 Haiku calls, repeats included
    python -m reprel.rddl.same_edit validate [jobs]
    python -m reprel.rddl.same_edit table

Sides: "edit" shows the code of the best candidate, its loops and earlier counterexamples that it
solves, and asks for one change; "loops" is ``same_no_loops``; "fresh" asks round 1's prompt again.
Runs 0 to 4 are the saved ones (only "edit" is new there), runs 5 to 9 are new on every side.
"""

from __future__ import annotations

import ast
import fcntl
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import goal_reaching as gl
from . import prompt_ablation as pa
from . import same_exact as se
from . import same_no_feedback as nf
from . import same_no_loops as nl
from . import same_validate as sv
from . import same_validate_exact as sx

DOM, OP, NAME, MOST = "boxworld", "unlock", pa.tag("boxworld", "unlock"), 45
HOME = Path("results/studies/edit_best")
OUT = HOME / "proposals"
SIDES, OLD, NEW = ("edit", "loops", "fresh"), range(5), range(5, 10)
KEEP = 3  # earlier counterexamples that are shown
RUN = f"{DOM}/{OP}/{nf.VERSION}/run"


def folder(side: str, n: int) -> Path:
    if n in OLD and side == "loops":
        return nl.OUT / f"{RUN}{n}"
    if n in OLD and side == "fresh":
        return nf.OUT / f"{RUN}{n}"
    return OUT / side / f"{RUN}{n}"


# ------------------------------------------------------------------ the best and its edits
def lost(cand: dict) -> tuple[np.ndarray, np.ndarray]:
    """[state] whether the policy can loop forever or fail from it, and [row] the policy, as in
    ``same_no_loops.judge``."""
    train, p = nl.data(DOM, OP)
    _, b = gl.groups(train, se.llm_code(DOM, cand))
    q = np.round(np.bincount(b, weights=train.row_q) / np.bincount(b), 9)
    top = np.full(train.n, -np.inf)
    np.maximum.at(top, train.row_m, q[b])
    good = q[b] == top[train.row_m]
    alive = p.dist[:p.n] < nl.ds.DEAD
    rows = np.flatnonzero(good)
    shut = ~nl.reaches(p, rows, (p.to[rows] == -1) | (p.to[rows] >= p.n)) & alive
    return (nl.reaches(p, rows, p.to[rows] == -2, shut) | shut) & alive, good


def feature(code: str) -> str:
    """A feature's code without its name, comments and layout."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    for f in tree.body:
        if isinstance(f, ast.FunctionDef):
            f.name = "f"
    return ast.unparse(tree)


def changes(old: dict, new: dict) -> int:
    """Features that were added, removed or replaced."""
    n = 0
    for part in ("phi", "psi"):
        a, b = ([feature(f["code"]) for f in c.get(part, [])] for c in (old, new))
        for f in list(a):
            if f in b:
                a.remove(f)
                b.remove(f)
        n += max(len(a), len(b))
    return n


INDEX: dict = {}


def state_of(shown: dict) -> int:
    """The training state that an example shows."""
    if not INDEX:
        train, _ = nl.data(DOM, OP)
        for m in range(train.n):
            INDEX.setdefault(key(nl._state(DOM, OP, m)), m)  # noqa: SLF001
    return INDEX[key(shown)]


def key(x: dict) -> str:
    return json.dumps({k: x[k] for k in ("P", "s", "optimal", "not optimal")}, default=list,
                      sort_keys=True)


def best(run: Path, before: int) -> tuple[dict, list[int], list[dict]]:
    """The best candidate of the rounds before ``before``, the states of earlier counterexamples
    that it solves, and every earlier candidate."""
    hist = [h for h in nl.history(run, DOM, OP) if h["round"] < before]
    ok = []
    for h in hist:
        f = run / f"r{h['round']}" / f"rejected_{NAME}.json"
        if h["test"] and not (f.exists() and json.loads(f.read_text())[h["index"]]):
            ok.append(h)
    top = min(ok, key=lambda h: (h["test"]["lost"], h["test"]["abstract_states"], h["round"],
                                 h["index"]))
    bad, _ = lost(top["cand"])
    seen: list[int] = []
    for h in sorted(hist, key=lambda h: (-h["round"], h["index"])):
        for e in (h["test"] or {"examples": []})["examples"]:
            m = state_of(e["states"][0])
            if not bad[m] and m not in seen:
                seen.append(m)
    return top, seen, hist


def rejected(top: dict, solved: list[int], cand: dict, result: dict) -> str:
    """Why a version may not become the best or the pick ("" = it may)."""
    if "error" in result:
        return "error"
    if (n := changes(top["cand"], cand)) != 1:
        return "copy" if n == 0 else f"{n} changes"
    return "old counterexample" if lost(cand)[0][solved].any() else ""


def prompt(run: Path, r: int) -> str:
    top, solved, _ = best(run, r)
    text = nl.prompt(DOM, OP, run)
    text = text[:text.index("\nEarlier candidates, best first")]
    t, c = top["test"], top["cand"]
    lines = [
        "", "The best candidate so far, with its code:",
        json.dumps({k: [{"name": f["name"], "code": f["code"]} for f in c.get(k, [])]
                    for k in ("phi", "psi")}, indent=1),
        f"It has {t['abstract_states']} abstract states. From {100 * t['lost']:.1f}% of the "
        "training states the agent can get into a loop forever or fail."]
    if t["bad"]:
        lines += ["", "Its loops and failures (for each state: its abstract state, the optimal "
                  "actions and the action that the agent takes):"]
        for e in t["examples"]:
            n = e["loop"]
            some = f" The first {nl.SHOWN} of its states" if n > nl.SHOWN else " Its states"
            lines.append((f"Loop: after {n} step{'s' * (n > 1)} the agent is back in the first "
                          f"state.{some}, in order:") if n else "Failure: this action fails the "
                         "subtask:")
            lines += [json.dumps(s, default=list) for s in e["states"]]
    if solved:
        train, _ = nl.data(DOM, OP)
        code, (_, good) = se.llm_code(DOM, c), lost(c)
        names = [f["name"] for f in c.get("phi", [])]
        lines += ["", "Earlier candidates got into a loop or failed from the following states. The "
                  "best candidate reaches the end from them, and this must stay so:"]
        for m in solved[:KEEP]:
            a = next(i for i in range(train.first[m], train.first[m + 1]) if good[i])
            lines.append(json.dumps({
                "abstract state": f"{names} = {code(train.env, m)[0]}",
                **nl._state(DOM, OP, m),  # noqa: SLF001
                "action taken": nl._action(DOM, OP, m, a - int(train.first[m]))},  # noqa: SLF001
                default=list))
    lines += ["", (
        "Improve this candidate: remove its loops and failures and keep what works."
        if t["bad"] else "It has no loop or failure left on the training data. Make a change that "
        "could help on the larger test maps and does not bring a loop or a failure back.")
        + " Each of your 4 candidates is this candidate with exactly one change: one state feature "
        "or action feature is added, replaced or removed. Copy the name and the code of every "
        "other feature word for word, and give each candidate in full. The 4 changes must differ."]
    return text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the calls
def calls() -> int:
    return len(list(OUT.rglob("reply_*.json")))


def ask(text: str, rd: Path) -> dict:
    """``prompt_ablation.ask``, but every attempt first takes one of the ``MOST`` calls."""
    for attempt in range(1, 5):
        out = rd / f"reply_{NAME}_a{attempt}.json"
        if out.exists():
            continue
        with (HOME / "calls.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if calls() >= MOST:
                raise RuntimeError(f"{MOST} calls are used")
            out.touch()
        try:
            with tempfile.TemporaryDirectory() as empty:
                p = subprocess.run([*pa.ASK, "--output-format", "json"], input=text, text=True,
                                   capture_output=True, cwd=empty, timeout=900)
            out.write_text(p.stdout or p.stderr)
            return pa.parse(json.loads(p.stdout)["result"])
        except (ValueError, KeyError, SyntaxError, TypeError, AttributeError,
                subprocess.TimeoutExpired) as e:
            print(f"{rd} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(20 * attempt)
    raise RuntimeError("no valid answer in 4 attempts")


def one(rd: Path, text: str) -> None:
    """Asks ``text`` and scores the answer, unless that was done."""
    f = rd / f"answer_{NAME}.json"
    if not f.exists():
        rd.mkdir(parents=True, exist_ok=True)
        (rd / f"prompt_{NAME}.txt").write_text(text)
        f.write_text(json.dumps(ask(text, rd), indent=1))
    if not (rd / f"scores_{NAME}.json").exists():
        res = [nf.score(DOM, OP, c) for c in json.loads(f.read_text())["candidates"]]
        (rd / f"scores_{NAME}.json").write_text(json.dumps(res, indent=1, default=list))


def done(rd: Path) -> bool:
    return (rd / f"answer_{NAME}.json").exists()


def chain(job: tuple[str, int]) -> str:
    side, n = job
    run = folder(side, n)
    try:
        if not (run / "r1").exists():
            start = folder("loops", n) if n in OLD else OUT / "first" / f"{RUN}{n}"
            shutil.copytree(start / "r1", run / "r1",
                            ignore=shutil.ignore_patterns("reply_*"))
        for r in (2, 3):
            rd = run / f"r{r}"
            if side == "fresh":
                one(rd, (run / "r1" / f"prompt_{NAME}.txt").read_text())
            elif side == "loops":
                one(rd, nl.prompt(DOM, OP, run) if not done(rd) else "")
            else:
                one(rd, prompt(run, r) if not done(rd) else "")
                f = rd / f"rejected_{NAME}.json"
                if not f.exists():
                    top, solved, _ = best(run, r)
                    cs, rs = (json.loads((rd / f"{x}_{NAME}.json").read_text())
                              for x in ("answer", "scores"))
                    f.write_text(json.dumps([rejected(top, solved, c, s) for c, s in zip(
                        cs["candidates"], rs, strict=True)]))
        nl.history(run, DOM, OP)  # the test of round 3
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def first(n: int) -> str:
    text = (folder("fresh", 0) / "r1" / f"prompt_{NAME}.txt").read_text()
    try:
        one(OUT / "first" / f"{RUN}{n}" / "r1", text)
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"round 1 of run {n} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"round 1 of run {n} ok"


def ready() -> None:
    nl.sd.setup(DOM)
    nf.ready(DOM, OP)
    nl.data(DOM, OP)


def run(jobs: int) -> None:
    ready()
    check()
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(first, NEW):
            print(line, flush=True)
        todo = [("edit", n) for n in (*OLD, *NEW)] + [(s, n) for s in SIDES[1:] for n in NEW]
        for line in pool.imap_unordered(chain, todo):
            print(line, flush=True)
    print(calls(), "calls", flush=True)


def check() -> None:
    """The prompts of the controls are the saved ones."""
    old = [(folder("fresh", n) / f"r{r}" / f"prompt_{NAME}.txt").read_text()
           for n in OLD for r in (1, 2, 3)]
    if len({x.strip() for x in old}) != 1:
        raise ValueError("the saved prompts of round 1 differ")
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = HOME / "check"
    for n in OLD:
        for r in (2, 3):
            shutil.rmtree(tmp, ignore_errors=True)
            for k in range(1, r):
                shutil.copytree(folder("loops", n) / f"r{k}", tmp / f"r{k}")
            saved = (folder("loops", n) / f"r{r}" / f"prompt_{NAME}.txt").read_text()
            same = nl.prompt(DOM, OP, tmp).strip() == saved.strip()
            shutil.rmtree(tmp)
            if not same:
                raise ValueError(f"the prompt of run {n}, round {r}, is not the saved one")
    print("the 15 fresh and 10 no-loops prompts are the saved ones", flush=True)


# ------------------------------------------------------------------ validation and the table
def validate(jobs: int) -> None:
    f = HOME / "validation.json"
    res = sv.read(f)
    if " " not in sx.SET[DOM]:
        raise SystemExit("set BOXWORLD_NEW=1, as for the saved candidates")
    sx.setup(DOM, nf.VERSION, sx.SET[DOM])
    env = sx.TASK.env[OP]
    nf.CASES[OP] = env, sx.starts(env), sx.TASK.horizon
    todo = [(f"{s}|{n}|{sv.cid(h)}", h) for s in SIDES for n in (*OLD, *NEW)
            for h in hist(s, n) if nf.works(h)]
    todo = [(k, h) for k, h in todo if k not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
        for (k, _), (_, r) in zip(todo, pool.imap(nf._validate, [  # noqa: SLF001
                (DOM, 0, OP, h) for _, h in todo]), strict=True):
            res[k] = r
            sv.write(f, res)
    print(len(res), "candidates", flush=True)


def hist(side: str, n: int) -> list[dict]:
    d = folder(side, n)
    return nl.history(d, DOM, OP) if (d / "r3" / f"scores_{NAME}.json").exists() else []


def table() -> None:
    val = sv.read(HOME / "validation.json")
    runs = [n for n in (*OLD, *NEW) if all(hist(s, n) for s in SIDES)]
    print("complete runs", runs, "of 10;", calls(), "calls")
    mean, copies = {}, 0
    for s in SIDES:
        for n in runs:
            why = {r: json.loads((folder(s, n) / f"r{r}" / f"rejected_{NAME}.json").read_text())
                   if s == "edit" else [""] * 4 for r in (2, 3)}
            for r in (1, 2, 3):
                got = []
                for h in hist(s, n):
                    if h["round"] == r:
                        copy = r > 1 and why[r][h["index"]] == "copy"
                        copies += copy
                        got.append(0.0 if copy or not nf.works(h)
                                   else val[f"{s}|{n}|{sv.cid(h)}"]["done"])
                mean[s, n, r] = float(np.mean(got))
    print("| Side | round 1 | round 2 | round 3 | without loops, rounds 1 to 3 | pick |\n"
          "|---|---|---|---|---|---|")
    for s in SIDES:
        free = [sum(bool(h["test"]) and h["test"]["bad"] == 0 for n in runs for h in hist(s, n)
                    if h["round"] == r) for r in (1, 2, 3)]
        pick = []
        for n in runs:
            f = {r: folder(s, n) / f"r{r}" / f"rejected_{NAME}.json" for r in (1, 2, 3)}
            pick.append(max(round(val[f"{s}|{n}|{sv.cid(h)}"]["done"], 2) for h in hist(s, n)
                            if nf.works(h) and not (f[h["round"]].exists() and json.loads(
                                f[h["round"]].read_text())[h["index"]])))
        print(f"| {s} | " + " | ".join(f"{np.mean([mean[s, n, r] for n in runs]):.3f}"
                                       for r in (1, 2, 3)) + f" | {free} of {4 * len(runs)} | "
              f"{np.mean(pick):.3f} |")
    rng = np.random.default_rng(0)
    for name, some in (("all runs", runs), ("new runs", [n for n in runs if n in NEW])):
        for s in SIDES[1:]:
            d = np.array([mean["edit", n, 3] - mean[s, n, 3] for n in some])
            lo, hi = np.percentile(d[rng.integers(0, len(d), (20_000, len(d)))].mean(1),
                                   [2.5, 97.5])
            print(f"{name}, round 3: edit minus {s} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  + (f"; condition {'met' if d.mean() >= .1 and lo > 0 else 'not met'}"
                     if some is runs else ""), np.round(d, 2).tolist())
    why = [w or "kept" for n in runs for r in (2, 3) for w in json.loads(
        (folder("edit", n) / f"r{r}" / f"rejected_{NAME}.json").read_text())]
    print("edits:", {w: why.count(w) for w in sorted(set(why))}, "; copies count as 0:", copies)


def main(cmd: str, *a: str) -> int:
    if cmd == "show":
        ready()
        print(prompt(folder("loops", int(a[0])), int(a[1])))
    elif cmd == "check":
        ready()
        check()
    elif cmd == "table":
        table()
    else:
        {"run": run, "validate": validate}[cmd](int(a[0]) if a else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
