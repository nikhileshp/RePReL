"""Only candidates without a loop on the training maps reach validation and test; for "around" the
LLM is asked again where a run has none (PLAN.md, tenth addendum).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/loop_free.py judge VERSION [DOMAIN]  # test/VERSION.json
    python results/studies/learning_rate/loop_free.py starts VERSION [DOMAIN]   # test/..._starts
    python results/studies/learning_rate/loop_free.py same              # the saved prompts again?
    python results/studies/learning_rate/loop_free.py show DOMAIN OP RUN   # prompt of round 4
    python results/studies/learning_rate/loop_free.py ask [jobs]        # at most 42 Haiku calls
    python results/studies/learning_rate/loop_free.py picks DOMAIN VERSION [starts|plans]
    python results/studies/learning_rate/loop_free.py passing           # validation: pass, fail
    python results/studies/learning_rate/loop_free.py count [starts|plans]
"""

from __future__ import annotations

import fcntl
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import new_maps as nm
import numpy as np

from reprel.rddl import d2l_slack as ds
from reprel.rddl import goal_reaching as gl
from reprel.rddl import grid_domains as gd
from reprel.rddl import prompt_ablation as pa
from reprel.rddl import same_d2l_slack as sd
from reprel.rddl import same_exact as se
from reprel.rddl import same_measures
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_no_loops as nl
from reprel.rddl import same_planar as sl
from reprel.rddl import same_prompt as sp
from reprel.rddl import same_validate as sv

OUT = nm.HOME / "loop_free"
NEW, MOST, LAST = OUT / "proposals", 42, 6
LATER = False  # whether rounds 4 to 6 also count in the tests "starts" and "plans" (``both.py``)
DOMAINS = ("minigrid", "dungeon", "craftworld", "goldminer", "boxworld")
CASES = {("minigrid", "reach"): (0, 1, 2, 3, 4), ("goldminer", "mine"): (0, 1, 2, 3, 4),
         ("goldminer", "get"): (1, 2, 3), ("dungeon", "get_key_in_door"): (0,)}


def use(version: str, dom: str) -> None:
    """The version everywhere: the facts, the prompts and the folders. One domain at a time."""
    sd.V = nf.VERSION = nm.base.V = version
    sd.setup(dom)


def saved(dom: str, op: str, n: int) -> Path:
    return nf.home("feedback", dom) / dom / op / nf.VERSION / f"run{n}"


def history(dom: str, op: str, n: int) -> list[dict]:
    """The candidates of a run that work: rounds 1 to 3, and the new ones for "around"."""
    out = [h for h in nf.history("feedback", dom, op, n) if nf.works(h)]
    if nf.VERSION == "around" or LATER:
        out += [h for h in pa.history(NEW, dom, op, nf.VERSION, n)
                if nf.works(h) and h["round"] > 3]
    return out


# ------------------------------------------------------------------ the test
def judge(version: str, only: str = "") -> None:
    f = OUT / "test" / f"{version}.json"
    res = sv.read(f)
    for dom in (only,) if only else DOMAINS:
        use(version, dom)
        if dom not in se.OPS:
            same_measures.remember()
        for op in nf.OPS[dom]:
            free = []
            for n in range(5):
                hs = history(dom, op, n)
                for h in hs:
                    k = f"{dom}|{n}|{op}|{sv.cid(h)}"
                    if k not in res:
                        t = nl.judge(dom, op, h["cand"])
                        res[k] = {x: y for x, y in t.items() if x != "examples"}
                free.append(sum(res[f"{dom}|{n}|{op}|{sv.cid(h)}"]["bad"] == 0 for h in hs))
            sv.write(f, res)
            print(version, dom, op, "loop-free candidates per run", free, flush=True)


def begins(dom: str, op: str) -> tuple[np.ndarray, np.ndarray]:
    """[training state] whether the operator starts in it: in one of its training instances, and
    where a plan for the whole task began it (reported only). Box World: every state."""
    train, _ = nl.data(dom, op)
    if dom in se.OPS:
        return np.ones(train.n, bool), np.ones(train.n, bool)

    def key(env: gd.Env, m: int) -> tuple:
        return env.members[m][1], tuple(sorted(env.binding(m).items()))
    env = gd.Env(gd.grid(dom), op, gd.grid(dom).instances(op, "train"))
    here = {key(env, m) for m in env.starts}
    plan = np.zeros(train.n, bool)
    plan[list(train.episodes())] = True
    return np.array([key(train.env, m) in here for m in range(train.n)]), plan


def lost(dom: str, op: str, cand: dict) -> np.ndarray:
    """[training state] whether the policy can get from it into a loop that it never leaves, or
    fail: "lost" of ``same_no_loops.judge``, whose steps these are, per state."""
    train, p = nl.data(dom, op)
    code = se.llm_code(dom, cand) if dom in se.OPS else sp.gp.candidate_code(cand)
    x, b = gl.groups(train, code)
    q = np.round(np.bincount(b, weights=train.row_q) / np.bincount(b), 9)
    top = np.full(train.n, -np.inf)
    np.maximum.at(top, train.row_m, q[b])
    alive, rows = p.dist[:p.n] < ds.DEAD, np.flatnonzero(q[b] == top[train.row_m])
    shut = ~nl.reaches(p, rows, (p.to[rows] == -1) | (p.to[rows] >= p.n)) & alive
    return (nl.reaches(p, rows, p.to[rows] == -2, shut) | shut) & alive


def starts(version: str, only: str = "") -> None:
    """The tests "starts only" and "plan starts": the same share over other states."""
    whole = json.loads((OUT / "test" / f"{version}.json").read_text())
    res = sv.read(OUT / "test" / f"{version}_starts.json") if only else {}
    for dom in (only,) if only else DOMAINS:
        use(version, dom)
        if dom not in se.OPS:
            same_measures.remember()
        for op in nf.OPS[dom]:
            (here, plan), free = begins(dom, op), []
            for n in range(5):
                keys = []
                for h in history(dom, op, n):
                    if h["round"] > 3 and not LATER:
                        continue
                    k, bad = f"{dom}|{n}|{op}|{sv.cid(h)}", lost(dom, op, h["cand"])
                    if abs(bad.sum() / whole[k]["lost"] - len(bad)) > 1e-6 * len(bad) \
                            if whole[k]["lost"] else bad.any():
                        raise RuntimeError(f"{k}: not the share of the main test")
                    res[k] = {"bad": float(bad[here].mean()), "plan_starts": float(
                        bad[plan].mean()), "every_state": whole[k]["bad"]}
                    keys.append(k)
                free.append([sum(res[k][w] == 0 for k in keys)
                             for w in ("every_state", "bad", "plan_starts")])
            print(dom, op, int(here.sum()), "starts,", int(plan.sum()), "starts in plans, of",
                  len(here), "| passing per run [every state, starts, starts in plans]", free,
                  flush=True)
    sv.write(OUT / "test" / f"{version}_starts.json", res)


def free(dom: str, op: str, n: int, test: str = "") -> list[dict]:
    """The candidates of a run that pass, in the order they were proposed. ``test``: "" = no loop
    from any training state, "starts" = from the starts of the operator's training instances,
    "plans" = from where the training plans begin it."""
    name = f"{nf.VERSION}_starts" if test else nf.VERSION
    what = "plan_starts" if test == "plans" else "bad"
    t = json.loads((OUT / "test" / f"{name}.json").read_text())
    return [h for h in history(dom, op, n) if not (test and h["round"] > 3 and not LATER)
            and t[f"{dom}|{n}|{op}|{sv.cid(h)}"][what] == 0]


# ------------------------------------------------------------------ the calls
def same() -> None:
    """With the version set here, the prompts of round 3 must be the saved ones."""
    for (dom, op), runs in CASES.items():
        use("around", dom)
        nf.ready(dom, op)
        name = pa.tag(dom, op)
        for n in runs:
            run = saved(dom, op, n)
            with tempfile.TemporaryDirectory() as d:
                for r in ("r1", "r2"):
                    shutil.copytree(run / r, Path(d) / r)
                make = sl.prompt if dom in se.OPS else sp.prompt
                got = make(dom, op, nf.VERSION, Path(d))
            old = (run / "r3" / f"prompt_{name}.txt").read_text()
            print("PROMPT", got.strip() == old.strip(), dom, op, n, flush=True)


def copy(dom: str, op: str, n: int, new: Path) -> Path:
    run = new / dom / op / nf.VERSION / f"run{n}"
    for r in ("r1", "r2", "r3"):
        if not (run / r).exists():
            shutil.copytree(saved(dom, op, n) / r, run / r)
    return run


def ask(text: str, rd: Path, name: str) -> dict:
    """One answer. Every call counts, also one without a usable answer."""
    for attempt in range(1, 5):
        with (NEW / "calls.txt").open("a+") as h:
            fcntl.flock(h, fcntl.LOCK_EX)
            h.seek(0)
            if len(h.readlines()) >= MOST:
                raise RuntimeError(f"{MOST} calls are used")
            h.write(f"{rd.relative_to(NEW)} {name} {attempt}\n")
        with tempfile.TemporaryDirectory() as empty:
            try:
                p = subprocess.run([*pa.ASK, "--output-format", "json"], input=text, text=True,
                                   capture_output=True, cwd=empty, timeout=900)
                (rd / f"reply_{name}_a{attempt}.json").write_text(p.stdout or p.stderr)
                return pa.parse(json.loads(p.stdout)["result"])
            except (ValueError, KeyError, SyntaxError, TypeError, AttributeError,
                    subprocess.TimeoutExpired) as e:
                print(f"{rd} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    raise RuntimeError("no usable answer in 4 calls")


def chain(job: tuple) -> str:
    dom, op, n = job
    use("around", dom)
    name = pa.tag(dom, op)
    try:
        run, found = copy(dom, op, n, NEW), []
        for r in range(4, LAST + 1):
            rd = run / f"r{r}"
            f = rd / f"answer_{name}.json"
            if not f.exists():
                text = nl.prompt(dom, op, run)  # tests the earlier rounds
                rd.mkdir(parents=True, exist_ok=True)
                (rd / f"prompt_{name}.txt").write_text(text)
                f.write_text(json.dumps(ask(text, rd, name), indent=1))
            res = [nf.score(dom, op, c) for c in json.loads(f.read_text())["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
            tests = [h["test"] for h in nl.history(run, dom, op) if h["round"] == r]
            found.append([None if t is None else (t["bad"], round(t["lost"], 3)) for t in tests])
            if any(t and t["bad"] == 0 for t in tests):
                return f"FOUND {dom} {op} run {n} in round {r}: {found}"
    except Exception as e:  # noqa: BLE001 - the other cases go on
        return f"FAILED {dom} {op} run {n}: {type(e).__name__}: {str(e)[:300]}"
    return f"NONE {dom} {op} run {n}: {found}"


def ask_all(jobs: int) -> None:
    NEW.mkdir(parents=True, exist_ok=True)
    for dom, op in CASES:
        use("around", dom)
        nf.ready(dom, op)
        nl.data(dom, op)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, [(*k, n) for k, runs in CASES.items()
                                                for n in runs], chunksize=1):
            print(line, flush=True)
    print(len((NEW / "calls.txt").read_text().splitlines()), "calls", flush=True)


# ------------------------------------------------------------------ the picks
def picks(dom: str, version: str, test: str = "") -> None:
    """Of the loop-free candidates: highest validation success (two decimals), then the fewest
    abstract states, then the earlier one. "no_validation": without the first step. None: the run
    has no loop-free candidate for this operator and fails."""
    use(version, dom)
    f = nm.HOME / "around" / f"picks_{dom}_{version}.json"  # rounds 1 to 3, sixth addendum
    val = sv.read(f).get("validation", {}) if f.exists() else {}
    for g in sorted(OUT.glob(f"picks_{dom}_{version}*.json")):
        val |= sv.read(g)["validation"]
    nm.sd.candidates = lambda _: {}
    nm.setup(dom)
    nm.cases(dom)
    out: dict = {"picks": {}, "no_validation": {}, "validation": {}}
    for n in range(5):
        for kind in ("picks", "no_validation"):
            out[kind][n] = {}
        for op in nf.OPS[dom]:
            hs = free(dom, op, n, test)
            for h in hs:
                k = f"{n}|{op}|{sv.cid(h)}"
                nm.wait_for_memory()
                out["validation"][k] = val.get(k) or nm._alone(  # noqa: SLF001
                    (dom, "llm", n, op, sv.cid(h), h))[-1]
            few = {sv.cid(h): h["result"]["abstract_states"] for h in hs}
            out["no_validation"][n][op] = min(few, key=few.get, default=None)
            out["picks"][n][op] = min(few, default=None, key=lambda c, n=n, op=op, few=few: (
                -round(out["validation"][f"{n}|{op}|{c}"][0], 2), few[c]))
        print(dom, version, n, out["picks"][n], "| no validation", out["no_validation"][n],
              flush=True)
    sv.write(OUT / f"picks_{dom}_{version}{test and '_' + test}.json", out)


def passing() -> None:
    """"around", rounds 1 to 3: mean validation success of the candidates that pass and that fail
    "plan starts". Saved scores only."""
    t = json.loads((OUT / "test" / "around_starts.json").read_text())
    print("| operator | pass | success | lowest | fail | success | highest |\n" + "|---" * 7 + "|")
    for dom in DOMAINS:
        f = nm.HOME / "around" / f"picks_{dom}_around.json"
        val = sv.read(f)["validation"] if f.exists() else {}
        for g in sorted(OUT.glob(f"picks_{dom}_around*.json")):
            val |= sv.read(g)["validation"]
        for op in nf.OPS[dom]:
            two: tuple = ([], [])
            for k, r in t.items():
                d, _, k = k.partition("|")
                if d == dom and k.split("|")[1] == op:
                    two[r["plan_starts"] > 0].append(val.get(k, [None])[0])
            cells = []
            for x, end in zip(two, (min, max), strict=True):
                y = [v for v in x if v is not None]
                cells += [f"{len(x)}", *([f"{np.mean(y):.3f}", f"{end(y):.3f}"] if y else "--")]
            print(f"| {dom} {op} | " + " | ".join(cells) + " |")


def count(test: str = "") -> None:
    for version in ("through", "around"):
        for dom in DOMAINS:
            use(version, dom)
            got = {op: [bool(free(dom, op, n, test)) for n in range(5)] for op in nf.OPS[dom]}
            full = [all(x[n] for x in got.values()) for n in range(5)]
            print(version, dom, {op: sum(x) for op, x in got.items()}, "complete runs", sum(full))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "show":
        use("around", a[0])
        nf.ready(a[0], a[1])
        with tempfile.TemporaryDirectory() as d:
            print(nl.prompt(a[0], a[1], copy(a[0], a[1], int(a[2]), Path(d))))
    elif cmd == "ask":
        ask_all(int(a[0]) if a else 2)
    else:
        {"judge": judge, "starts": starts, "same": same, "picks": picks,
         "passing": passing, "count": count}[cmd](*a)
