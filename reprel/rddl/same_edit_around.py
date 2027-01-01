"""Rounds 2 and 3 of our loop with the code of the best candidate and "change one thing", against
the saved runs, which show only names, scores and failures (results/studies/edit_around/PLAN.md).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 SAME_VERSION=around
    python -m reprel.rddl.same_edit_around check             # the saved prompts come again, no LLM
    python -m reprel.rddl.same_edit_around show DOMAIN OP RUN  # round 2's prompt, no LLM
    python -m reprel.rddl.same_edit_around run [jobs]         # at most 40 Haiku calls
    python -m reprel.rddl.same_edit_around score DOMAIN [jobs]  # validation, loops, whole task
    python -m reprel.rddl.same_edit_around table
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

import numpy as np

from . import prompt_ablation as pa
from . import same_main as mn
from . import same_no_feedback as nf
from . import same_no_loops as nl
from . import same_prompt as sp
from . import same_validate as sv
from .same_edit import changes

HOME = Path("results/studies/edit_around")
OUT, MOST, MARGIN = HOME / "proposals", 40, .05
RULES = {"loops": "no loop from the plans' starts, then validation",
         "val": "validation only"}
OPS = {"goldminer": ("reach", "mine"), "minigrid": ("reach",), "dungeon": ("get_key_in_door",)}
# the maps of the decision: neither the validation maps nor the final ("fresh") maps
MAPS = {d: sv.TESTS[d] for d in OPS}
ONE = ("Each of your 4 candidates is this candidate with exactly one change: one state feature or "
       "action feature is added, replaced or removed. Copy the name and the code of every other "
       "feature word for word, and give each candidate in full. The 4 changes must differ.")


def folder(dom: str, op: str, n: int) -> Path:
    return OUT / dom / op / "around" / f"run{n}"


def saved(dom: str, op: str, n: int) -> Path:
    return nf.home("feedback", dom) / dom / op / "around" / f"run{n}"


# ------------------------------------------------------------------ the prompt
def best(run: Path, dom: str, op: str) -> dict:
    """The first candidate of the prompt's list."""
    return sp.gp.history(run, pa.tag(dom, op))[0]


def prompt(dom: str, op: str, run: Path) -> str:
    """The prompt of the saved runs, word for word, and then the best candidate's code."""
    top = best(run, dom, op)
    code = json.dumps({k: [{"name": f["name"], "code": f["code"]} for f in top["cand"].get(k, [])]
                       for k in ("phi", "psi")}, indent=1)
    unsafe = top["result"].get("unsafe")
    return "\n".join([
        sp.prompt(dom, op, "around", run).rstrip("\n"), "",
        f"The code of the best candidate so far, r{top['round']}c{top['index']}:", code,
        ("Improve this candidate: repair its failures above and keep what works."
         if unsafe else "It has no failure on the training data. Make it smaller, or make a change "
         "that could help on the larger test maps, without bringing a failure back.") + " " + ONE,
        ""])


def check() -> None:
    """The part that both sides share is the saved prompt."""
    for dom, ops in OPS.items():
        for op in ops:
            name = pa.tag(dom, op)
            for n in range(5):
                with tempfile.TemporaryDirectory() as tmp:
                    for r in (2, 3):
                        shutil.copytree(saved(dom, op, n) / f"r{r - 1}", Path(tmp) / f"r{r - 1}")
                        old = (saved(dom, op, n) / f"r{r}" / f"prompt_{name}.txt").read_text()
                        if sp.prompt(dom, op, "around", Path(tmp)).strip() != old.strip():
                            raise ValueError(f"{dom} {op} run {n} round {r}: not the saved prompt")
    print("the 40 saved prompts come out again", flush=True)


# ------------------------------------------------------------------ the calls
def calls() -> int:
    return len(list(OUT.rglob("reply_*.json")))


def ask(text: str, rd: Path, name: str) -> dict:
    """One call; an unusable answer stays on disk and is not asked again."""
    out = rd / f"reply_{name}.json"
    with (HOME / "calls.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            raise RuntimeError("this call was made and its answer was not usable")
        if calls() >= MOST:
            raise RuntimeError(f"{MOST} calls are used")
        out.touch()
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.run([*pa.ASK, "--output-format", "json"], input=text, text=True,
                           capture_output=True, cwd=empty, timeout=900)
    out.write_text(p.stdout or p.stderr)
    return pa.parse(json.loads(p.stdout)["result"])


def chain(job: tuple) -> str:
    dom, op, n = job
    run, name = folder(dom, op, n), pa.tag(dom, op)
    try:
        if not (run / "r1").exists():
            shutil.copytree(saved(dom, op, n) / "r1", run / "r1",
                            ignore=shutil.ignore_patterns("reply_*"))
        for r in (2, 3):
            rd = run / f"r{r}"
            f = rd / f"answer_{name}.json"
            if not f.exists():
                text = prompt(dom, op, run)
                top = best(run, dom, op)
                rd.mkdir(parents=True, exist_ok=True)
                (rd / f"prompt_{name}.txt").write_text(text)
                ans = ask(text, rd, name)
                ans["changes"] = [changes(top["cand"], c) for c in ans["candidates"]]
                f.write_text(json.dumps(ans, indent=1))
            s = rd / f"scores_{name}.json"
            if not s.exists():
                s.write_text(json.dumps([sp.score(dom, op, c) for c in json.loads(
                    f.read_text())["candidates"]], indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def run(jobs: int) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    for dom, ops in OPS.items():
        for op in ops:
            nf.ready(dom, op)  # before the fork
    check()
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, [(d, o, n) for n in range(5)
                                                for d, ops in OPS.items() for o in ops]):
            print(line, flush=True)
    print(calls(), "calls", flush=True)


# ------------------------------------------------------------------ picks and scores
def history(dom: str, op: str, n: int) -> list[dict]:
    hs = pa.history(OUT, dom, op, "around", n)
    return hs if {h["round"] for h in hs} == {1, 2, 3} else []


def measure(dom: str, jobs: int) -> None:
    """Validation and loops of the new candidates, as ``same_main.prepare``."""
    nl.sd.setup(dom)
    todo = [("edit", dom, n, op, h) for op in OPS[dom] for n in range(5)
            for h in history(dom, op, n) if h["round"] > 1 and nf.works(h)]
    for op in OPS[dom]:
        nl.data(dom, op)
        mn.begun(dom, op)
    for what, f, ready in (("loops", mn._loops, None),  # noqa: SLF001
                           ("validation", mn._validate, mn.cases)):  # noqa: SLF001
        out = HOME / what / f"{dom}.json"
        res = sv.read(out)
        left = [j for j in todo if f"edit|{j[2]}|{j[3]}|{sv.cid(j[4])}" not in res]
        if left and ready:
            ready(dom)
        with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
            for k, r in pool.imap_unordered(f, left):
                res[k] = r
                sv.write(out, res)
        print(dom, what, len(res), "candidates", flush=True)


def value(what: str, dom: str, op: str, n: int, h: dict) -> dict:
    """Round 1 is the same on both sides and was measured before."""
    if h["round"] == 1:
        return sv.read(mn.file(what, dom))[f"feedback|{n}|{op}|{sv.cid(h)}"]
    return sv.read(HOME / what / f"{dom}.json")[f"edit|{n}|{op}|{sv.cid(h)}"]


def pick(dom: str, op: str, n: int, rule: str = "loops") -> dict | None:
    """The rule on the twelve candidates of "edit". "loops": the main rule (``same_main.picks``);
    "val": the same without the loop check."""
    ok = [h for h in history(dom, op, n) if nf.works(h)
          and (rule == "val" or value("loops", dom, op, n, h)["starts"] == 0)]
    return min(ok, default=None, key=lambda h: (
        -round(value("validation", dom, op, n, h)["done"], 2),
        value("loops", dom, op, n, h)["states"], h["round"], h["index"]))


def ours(dom: str, rule: str) -> dict[int, dict[str, dict] | None]:
    """The picks of the saved runs under the same rule."""
    if rule == "loops":
        return mn.picks("feedback", dom, "loops")
    val, loops = (sv.read(mn.file(w, dom)) for w in ("validation", "loops"))

    def order(n: int, op: str, h: dict) -> tuple:
        k = f"feedback|{n}|{op}|{sv.cid(h)}"
        return -round(val[k]["done"], 2), loops[k]["states"], h["round"], h["index"]
    return {n: {op: min(mn.history("feedback", dom, op, n),
                        key=lambda h: order(n, op, h))  # noqa: B023
                for op in nf.OPS[dom]} for n in range(5)}


def names(dom: str, which: str = "") -> dict[str, tuple[str, dict]]:  # noqa: ARG001
    """Side, rule and run -> (id, operator -> candidate). The operators that were not run again have
    the same pick on both sides."""
    out = {}
    for rule in RULES:
        for n, p in ours(dom, rule).items():
            sides = {"ours": p}
            if p and all(history(dom, op, n) for op in OPS[dom]):
                sides["edit"] = {**p, **{op: pick(dom, op, n, rule) for op in OPS[dom]}}
            for s, q in sides.items():
                if q and all(q.values()):
                    out[f"{s}:{rule}_{n}"] = f"{s}{n}:" + ",".join(
                        sv.cid(q[op]) for op in nf.OPS[dom]), q
    return out


def score(dom: str, jobs: int) -> None:
    measure(dom, jobs)
    nf.HOME, nf.TESTS, nf.names_of = HOME, MAPS, names
    nf.test(dom, jobs)


def whole(rule: str) -> None:
    nf.TESTS, diffs = MAPS, {}
    print(f"\n## Pick rule: {RULES[rule]}\n\n| Domain | ours | edit | ours per run | edit per run "
          "|\n|---|---|---|---|---|")
    for dom in OPS:
        f = HOME / "test" / f"{dom}.json"
        if not f.exists():
            print(f"| {dom} | not scored |")
            continue
        res, ids = sv.read(f), sv.read(f.with_name(f"{dom}_picks.json"))
        a = nf.whole(res, ids, [f"ours:{rule}_{n}" for n in range(5)], dom)
        say = lambda x: (f"{nf.middle(x):.3f}", str(  # noqa: E731
            np.mean([y.mean(1) for y in x], 0).round(2).tolist()))
        if not all(history(dom, op, n) for op in OPS[dom] for n in range(5)):
            print(f"| {dom} | {say(a)[0]} | not complete | {say(a)[1]} | |")
            continue
        b = nf.whole(res, ids, [f"edit:{rule}_{n}" for n in range(5)], dom)
        print(f"| {dom} | {say(a)[0]} | {say(b)[0]} | {say(a)[1]} | {say(b)[1]} |")
        diffs[dom] = [y - x for x, y in zip(a, b, strict=True)]
    if len(diffs) == len(OPS):
        d, lo, hi = nf.both(list(diffs.values()))
        print(f"\nedit minus ours, whole task: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]; condition "
              f"{'met' if d >= MARGIN and lo > 0 else 'not met'}")


def table() -> None:
    for rule in RULES:
        whole(rule)
    if not all((HOME / "validation" / f"{d}.json").exists() for d in OPS):
        return
    print("\n| Operator | side | no loop from the plans' starts, rounds 2 and 3 | mean validation, "
          "rounds 2 and 3 | usable (validation at least .98) | "
          "pick's validation | pick's abstract states | pick's round |\n"
          + "|---" * 8 + "|")
    for dom, ops in OPS.items():
        main = mn.picks("feedback", dom, "loops")
        for op in ops:
            for s in ("ours", "edit"):
                hs = [(n, h) for n in range(5) for h in (
                    mn.history("feedback", dom, op, n) if s == "ours" else history(dom, op, n))]

                def get(what: str, n: int, h: dict) -> dict:
                    return (sv.read(mn.file(what, dom))[f"feedback|{n}|{op}|{sv.cid(h)}"]  # noqa: B023
                            if s == "ours" else value(what, dom, op, n, h))  # noqa: B023
                late = [(n, h) for n, h in hs if h["round"] > 1]
                free = sum(nf.works(h) and get("loops", n, h)["starts"] == 0 for n, h in late)
                val = sum(get("validation", n, h)["done"] for n, h in late if nf.works(h))
                good = sum(get("validation", n, h)["done"] >= .98 for n, h in late if nf.works(h))
                ps = [(n, main[n] and main[n][op] if s == "ours" else pick(dom, op, n))
                      for n in range(5)]
                ps = [(n, h) for n, h in ps if h]
                print(f"| {dom} {op} | {s} | {free} of 40 | {val / 40:.3f} | {good} of 40 | "
                      f"{[round(get('validation', n, h)['done'], 2) for n, h in ps]} | "
                      f"{[get('loops', n, h)['states'] for n, h in ps]} | "
                      f"{[h['round'] for _, h in ps]} |")
    got = [c for f in OUT.glob("*/*/around/run*/r[23]/answer_*.json")
           for c in json.loads(f.read_text())["changes"]]
    print("\nfeatures changed per candidate:", {k: got.count(k) for k in sorted(set(got))},
          ";", calls(), "calls")


def main(argv: list[str]) -> int:
    if nf.VERSION != "around" or not nf.gr.SAMPLED:
        raise SystemExit("set SAME_VERSION=around and GRID_SAMPLED=1")
    sp.use("around")
    cmd, *a = argv
    if cmd == "show":
        nf.ready(a[0], a[1])
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(saved(a[0], a[1], int(a[2])) / "r1", Path(tmp) / "r1")
            print(prompt(a[0], a[1], Path(tmp)))
    elif cmd == "run":
        run(int(a[0]) if a else 2)
    elif cmd == "score":
        score(a[0], int(a[1]) if len(a) > 1 else 4)
    else:
        {"check": check, "table": table}[cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
