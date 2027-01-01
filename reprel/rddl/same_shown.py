"""The LLM sees only the predicates of Initialize and Refine (results/studies/shown/PLAN.md).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 SAME_VERSION=around
    python -m reprel.rddl.same_shown show OPERATOR      # the first prompt
    python -m reprel.rddl.same_shown dry [OPERATOR]     # saved candidates under the limit, no calls
    python -m reprel.rddl.same_shown calls [jobs]       # at most 45 LLM calls
    python -m reprel.rddl.same_shown score [jobs]       # validation, picks, final maps; no calls
    python -m reprel.rddl.same_shown table

MiniGrid only. Everything but the state is as in the main runs: prompt, model, rounds, feedback,
maps and pick rules. The state has the predicates that Initialize or Refine finds, each for every
object, and the cells, neighbors and free cells that the distance needs.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

import numpy as np

from . import prompt_ablation as pa
from . import same_main as mn
from . import same_no_feedback as nf
from . import same_prompt as sp
from . import same_validate as sv

HOME = Path("results/studies/shown")
DOM, MOST = "minigrid", 45
# what neither Initialize nor Refine finds (results/studies/refine_sets/RESULT.md). "ahead" stays:
# facing, the neighbors and at give it.
HIDE = {"pickup": ["color", "open", "locked"], "unlock": ["open"],
        "reach": ["color", "holding", "locked"]}
LINES = {
    "pickup": [('     "color": {object: str}, "holding": key or None,\n',
                '     "holding": key or None,\n'),
               ('     "open": bool, "locked": bool,             # the door\n', "")],
    "unlock": [('     "open": bool, "locked": bool,             # the door\n',
                '     "locked": bool,             # the door\n')],
    "reach": [('     "color": {object: str}, "holding": key or None,\n', ""),
              ('     "open": bool, "locked": bool,             # the door\n',
               '     "open": bool,             # the door\n')]}


def prompt(op: str, run: Path) -> str:
    text = sp.prompt(DOM, op, nf.VERSION, run)
    for a, b in LINES[op]:
        text = sp.swap(text, a, b)
    return text


def score(op: str, cand: dict) -> dict:
    """``same_prompt.score``; its examples show the state as the LLM knows it."""
    whole = sp._state  # noqa: SLF001

    def state(train, m: int) -> dict:  # noqa: ANN001
        x = whole(train, m)
        return x | {"s": {k: y for k, y in x["s"].items() if k not in HIDE[op]}}
    sp._state = state  # noqa: SLF001
    try:
        return sp.score(DOM, op, cand)
    finally:
        sp._state = whole  # noqa: SLF001


def used() -> int:
    return len(list((HOME / "proposals").glob("*/*/*/run*/r*/reply_*.json")))


def chain(job: tuple) -> str:
    op, n = job
    sp.use(nf.VERSION)
    run, name = HOME / "proposals" / DOM / op / nf.VERSION / f"run{n}", pa.tag(DOM, op)
    try:
        for r in range(1, sp.ROUNDS + 1):
            rd = run / f"r{r}"
            f = rd / f"answer_{name}.json"
            if (rd / f"scores_{name}.json").exists():
                continue
            if not f.exists():
                rd.mkdir(parents=True, exist_ok=True)
                text = prompt(op, run)
                (rd / f"prompt_{name}.txt").write_text(text)
                if used() >= MOST:
                    raise RuntimeError(f"{MOST} calls are used")
                ans = pa.ask(text, rd, name)
                for c in ans["candidates"]:
                    c["hide"] = HIDE[op]
                f.write_text(json.dumps(ans, indent=1))
            res = [score(op, c) for c in json.loads(f.read_text())["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def calls(jobs: int) -> None:
    for op in HIDE:
        sp.train_of(DOM, op)  # before the fork
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, [(op, n) for n in range(5) for op in HIDE]):
            print(line, flush=True)
    print(used(), "calls", flush=True)


def dry(ops: list[str]) -> None:
    """Round 1 of two saved main runs: same scores under the limit, or the error of a hidden
    entry."""
    sp.use(nf.VERSION)
    for op in ops or HIDE:
        same = other = 0
        errors: dict = {}
        for h in [h for n in range(2) for h in nf.history("feedback", DOM, op, n)
                  if h["round"] == 1]:
            new = score(op, h["cand"] | {"hide": HIDE[op]})
            if "error" in new:
                errors[new["error"]] = errors.get(new["error"], 0) + 1
                continue
            keys = [k for k in ("abstract_states", "unsafe", "uncovered_share") if k in h["result"]]
            if all(new[k] == h["result"][k] for k in keys):
                same += 1
            else:
                other += 1
            hidden = [k for e in new.get("examples", []) for s in e["states"]
                      for k in s["s"] if k in HIDE[op]]
            assert not hidden
        print(op, "same", same, "other", other, "errors", errors, flush=True)


# ------------------------------------------------------------------ scores, as in ``same_main``
def use() -> None:
    saved = nf.home
    nf.home = lambda side, dom: HOME / "proposals" if side == "shown" else saved(side, dom)
    nf.OPS = {DOM: nf.OPS[DOM]}
    nf.HOME = mn.HOME = HOME
    mn.SIDES = {"shown": "shown"}


def table() -> None:
    main, old = mn.HOME, nf.HOME
    val = {"feedback": sv.read(main / nf.VERSION / "validation" / f"{DOM}.json"),
           "shown": sv.read(HOME / nf.VERSION / "validation" / f"{DOM}.json")}
    res = {"feedback": old / f"test_main_{nf.VERSION}", "shown": HOME / f"test_main_{nf.VERSION}"}
    res = {s: (sv.read(f / f"{DOM}.json"), sv.read(f / f"{DOM}_picks.json"))
           for s, f in res.items()}
    saved = nf.home
    nf.home = lambda side, dom: HOME / "proposals" if side == "shown" else saved(side, dom)
    hs = {(s, op, n): nf.history(s, DOM, op, n) for s in val for op in HIDE for n in range(5)}

    def good(s: str, op: str, n: int, h: dict) -> bool:
        return nf.works(h) and val[s][f"{s}|{n}|{op}|{sv.cid(h)}"]["done"] >= .98

    def share(s: str, op: str, rs: tuple) -> list[float]:
        return [float(np.mean([good(s, op, n, h) for h in hs[s, op, n] if h["round"] in rs]))
                for n in range(5)]
    print("| usable candidates | full state, rounds 1, 2, 3 | limited state, rounds 1, 2, 3 | "
          "limited minus full, all rounds |\n|---|---|---|---|")
    per = []
    for op in HIDE:
        a, b = (share(s, op, (1, 2, 3)) for s in ("feedback", "shown"))
        per.append((a, b))
        print(f"| {op} | " + " | ".join(", ".join(
            f"{np.mean(share(s, op, (r,))):.2f}" for r in (1, 2, 3)) for s in ("feedback", "shown"))
            + f" | {np.mean(b) - np.mean(a):+.2f} |")
    rng = np.random.default_rng(0)  # the two sides' runs are not paired
    draws = np.mean([np.array(b)[rng.integers(0, 5, (20_000, 5))].mean(1)
                     - np.array(a)[rng.integers(0, 5, (20_000, 5))].mean(1) for a, b in per], 0)
    print("\nUsable, limited minus full: {:+.3f} [{:+.3f}, {:+.3f}]".format(
        np.mean([np.mean(b) - np.mean(a) for a, b in per]), *np.percentile(draws, [2.5, 97.5])))
    for op in HIDE:
        e = [h["result"]["error"] for n in range(5) for h in hs["shown", op, n] if not nf.works(h)]
        print(op, "errors:", len(e), "of 60, from a hidden entry:", sum(bool(re.search(
            "KeyError: '(" + "|".join(HIDE[op]) + ")'", x)) for x in e))
    for rule in mn.RULES:
        x = {s: nf.whole(*res[s], [f"{s}:{rule}_{n}" for n in range(5)], DOM) for s in res}
        runs = {s: sum(f"{s}:{rule}_{n}" in res[s][1] for n in range(5)) for s in res}
        draws = []
        for a, b in zip(x["feedback"], x["shown"], strict=True):
            m = rng.integers(0, a.shape[1], (4000, a.shape[1]))
            i, j = rng.integers(0, 5, (2, 4000, 5))
            draws.append([b[q][:, k].mean() - a[p][:, k].mean()
                          for p, q, k in zip(i, j, m, strict=True)])
        print(f"Final maps, rule {rule}: full {nf.middle(x['feedback']):.3f} "
              f"({runs['feedback']} of 5 runs), limited {nf.middle(x['shown']):.3f} "
              f"({runs['shown']} of 5), difference "
              f"{nf.middle(x['shown']) - nf.middle(x['feedback']):+.3f} "
              "[{:+.3f}, {:+.3f}]".format(*np.percentile(np.mean(draws, 0), [2.5, 97.5])))


def main(argv: list[str]) -> int:
    if not mn.gr.SAMPLED or nf.VERSION != "around":
        raise SystemExit("set GRID_SAMPLED=1 and SAME_VERSION=around")
    cmd, *a = argv
    jobs = int(a[0]) if a and a[0].isdigit() else 2
    if cmd == "show":
        sp.use(nf.VERSION)
        print(prompt(a[0], Path("/nonexistent")))
    elif cmd == "score":
        use()
        mn.prepare(DOM, jobs)
        mn.test(DOM, jobs)
    else:
        {"calls": lambda: calls(jobs), "dry": lambda: dry(a), "table": table}[cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
