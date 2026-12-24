"""The LLM loop on Taxi again, with sixteen training maps instead of four.

    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_more_maps learn [jobs]      # training Q-values
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_loop16 propose [jobs]       # asks the LLM
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_loop16 build [jobs]      # models of the test maps
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_loop16 split [jobs]
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_loop16 run [jobs]
    python -m reprel.rddl.taxi_loop16 table

As ``propose_runs`` (five runs of six rounds, four candidates a round, same prompt, same ranking in
the feedback), but every candidate is scored, and its counterexamples are taken, on the sixteen maps
of ``taxi_more_maps`` with Q-values learned from acting and resetting. Only the lines of the prompt
that describe the training maps differ. The pick of a run is that of ``proposal_picks.least_rank``.

Tested on eight maps drawn for this comparison (four 5 x 5 with 5 walls, four 6 x 6 with 8), whole
task, 50,000 steps, five seeds. All start from the Q-values of the sixteen maps:

  loop4_split    the picks "6_least" of the loop on four maps, split on the sixteen maps
  loop16         the picks of the loop on sixteen maps
  loop16_split   the same, split on the sixteen maps with the features of their own run
  expert         Expert-written
  refined        PDDL with refinement and pruning
  none           No abstraction (with operators)

Fixed before the LLM was asked: the new loop helps if ``loop16_split`` is on the 6 x 6 maps at
least .10 above ``loop4_split`` on average, and at least 4 of its 5 runs are above that average.
Result: .77 against .82, with 4 of 5 runs above .82 and one at .10, so no (``table.md``). The new
picks tell almost every cell of a test map apart, as Expert-written does.

One more round or the fallback (Nick, Dec 24, decided before these maps were drawn): a run without a
safe candidate after six rounds gets a seventh; if it still has none, its pick is split.

  loop16_more        the pick after that; without a safe candidate only its unsafe states are split
  loop16_more_split  the pick after that, split as ``loop16_split``

Judged by the same two numbers, with ``loop16_more_split`` in the place of ``loop16_split``.
Result: .89 against .82, with 4 of 5 runs above .82, so again below the bar; zero-shot is 0.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from . import taxi_exact as tx
from . import taxi_generalize as tg
from . import taxi_more_maps as mm
from . import taxi_new_maps as nm
from . import taxi_propose as tp
from . import taxi_train_split as ts
from .proposal_picks import RUNS, least_rank
from .propose_runs import ASK, parse

MAPS = {f"{word}_v{k}": (size, walls) for word, size, walls in (("five", 5, 5), ("six", 6, 8))
        for k in range(4)}
SIXTEEN = mm.FIRST + mm.ADDED
ROUNDS = 6
PROPOSALS = tx.OUT / "proposals/sixteen_maps"
DIR = nm.DIR.parent / "loop16"
KINDS = {"loop4_split": RUNS, "loop16": RUNS, "loop16_split": RUNS, "loop16_more": RUNS,
         "loop16_more_split": RUNS, "expert": (0,), "refined": (0,),
         "none": (0,)}
HISTORY = tp.history
ROWS: dict = {}  # operator -> (rows, data); filled before the fork

LAYOUTS = nm.layouts(MAPS, 25, tuple(nm.layouts().values()))
tg.TEST_SETS.update({name: (lambda name=name: [name], 2) for name in MAPS})


def prompt_text(op: str, run: Path, rnd: int) -> str:
    """The prompt of ``taxi_propose`` with the lines about the training maps corrected."""
    rows, data = ROWS[op]
    passenger = "at" if op == "pickup" else "dest"
    exact = set()
    for i, p, _a, _key in rows:
        v = tp.view(data["model"].states[i])
        exact.add((v["taxi"], v["passengers"][p][passenger], frozenset(v["free"])))
    old = tp.baseline(op)["abstract_states"]
    text = tp.prompt_text(op, run, rnd, 4, rule=True)
    for a, b in (("4 maps of 4x4 with 0 or 2 wall cells", "16 maps of 4x4 with 0 to 5 wall cells"),
                 (f", {old} abstract states; action", f", {len(exact)} abstract states; action"),
                 ("(checked against exact Q*)", "(checked against Q*)")):
        if text.count(a) != 1:
            raise ValueError(f"not once in the prompt: {a}")
        text = text.replace(a, b)
    return text


def score(job: tuple[str, dict]) -> dict:
    return tp.score(job[0], job[1], *ROWS[job[0]])


def chain(op: str, run: Path, pool) -> str:  # noqa: ANN001
    for r in range(1, ROUNDS + 2):
        if r > ROUNDS and pick(op, run, ROUNDS)["safe"]:
            break
        rd = run / f"r{r}"
        if (rd / f"scores_{op}.json").exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        prompt = prompt_text(op, run, r)
        (rd / f"prompt_{op}.txt").write_text(prompt)
        for attempt in range(1, 4):
            try:
                with tempfile.TemporaryDirectory() as empty:
                    p = subprocess.run([*ASK, "--output-format", "json"], input=prompt, text=True,
                                       capture_output=True, cwd=empty, timeout=900)
                (rd / f"reply_{op}_a{attempt}.json").write_text(p.stdout or p.stderr)
                ans = parse(json.loads(p.stdout)["result"])
                break
            except (ValueError, KeyError, SyntaxError, TypeError, subprocess.TimeoutExpired) as e:
                print(f"{op} {run.name} r{r} attempt {attempt}: {type(e).__name__}: {e}",
                      flush=True)
                time.sleep(5)
        else:
            return f"{op} {run.name} FAILED in round {r}"
        (rd / f"answer_{op}.json").write_text(json.dumps(ans, indent=1))
        res = pool.map(score, [(op, c) for c in ans["candidates"]], chunksize=1)
        (rd / f"scores_{op}.json").write_text(json.dumps(res, indent=1, default=list))
        print(f"{op} {run.name} r{r} done", *(
            r["error"] if "error" in r else f"{r['abstract_states']}/{r['unsafe']}" for r in res),
            flush=True)
    return f"{op} {run.name} ok"


def load() -> None:
    for op in ts.OPS:
        ROWS[op] = mm.loader(SIXTEEN)(op)


def propose(jobs: int) -> int:
    load()
    with mp.get_context("fork").Pool(jobs) as pool, ThreadPoolExecutor(5) as ex:
        ends = list(ex.map(lambda j: chain(j[0], PROPOSALS / j[0] / f"run{j[1]}", pool),
                           [(op, n) for n in RUNS for op in ts.OPS]))
    print(*ends, sep="\n", flush=True)
    return int(any("FAILED" in e for e in ends))


def pick(op: str, run: Path, rounds: int) -> dict:
    hist = [h for h in HISTORY(run, op, least_rank) if h["round"] <= rounds]
    return {**hist[0], "safe": sum("error" not in h["result"] and h["result"]["unsafe"] == 0
                                   for h in hist), "scored": len(hist)}


def one_split(job: tuple[str, int, str]) -> None:
    op, run, kind = job
    f = DIR / kind / f"{op}_run{run}.json"
    if f.exists():
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    keep = ("abstract_states", "unsafe", "mean_dev")
    if kind == "loop4_split":
        f.write_text((mm.DIR / "split_16" / f.name).read_text())
        return
    if kind in ("expert", "refined", "none"):
        cand = ts.tc.table_candidate(op, "dfoci" if kind == "expert" else kind)
        got = tp.score(op, cand, *mm.loader(SIXTEEN)(op))
        r = {"cand": cand, "after": {k: got[k] for k in keep}}
    else:
        rounds = ROUNDS + ("more" in kind)
        best = pick(op, PROPOSALS / op / f"run{run}", rounds)
        r = {"cand": best["cand"], "round": best["round"], "index": best["index"],
             "safe": best["safe"], "scored": best["scored"],
             "after": {k: best["result"][k] for k in keep}}
        if kind.endswith("split") or (kind == "loop16_more" and not best["safe"]):
            tp.load_rows = mm.loader(SIXTEEN)
            ts.picks = lambda _domain: {"6_least": {op: {run: best}}}
            ts.folder = lambda _op: PROPOSALS
            tp.history = lambda *a, all_=HISTORY: [h for h in all_(*a) if h["round"] <= rounds]
            r |= ts.refine(op, run, safe=kind == "loop16_more")
    f.write_text(json.dumps(r, indent=1))
    print(kind, op, run, r["after"], flush=True)


def one(job: tuple[str, str, int]) -> None:
    kind, s, n = job
    ts.DIR = DIR / kind
    nm._train = mm.loader(SIXTEEN)  # noqa: SLF001
    ts.one((s, n))


def table() -> None:
    text = ["Whole task on eight maps drawn for this comparison. Mean over the maps of a size, the"
            " proposal runs and five seeds; Q-values of sixteen training maps.", "",
            "| size | abstraction | zero-shot | states without a value | 50,000 steps | per run |",
            "|---" * 6 + "|"]
    for w, size in (("five", "5x5"), ("six", "6x6")):
        for kind, runs in KINDS.items():
            per = []
            for n in runs:
                ds = [json.loads((DIR / kind / s / f"run{n}.json").read_text())
                      for s in MAPS if s.startswith(w)]
                per.append((mean(d["zero_shot"]["success_random"] for d in ds),
                            mean(1 - d["zero_shot"]["coverage"] for d in ds),
                            mean(c[-1] for d in ds for c in d["few_shot"])))
            z, un, few = map(mean, zip(*per, strict=True))
            text.append(f"| {size} | {kind} | {z:.3f} | {un:.2f} | {few:.3f} | "
                        + " ".join(f"{p[2]:.2f}" for p in per) + " |")
    text += ["", "On the sixteen training maps, per run:", "",
             "| abstraction | operator | abstract states | unsafe | mean Q-value error |",
             "|---" * 5 + "|"]
    for kind, runs in KINDS.items():
        for op in ts.OPS:
            r = [json.loads((DIR / kind / f"{op}_run{n}.json").read_text())["after"] for n in runs]
            text.append(f"| {kind} | {op} | " + " | ".join(
                " ".join(f"{x[k]:.3g}" for x in r)
                for k in ("abstract_states", "unsafe", "mean_dev")) + " |")
    (DIR / "table.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main(argv: list[str]) -> int:
    jobs = int(argv[1]) if len(argv) > 1 else 3
    if argv[0] == "table":
        table()
        return 0
    if argv[0] == "propose":
        return propose(jobs)
    kinds = [k for k in KINDS if (PROPOSALS / "drop").exists() or not k.startswith("loop16")]
    do, todo = {
        "build": (tg.build_set, [s for s in MAPS
                                 if not (tx.OUT / f"models/gen_{s}/summary.json").exists()]),
        "split": (one_split, [(op, n, k) for k in kinds for op in ts.OPS for n in KINDS[k]]),
        "run": (one, [(k, s, n) for k in kinds for s in MAPS for n in KINDS[k]])}[argv[0]]
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "maps.json").write_text(json.dumps(LAYOUTS, indent=1))
    with mp.get_context("spawn").Pool(jobs) as pool:
        for _ in pool.imap(do, todo, chunksize=1):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
