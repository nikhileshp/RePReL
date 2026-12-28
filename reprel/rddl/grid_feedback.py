"""Do counterexamples for the action features help? Rounds 2 and 3 of the saved proposal runs again,
with two kinds of feedback, both from the same saved first round.

    python -m reprel.rddl.grid_feedback run dungeon OUT [--rounds 3] [--jobs 5]
    python -m reprel.rddl.grid_feedback table dungeon OUT
    GRID_SAMPLED=1 python -m reprel.rddl.grid_feedback test dungeon OUT [--jobs 3]

``old``: two merged states, whatever the cause (as in the saved runs). ``by_cause``: a state that no
state feature can repair is shown alone, with the abstract actions that mix its optimal and other
ground actions (``grid_propose._by_cause``). Only the examples in the prompt differ. ``old`` is run
again because one more sample of the same prompt also changes the outcome. The model is asked as in
``propose_runs``. A round with scores is skipped, so an interrupted call can be repeated.
``test``: the whole task on the test maps, zero-shot and few-shot, as in ``grid_task``; each run's
candidate is picked again on the learned training Q-values, as for the saved runs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_propose as gp
from . import grid_run as gr
from . import grid_task as gt
from . import planning_features as pf
from .propose_runs import ASK, parse

RESULTS = Path(__file__).resolve().parents[2] / "results"
KINDS = ("old", "by_cause")
TRAIN: dict[str, gm.Train] = {}
SCORING = threading.Lock()  # one at a time: the training data are large


def ops(dom: str) -> list[str]:
    return [getattr(o, "name", o) for o in gd.grid(dom).operators]


def evaluate(tag: str, op: str, rd: Path, by_cause: bool) -> None:
    cands = json.loads((rd / f"answer_{tag}.json").read_text())["candidates"]
    with SCORING:
        res = [gp.score(TRAIN[op], c, by_cause) for c in cands]
    (rd / f"scores_{tag}.json").write_text(json.dumps(res, indent=1))


def chain(job: tuple[str, str, Path, str, int]) -> str:
    dom, op, run, kind, rounds = job
    tag, name = f"{dom}_{op}", f"{op} {kind} {run.name}"
    first = run / "r1"
    first.mkdir(parents=True, exist_ok=True)
    if not (first / f"scores_{tag}.json").exists():
        saved = RESULTS / dom / "proposals" / run.name / "r1" / f"answer_{tag}.json"
        shutil.copy(saved, first)
        evaluate(tag, op, first, kind == "by_cause")
    for r in range(2, rounds + 1):
        rd = run / f"r{r}"
        if (rd / f"scores_{tag}.json").exists():
            continue
        rd.mkdir(exist_ok=True)
        prompt = gp.prompt_text(dom, op, run, 4)
        (rd / f"prompt_{tag}.txt").write_text(prompt)
        for attempt in range(1, 4):
            try:
                with tempfile.TemporaryDirectory() as empty:
                    p = subprocess.run([*ASK, "--output-format", "json"], input=prompt, text=True,
                                       capture_output=True, cwd=empty, timeout=900)
                (rd / f"reply_{tag}_a{attempt}.json").write_text(p.stdout or p.stderr)
                ans = parse(json.loads(p.stdout)["result"])
                break
            except (ValueError, KeyError, SyntaxError, TypeError, subprocess.TimeoutExpired) as e:
                print(f"{name} r{r} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
                time.sleep(5)
        else:
            return f"{name} FAILED in round {r}"
        (rd / f"answer_{tag}.json").write_text(json.dumps(ans, indent=1))
        evaluate(tag, op, rd, kind == "by_cause")
        print(f"{name} r{r} done", flush=True)
    return f"{name} ok"


def causes(train: gm.Train, cand: dict) -> dict:
    """Shares of the training states: uncovered, and without any optimal abstract action."""
    code = gp.candidate_code(cand)
    ids: dict = {}
    b = [ids.setdefault(k, len(ids)) for m in range(train.n) for k in code(train.env, m)[1]]
    p = pf.pairs(train, np.array(b))
    r = gp.score(train, cand)
    return {"states": r["abstract_states"], "unsafe": r["unsafe"],
            "uncovered": r["uncovered_share"],
            "action": 1 - len(np.unique(p[0][p[2]])) / train.n}


def table(dom: str, out: Path) -> None:
    rows = {}
    for op in ops(dom):
        for kind in ("first round", "saved", *KINDS):
            for n in range(5):
                run = (out / kind if kind in KINDS else RESULTS / dom / "proposals") / f"run{n}"
                hist = gp.history(run, f"{dom}_{op}")
                if kind == "first round":
                    hist = [h for h in hist if h["round"] == 1]
                rows[f"{op}/{kind}/run{n}"] = {"round": hist[0]["round"],
                                               **causes(TRAIN[op], hist[0]["cand"])}
    (out / "table.json").write_text(json.dumps(rows, indent=1))
    lines = ["| operator | feedback | no shared optimal action | no optimal abstract action |"
             " unsafe / abstract states | per run |", "|---|---|---|---|---|---|"]
    for op in ops(dom):
        for kind in ("first round", "saved", *KINDS):
            v = [rows[f"{op}/{kind}/run{n}"] for n in range(5)]
            mean = {k: np.mean([x[k] for x in v]) for k in v[0]}
            lines.append(f"| {op} | {kind} | {mean['uncovered']:.3f} | {mean['action']:.3f} | "
                         f"{mean['unsafe']:.0f} / {mean['states']:.0f} | "
                         + " ".join(f"{x['uncovered']:.3f}" for x in v) + " |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")


def test(dom: str, out: Path, jobs: int) -> None:
    gt.VALUES, gt.STARTS = {}, {t: gt.saved_starts(dom, t) for t in gd.grid(dom).tests}
    picks: dict = {}
    for op in gt.OPS[dom]:
        train = gr.training(dom, op)
        for kind in KINDS:
            for n in range(5):
                hist = [h for h in gp.history(out / kind / f"run{n}", f"{dom}_{op}")
                        if "error" not in h["result"]]
                res = [gp.score(train, h["cand"]) for h in hist]
                i = min(range(len(hist)), key=lambda i: gp.rank(res[i]))
                gt.VALUES[f"{kind}_{n}", op] = gr.Values(train, gp.candidate_code(hist[i]["cand"]))
                picks[f"{op}/{kind}/run{n}"] = {
                    "candidate": f"r{hist[i]['round']}c{hist[i]['index']}",
                    **{k: v for k, v in res[i].items() if k != "examples"}}
    f = out / "whole_task.json"
    res = json.loads(f.read_text()) if f.exists() else {"methods": {}}
    res["picks"] = picks
    f.write_text(json.dumps(res))
    todo = [(f"{kind}_{n}", dom, t, mode, sd) for mode in ("zero", "warm") for sd in gt.SEEDS
            for t in gt.STARTS for n in range(5) for kind in KINDS
            if str(sd) not in res["methods"].get(f"{kind}_{n}", {}).get(t, {}).get(mode, {})]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (n, _, t, mode, sd), r in pool.imap_unordered(gt._job, todo):  # noqa: SLF001
            res["methods"].setdefault(n, {}).setdefault(t, {}).setdefault(mode, {})[str(sd)] = r
            f.write_text(json.dumps(res))
            print(n, t, mode, sd, r if mode == "zero" else r[-1], flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "table", "test"])
    ap.add_argument("dom", choices=[d for d in gd.NAMES if d != "goldminer"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args(argv)
    if a.cmd == "test":
        test(a.dom, a.out, a.jobs)
        return 0
    g = gd.grid(a.dom)
    for op in ops(a.dom):
        TRAIN[op] = gm.Train(gd.Env(g, op, g.instances(op, "train")))
    if a.cmd == "table":
        table(a.dom, a.out)
        return 0
    todo = [(a.dom, op, a.out / kind / f"run{n}", kind, a.rounds)
            for n in range(5) for op in ops(a.dom) for kind in KINDS]
    with ThreadPoolExecutor(a.jobs) as ex:
        ends = list(ex.map(chain, todo))
    print(*ends, sep="\n", flush=True)
    return int(any("FAILED" in e for e in ends))


if __name__ == "__main__":
    raise SystemExit(main())
