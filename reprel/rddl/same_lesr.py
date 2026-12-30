"""LESR adapted to our loop (results/studies/lesr/PLAN.md): the LLM is told the reward of the policy
learned with each candidate and the Lipschitz constant of each state feature, as in Wang et al.,
ICML 2024 (arXiv 2407.13237), in place of pi* safety and counterexamples. Written from the paper.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1
    python -m reprel.rddl.same_lesr show DOMAIN OP RUN   # the prompt of round 2, no LLM
    python -m reprel.rddl.same_lesr run [jobs]           # at most 160 Haiku calls
    python -m reprel.rddl.same_no_feedback validate|test DOMAIN JOBS lesr
    python -m reprel.rddl.same_lesr table
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import grid_domains as gd
from . import grid_run as gr
from . import grid_task as gt
from . import prompt_ablation as pa
from . import same_d2l_slack as sd
from . import same_exact as se
from . import same_no_feedback as nf
from . import same_no_loops as nl
from . import same_planar as sl
from . import same_policy as po
from . import same_prompt as sp
from . import same_validate as sv
from .taxi_exact import TERMINAL_REWARD

HOME = Path("results/studies/lesr")
OUT, MOST, SEEDS = HOME / "proposals", 160, 3
GOAL = ("Goal: the policy that is learned with your abstraction must get as much reward per "
        "episode as possible, with as few abstract states as possible.")


# ------------------------------------------------------------------ reward and Lipschitz constants
def trial(env, m: int, fewest: int, best, rng: random.Random  # noqa: ANN001
          ) -> tuple[list[int], list[float]]:
    """The states of one episode and the reward of each step (limits of ``same_measures``)."""
    states, rewards = [], []
    for _ in range(4 * fewest + 10):
        rows = best(m)
        if not rows:
            break
        r = rng.choice(rows)
        states.append(m)
        rewards.append(env.reward(m, r))
        m = env.outcome(env.rows(m)[r][1])
        if m < 0:
            rewards[-1] += TERMINAL_REWARD * (1 if m == gd.SUCCESS else -1)
            break
    return states, rewards


def returns(rewards: list[float]) -> list[float]:
    out, g = [], 0.
    for r in reversed(rewards):
        g = r + gr.GAMMA * g
        out.append(g)
    return out[::-1]


def lipschitz(values: list, g: list[float]) -> float:
    """The largest |change of the discounted return| / (|change of the feature| + .01) between
    neighbors when the states of an episode are sorted by the feature, as in LESR's code. States
    with the same value and different returns are neighbors too, so they raise it strongly. Words
    are numbered in the order in which they first occur."""
    if not all(isinstance(v, int | float) for v in values):
        code: dict = {}
        values = [code.setdefault(repr(v), len(code)) for v in values]
    some = sorted(zip(map(float, values), g, strict=True), key=lambda x: x[0])  # stable
    return max((abs(y - b) / (x - a + .01)
                for (a, b), (x, y) in zip(some, some[1:], strict=False)), default=0.)


def judge(dom: str, op: str, cand: dict) -> dict:
    """The policy with the highest mean Q-value (``gt.Table``, as at test time) on the training
    episodes of ``same_policy.starts``."""
    train, _ = nl.data(dom, op)
    env = train.env
    code = se.llm_code(dom, cand) if dom in se.OPS else sp.gp.candidate_code(cand)
    t, memo = gt.Table(gr.Values(train, code), "zero"), {}

    def best(m: int) -> list[int]:
        if m not in memo:
            memo[m] = t.best(env, m)
        return memo[m]
    phis = [(f["name"], sp.compile_fn(f["code"])) for f in cand.get("phi", [])]
    seen: dict = {}

    def features(m: int) -> list:
        if m not in seen:
            s, p, _ = po.given(dom, env, m)
            seen[m] = [f(s, p) for _, f in phis]
        return seen[m]
    total, slopes = [], []
    for seed in range(SEEDS):
        for k, (m, fewest) in enumerate(po.starts(train)):
            states, rewards = trial(env, m, fewest, best, random.Random(1000 * seed + k))
            total.append(sum(rewards))
            if len(states) > 1:
                x, g = [features(i) for i in states], returns(rewards)
                slopes.append([lipschitz([v[i] for v in x], g) for i in range(len(phis))])
    c = np.mean(slopes, 0) if slopes and phis else np.zeros(len(phis))
    return {"reward": float(np.mean(total)), "abstract_states": len(set(map(repr, (
        code(env, m)[0] for m in range(train.n))))),
        "lipschitz": [[n, round(float(x), 2)] for (n, _), x in zip(phis, c, strict=True)]}


# ------------------------------------------------------------------ the prompt
def history(run: Path, dom: str, op: str) -> list[dict]:
    """Every candidate with its reward and constants, most reward first, errors last."""
    name, out = pa.tag(dom, op), []
    for f in sorted(run.glob(f"r*/scores_{name}.json")):
        cands = json.loads((f.parent / f"answer_{name}.json").read_text())["candidates"]
        scores = json.loads(f.read_text())
        t = f.with_name(f"lesr_{name}.json")
        if not t.exists():
            t.write_text(json.dumps([None if "error" in r else judge(dom, op, c)
                                     for c, r in zip(cands, scores, strict=True)], indent=1))
        out += [{"round": int(f.parent.name[1:]), "index": i, "cand": c, "result": r, "test": e}
                for i, (c, r, e) in enumerate(zip(cands, scores, json.loads(t.read_text()),
                                                  strict=True))]
    return sorted(out, key=lambda h: (h["test"] is None, -(h["test"] or {}).get("reward", 0)))


def prompt(dom: str, op: str, run: Path) -> str:
    """The prompt of the pi* loop with the goal and the scores of LESR, and no examples."""
    text = (sl.prompt if dom in se.OPS else sp.prompt)(dom, op, nf.VERSION, run)
    text = text[:text.index("\nEarlier candidates, best first")]
    text = nl.swap(text, r"Goal: in every abstract state some abstract action must be optimal.*",
                   GOAL)
    text = nl.swap(text, r", \d+ of them unsafe\.", ".")
    text = nl.swap(text, r"it depends on concrete cells or objects, or is not safe\.",
                   "it depends on concrete cells or objects.")
    lines = ["", "Earlier candidates, most reward first. A policy was learned with each one. The "
             "Lipschitz constant of a state feature is the largest change of the discounted return "
             "per change of the feature within an episode, mean over episodes; states with the "
             "same value and very different returns make it large. A lower one means that the "
             "return depends more smoothly on the feature, which makes learning easier. "
             "Find out why the candidates with little reward fail and why some constants are "
             "large, then improve on them:"]
    for h in history(run, dom, op)[:8]:
        t, tag = h["test"], f"- r{h['round']}c{h['index']}"
        if t is None:
            lines.append(f"{tag}: ERROR {h['result']['error']}")
            continue
        lines.append(f"{tag}: state {[f['name'] for f in h['cand'].get('phi', [])]}, action "
                     f"{[f['name'] for f in h['cand'].get('psi', [])]}: "
                     f"{t['abstract_states']} states, reward per episode {t['reward']:.2f}, "
                     "Lipschitz constants " + ", ".join(f"{n} {c}" for n, c in t["lipschitz"]))
    return text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the calls
def calls() -> int:
    return len(list(OUT.glob("*/*/*/run*/r[23]/reply_*.json")))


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
            f, done = rd / f"answer_{name}.json", rd / f"scores_{name}.json"
            if done.exists():
                continue
            if not f.exists():
                if calls() >= MOST:
                    raise RuntimeError(f"{MOST} calls are used")
                text = prompt(dom, op, run)
                rd.mkdir(parents=True, exist_ok=True)
                (rd / f"prompt_{name}.txt").write_text(text)
                f.write_text(json.dumps(pa.ask(text, rd, name), indent=1))
            res = [nf.score(dom, op, c) for c in json.loads(f.read_text())["candidates"]]
            done.write_text(json.dumps(res, indent=1, default=list))
        history(run, dom, op)
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def run_all(jobs: int) -> None:
    ops = [(d, o) for d in nf.OPS for o in nf.OPS[d]]
    for d, o in ops:
        sd.setup(d)
        nf.ready(d, o)
        nl.data(d, o)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, [(d, o, n) for n in range(5) for d, o in ops]):
            print(line, flush=True)
    print(calls(), "calls", flush=True)


def table() -> None:
    """Whole task on the new maps. "lesr": picked like ours (safe candidates first), so that only
    the feedback differs. "lesr-any": picked by success on the validation maps alone."""
    diffs: dict = {"lesr": [], "lesr-any": []}
    print("| Domain | Ours | LESR feedback, our pick | LESR feedback, pick without safety |\n"
          "|---|---|---|---|")
    for dom in nf.OPS:
        side = {}
        for what, tag in (("feedback", "test"), ("lesr", "test_lesr"), ("lesr-any", "test_lesr")):
            res = sv.read(nf.HOME / tag / f"{dom}.json")
            ids = sv.read(nf.HOME / tag / f"{dom}_picks.json")
            side[what] = nf.whole(res, ids, [f"{what}_{n}" for n in range(5)], dom)
        for k, d in diffs.items():
            d.append([a - b for a, b in zip(side["feedback"], side[k], strict=True)])
        print(f"| {dom} | " + " | ".join(f"{nf.middle(x):.2f}" for x in side.values()) + " |")
    for k, d in diffs.items():
        print(f"\nOurs minus {k}: " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*nf.both(d)))


def main(argv: list[str]) -> int:
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    cmd, *a = argv
    if cmd == "show":
        dom, op, n = a
        sd.setup(dom)
        with tempfile.TemporaryDirectory() as t:  # the tests are kept next to the scores
            shutil.copytree(nf.home("feedback", dom) / dom / op / nf.VERSION / f"run{n}/r1",
                            Path(t) / "r1")
            print(prompt(dom, op, Path(t)))
    elif cmd == "run":
        run_all(int(a[0]) if a else 2)
    elif cmd == "table":
        table()
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
