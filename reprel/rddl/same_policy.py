"""Baseline: the LLM writes the policy itself, with no abstraction and no Q-values
(results/studies/llm_policy/PLAN.md). The same operators, facts, functions, model and number of
calls as our method; the feedback is how the policy does on the training maps.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1
    python -m reprel.rddl.same_policy show DOMAIN OP           # the prompt of round 1, no LLM
    python -m reprel.rddl.same_policy run [jobs]               # at most 240 Haiku calls
    python -m reprel.rddl.same_policy validate DOMAIN [jobs]   # every policy, validation maps
    python -m reprel.rddl.same_policy test DOMAIN [jobs]       # the picks, whole task, new maps
    python -m reprel.rddl.same_policy table
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import re
import signal
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import grid_domains as gd
from . import grid_run as gr
from . import grid_task as gt
from . import prompt_ablation as pa
from . import same_d2l_slack as sd
from . import same_exact as se
from . import same_measures as sm
from . import same_no_feedback as nf
from . import same_no_loops as nl
from . import same_planar as sl
from . import same_prompt as sp
from . import same_validate as sv
from . import same_validate_exact as sx
from .propose_runs import screen

HOME = Path("results/studies/llm_policy")
OUT, MOST, ROUNDS = HOME / "proposals", 240 if nf.VERSION == "through" else 210, 3
SECONDS = 600  # for one policy on all training states
STARTS = 60  # training episodes that the reward is measured on
TASK = (
    "Write the policy: a function policy(s, P, actions) that returns the list of the actions to "
    "take in the state s. 'actions' is the list of the applicable actions; return only members of "
    "it. If you return more than one, one of them is drawn at random, so all of them must be good. "
    "An empty list means that the agent gives up. Rules: ")
ANSWER = ('Answer with JSON only: {"candidates": [ ... 4 candidates ... ]}, each {"idea": one '
          'sentence, "code": "def policy(s, P, actions):\\n    ..."}.')
GOAL = ("Goal: from every state the agent must reach the end of the subtask, without a loop and "
        "without failing it, in as few steps as possible.")


# ------------------------------------------------------------------ a policy as code
class Policy:
    """``best(env, member)``: the rows of the actions that the code returns. An error at test time
    means that the agent gives up; ``strict`` raises it (training maps)."""

    def __init__(self, dom: str, code: str, strict: bool = False) -> None:
        self.dom, self.strict, self.memo = dom, strict, {}
        self.f = sp.compile_fn(code)

    def best(self, env: gd.Env, m: int) -> list[int]:
        key = (id(env), m)
        if key not in self.memo:
            try:
                self.memo[key] = self._rows(env, m)
            except Exception:  # noqa: BLE001 - the LLM's code
                if self.strict:
                    raise
                self.memo[key] = []
        return self.memo[key]

    def _rows(self, env: gd.Env, m: int) -> list[int]:
        s, p, acts = given(self.dom, env, m)
        got = self.f(s, p, list(acts))
        got = [] if got is None else [got] if isinstance(got, dict) else list(got)
        if any(not isinstance(x, dict) or x not in acts for x in got):
            raise ValueError("policy returned something that is not in 'actions'")
        return [r for r, a in enumerate(acts) if a in got]


def given(dom: str, env: gd.Env, m: int) -> tuple:
    """What the code of ``same_prompt`` and ``same_exact.llm_code`` sees."""
    if dom not in se.OPS:
        gp = sp.gp
        return gp.view(env.dom, env.members[m][1]), env.binding(m), gp.acts(env, m)
    s = env.members[m][1]
    cells = sp._names(frozenset(sl.OLD[dom][0](s)["free"]))  # noqa: SLF001
    acts = []
    for a, (_, _, t) in zip(env.act_names[m], env.rows(m), strict=True):
        b = sp.Action(sp._rename(sl.OLD[dom][1](a), cells))  # noqa: SLF001
        b.after = sl.view(dom, t)
        acts.append(b)
    return sl.view(dom, s), next(iter(env.binding(m).values())), acts


def limited(seconds: int, f: Callable[[], object]) -> object:
    def stop(*_: object) -> None:
        raise TimeoutError(f"the policy needs more than {seconds} seconds on the training states")
    old = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        return f()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# ------------------------------------------------------------------ the result on the training maps
def _good(dom: str, op: str, code: str) -> np.ndarray:
    train, p = nl.data(dom, op)
    policy, good = Policy(dom, code, strict=True), np.zeros(len(p.to), bool)
    for m in range(train.n):
        good[[int(train.first[m]) + r for r in policy.best(train.env, m)]] = True
    return good


def judge(dom: str, op: str, cand: dict) -> dict:
    """"lost": the share of training states from which the policy can get into a loop that it never
    leaves, fail, or give up (``same_no_loops.judge`` for abstractions). Reward per episode and
    the first failures as examples."""
    train, p = nl.data(dom, op)
    try:
        screen(cand["code"])
        good = limited(SECONDS, lambda: _good(dom, op, cand["code"]))
    except Exception as e:  # noqa: BLE001 - the LLM's code
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    alive = p.dist[:p.n] < nl.ds.DEAD
    rows = np.flatnonzero(good)
    shut = ~nl.reaches(p, rows, (p.to[rows] == -1) | (p.to[rows] >= p.n)) & alive
    lost = (nl.reaches(p, rows, p.to[rows] == -2, shut) | shut) & alive
    policy = Policy(dom, cand["code"])
    r = sm.measure(train.env, starts(train), policy.best)
    return {"lost": float(lost.sum() / alive.sum()), "reward": r["reward"],
            "reached": r["reached"], "examples": examples(dom, op, good, shut, alive)}


def starts(train: gr.gm.Train) -> list[tuple[int, int]]:
    """Training episodes with the fewest steps to the end, as ``same_measures.setup``."""
    if isinstance(train.env, se.Env):
        return sx.starts(train.env)[:STARTS]
    eps, out = train.episodes(), []
    for k in np.random.default_rng(0).permutation(len(eps)):
        d = gd.fewest_steps(train.env, eps[k])
        if d is not None:
            out.append((eps[k], d))
        if len(out) == STARTS:
            break
    return out


def examples(dom: str, op: str, good: np.ndarray, shut: np.ndarray, alive: np.ndarray
             ) -> list[dict]:
    """Up to ``same_no_loops.EXAMPLES`` of each kind: loops, failures, states without an action."""
    _, p = nl.data(dom, op)
    rng = np.random.default_rng(0)

    def some(states: np.ndarray, most: int = 50) -> list[int]:
        return sorted(rng.permutation(states)[:most].tolist())
    acts = np.zeros(p.n, bool)
    acts[p.state[good]] = True
    ways = [w for m in some(np.flatnonzero(shut & acts)) if (w := nl.cycle(p, good, m))]
    out, used = [], set()
    for w in sorted(ways, key=len):
        if (key := frozenset(p.state[w].tolist())) not in used and len(used) < nl.EXAMPLES:
            used.add(key)
            out.append({"kind": "loop", "steps": len(w), "states": [
                say(dom, op, int(p.state[r]), int(r)) for r in w[:nl.SHOWN]]})
    bad = [r for r in np.flatnonzero(good & (p.to == -2)) if alive[p.state[r]]]
    out += [{"kind": "failure", "states": [say(dom, op, int(p.state[r]), int(r))]}
            for r in some(np.array(bad, int), nl.EXAMPLES)]
    out += [{"kind": "no action", "states": [say(dom, op, m, None)]}
            for m in some(np.flatnonzero(alive & ~acts), nl.EXAMPLES)]
    return out


def say(dom: str, op: str, m: int, r: int | None) -> dict:
    """The state and the action that was taken. Nothing about Q-values or optimal actions."""
    train, _ = nl.data(dom, op)
    x = nl._state(dom, op, m)  # noqa: SLF001
    taken = "none" if r is None else nl._action(dom, op, m, r - int(train.first[m]))  # noqa: SLF001
    return {"P": x["P"], "s": x["s"], "action taken": taken}


# ------------------------------------------------------------------ the prompt
def swap(text: str, pattern: str, new: str) -> str:
    out, n = re.subn(pattern, lambda _: new, text)
    if n != 1:
        raise ValueError(f"{n} places for {pattern!r}")
    return out


def first_prompt(dom: str, op: str) -> str:
    """Our prompt of round 1 with a policy in place of the abstraction."""
    none = Path("/nonexistent")
    text = (sl.prompt if dom in se.OPS else sp.prompt)(dom, op, nf.VERSION, none)
    text = swap(text, r"You design a compact abstraction for one subtask", "You write the policy "
                "for one subtask")
    text = swap(text, r"Abstraction already found by [^\n]*\n", "")
    names = re.search(r"So features must NOT name ([^.]*?),? and must have a fixed number[^.]*\.",
                      text)
    if not names:
        raise ValueError("the sentence on names has changed")
    text = text.replace(names[0], f"So the policy must NOT name {names[1]}.")
    text = swap(text, r" The agent has learned nothing for an abstract state[^\n]*", "")
    text = swap(text, r"Write state features f\(s, P\)[^\n]*?Rules: ", TASK)
    text = swap(text, r"Features must not compute a plan", "The policy must not compute a plan")
    text = swap(text, r"change works only with the action a that an action feature is given: a "
                r"state feature cannot use it, and neither function accepts",
                "change works only with a member of 'actions', and neither function accepts")
    text = swap(text, r"no imports; small hashable return values[.;]?", "no imports, no while "
                "loops and no classes.")
    text = swap(text, r"Goal: in every abstract state some abstract action must be optimal.*", GOAL)
    text = text[:text.index("\nAnswer with JSON only")]
    if re.search(r"abstract|feature|optimal|Q\*|Q-value", text):
        raise ValueError("words on abstractions are left: " + re.search(
            r".{40}(abstract|feature|optimal|Q\*|Q-value).{20}", text)[0])
    return text + "\n" + ANSWER + "\n"


def rank(h: dict) -> tuple:
    r = h["result"]
    return (9,) if "error" in r else (r["lost"], -r["reward"], h["round"], h["index"])


def history(run: Path, dom: str, op: str) -> list[dict]:
    """Every policy of a run, best on the training maps first."""
    name, out = pa.tag(dom, op), []
    for f in sorted(run.glob(f"r*/scores_{name}.json")):
        cands = json.loads((f.parent / f"answer_{name}.json").read_text())["candidates"]
        out += [{"round": int(f.parent.name[1:]), "index": i, "cand": c, "result": r}
                for i, (c, r) in enumerate(zip(cands, json.loads(f.read_text()), strict=True))]
    return sorted(out, key=rank)


def prompt(dom: str, op: str, run: Path) -> str:
    text, hist = first_prompt(dom, op), history(run, dom, op)
    if not hist:
        return text
    lines = ["", "Earlier policies, best first, on the training maps:"]
    for h in hist[:8]:
        r, tag = h["result"], f"- r{h['round']}c{h['index']}"
        lines.append(f"{tag}: {h['cand'].get('idea', '')} " + (
            f"ERROR {r['error']}" if "error" in r else
            f"From {100 * r['lost']:.1f}% of the training states the agent can get into a loop "
            f"forever, fail or give up; mean reward per episode {r['reward']:.2f}."))
    top = next((h for h in hist if h["result"].get("lost") != 0), None)
    for h in [hist[0]] + [top] * (top is not None and top is not hist[0]):
        lines += ["", f"The code of r{h['round']}c{h['index']}:", h["cand"]["code"]]
    if top and "error" not in top["result"]:
        lines += ["", f"Loops and failures of r{top['round']}c{top['index']} (for each state: "
                  "the action that the agent takes):"]
        for e in top["result"]["examples"]:
            n = e.get("steps", 0)
            some = f" The first {nl.SHOWN} of its states" if n > nl.SHOWN else " Its states"
            lines.append({"loop": f"Loop: after {n} step{'s' * (n > 1)} the agent is back in the "
                                  f"first state.{some}, in order:",
                          "failure": "Failure: this action fails the subtask:",
                          "no action": "No action: the policy returns an empty list:"}[e["kind"]])
            lines += [json.dumps(s, default=list) for s in e["states"]]
    return text + "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the calls
def calls() -> int:
    return len(list(OUT.glob(f"*/*/{nf.VERSION}/run*/r[123]/reply_*.json")))


def parse(text: str) -> dict:
    """The answer, with the checks of ``propose_runs.parse`` for a policy's code. Code that is not
    allowed is an error of that one candidate, which the next round shows."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    ans = json.loads(m[1] if m else text[text.index("{"):text.rindex("}") + 1])
    if not ans["candidates"] or not all(isinstance(c["code"], str) for c in ans["candidates"]):
        raise ValueError("no candidates")
    return ans


def ask(text: str, rd: Path, name: str) -> dict:
    old, pa.parse = pa.parse, parse
    try:
        return pa.ask(text, rd, name)
    finally:
        pa.parse = old


def folder(dom: str, op: str, n: int) -> Path:
    return OUT / dom / op / nf.VERSION / f"run{n}"


def chain(job: tuple) -> str:
    dom, op, n = job
    sd.setup(dom)
    run, name = folder(dom, op, n), pa.tag(dom, op)
    try:
        for r in range(1, ROUNDS + 1):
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
                f.write_text(json.dumps(ask(text, rd, name), indent=1))
            res = [judge(dom, op, c) for c in json.loads(f.read_text())["candidates"]]
            done.write_text(json.dumps(res, indent=1, default=str))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def run_all(jobs: int) -> None:
    ops = [(d, o) for d in nf.OPS for o in nf.OPS[d]]
    for d, o in ops:
        sd.setup(d)
        nl.data(d, o)  # before the fork
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, [(d, o, n) for n in range(5) for d, o in ops]):
            print(line, flush=True)
    print(calls(), "calls", flush=True)


# ------------------------------------------------------------------ validation and test maps
CASES: dict = {}


def validation() -> str:
    return "validation" + ("" if nf.VERSION == "through" else f"_{nf.VERSION}")


def runs(dom: str, op: str, n: int) -> list[dict]:
    hs = history(folder(dom, op, n), dom, op)
    if {h["round"] for h in hs} != set(range(1, ROUNDS + 1)):
        raise SystemExit(f"{dom} {op} run {n} is not complete")
    return hs


def _validate(j: tuple) -> tuple:
    dom, n, op, h = j
    env, some, limit = CASES[op]
    p = Policy(dom, h["cand"]["code"])
    return f"{n}|{op}|{sv.cid(h)}", nf.alone(env, some, limit, p.best)


def validate(dom: str, jobs: int) -> None:
    """The maps, starts and measure on which our candidates are picked."""
    f = HOME / validation() / f"{dom}.json"
    res = sv.read(f)
    if dom in se.OPS:
        if " " not in sx.SET["boxworld"]:
            raise SystemExit("set BOXWORLD_NEW=1")
        sx.setup(dom, nf.VERSION, sx.SET[dom])
        CASES.update({op: (env, sx.starts(env), sx.TASK.horizon)
                      for op, env in sx.TASK.env.items()})
    else:
        sd.setup(dom)
        for op in nf.OPS[dom]:
            env = gr.test_env(dom, op, sv.VALIDATION[dom])
            CASES[op] = env, gr.test_starts(
                env, sv.HOME / "validation" / f"starts_{dom}_{op}.json"), gt.HORIZON
    todo = [(dom, n, op, h) for op in nf.OPS[dom] for n in range(5) for h in runs(dom, op, n)
            if "error" not in h["result"] and f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
        for k, r in pool.imap_unordered(_validate, todo):
            res[k] = r
            sv.write(f, res)
    print(dom, len(res), "policies", flush=True)


def picks(dom: str) -> dict[int, dict[str, dict] | None]:
    """Run -> operator -> the policy with the highest success on the validation maps; ties by the
    order on the training maps. None if an operator has no policy that runs."""
    val, out = sv.read(HOME / validation() / f"{dom}.json"), {}
    for n in range(5):
        got = {}
        for op in nf.OPS[dom]:
            hs = [h for h in runs(dom, op, n) if "error" not in h["result"]]
            if hs:
                got[op] = min(hs, key=lambda h: (
                    -round(val[f"{n}|{op}|{sv.cid(h)}"]["done"], 2), rank(h)))  # noqa: B023
        out[n] = got if len(got) == len(nf.OPS[dom]) else None
    return out


class Agent(gt.Table):
    """A policy in ``grid_task``."""

    def __init__(self, p: Policy) -> None:  # noqa: D107
        self.p = p

    def best(self, env: gd.Env, m: int) -> list[int]:
        return self.p.best(env, m)


def _exact(j: tuple) -> tuple:
    dom, i, codes, s = j
    return i, s, se.success(sx.TASK, {op: Policy(dom, c) for op, c in codes.items()},
                            random.Random(s))


def _grid(j: tuple) -> tuple:
    dom, i, codes, t, s = j
    agents = {op: Agent(Policy(dom, c)) for op, c in codes.items()}
    return i, t, s, nf.per_map(gt.Task(dom, t), agents, CASES["starts"][t], s)


def test(dom: str, jobs: int, f: Path | None = None, names: dict | None = None) -> None:
    """Success of every map, as ``same_no_feedback.test``. ``names``: name -> (id, operator ->
    policy), as ``same_no_feedback.names_of``; without it the picks of ``picks``."""
    f = f or HOME / "test" / f"{dom}.json"
    names = names or {
        f"policy_{n}": (f"policy{n}:" + ",".join(sv.cid(p[op]) for op in nf.OPS[dom]), p)
        for n, p in picks(dom).items() if p}
    res = sv.read(f)
    sv.write(f.with_name(f"{dom}_picks.json"), {k: i for k, (i, _) in names.items()})
    codes = {i: {op: h["cand"]["code"] for op, h in p.items()} for i, p in names.values()}
    if dom in se.OPS:
        for t in nf.TESTS[dom]:
            todo = [(dom, i, c, s) for i, c in codes.items() for s in gr.SEEDS
                    if f"{i}|{t}|{s}" not in res]
            if not todo:
                continue
            sx.setup(dom, nf.VERSION, t)
            with mp.get_context("fork").Pool(jobs) as pool:
                for i, s, r in pool.imap_unordered(_exact, todo):
                    res[f"{i}|{t}|{s}"] = r
                    sv.write(f, res)
            print(dom, t, "done", flush=True)
        return
    sd.setup(dom)
    CASES["starts"] = {t: gt.saved_starts(dom, t) for t in nf.TESTS[dom]}
    todo = [(dom, i, c, t, s) for s in gr.SEEDS for t in nf.TESTS[dom] for i, c in codes.items()
            if f"{i}|{t}|{s}" not in res]
    print(len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for i, t, s, r in pool.imap_unordered(_grid, todo):
            res[f"{i}|{t}|{s}"], res[f"{i}|{t}|{s}|twice"] = r
            sv.write(f, res)


def table() -> None:
    """Whole task on the new maps against our method (feedback pi*, 12 candidates)."""
    diffs = []
    print("| Domain | LLM writes the policy | Ours | Difference |\n|---|---|---|---|")
    for dom in nf.OPS:
        side = {}
        for what, home, names in (("policy", HOME, "policy"), ("ours", nf.HOME, "feedback")):
            res = sv.read(home / "test" / f"{dom}.json")
            ids = sv.read(home / "test" / f"{dom}_picks.json")
            side[what] = nf.whole(res, ids, [f"{names}_{n}" for n in range(5)], dom)
        d = [a - b for a, b in zip(side["policy"], side["ours"], strict=True)]
        diffs.append(d)
        print(f"| {dom} | {nf.middle(side['policy']):.2f} | {nf.middle(side['ours']):.2f} | "
              "{:+.2f} [{:+.2f}, {:+.2f}] |".format(*nf.both([d])))
    print("\nPolicy minus ours, mean over domains: {:+.3f} [{:+.3f}, {:+.3f}]".format(
        *nf.both(diffs)))
    print("\n| Operator | Policies that run | Reach the end from every training state | "
          "Best success on the validation maps, mean of 5 runs |\n|---|---|---|---|")
    for dom in nf.OPS:
        val = sv.read(HOME / "validation" / f"{dom}.json")
        for op in nf.OPS[dom]:
            hs = [(n, h) for n in range(5) for h in runs(dom, op, n)]
            ok = [(n, h) for n, h in hs if "error" not in h["result"]]
            top = [max((val[f"{k}|{op}|{sv.cid(h)}"]["done"] for k, h in ok if k == n),
                       default=0) for n in range(5)]
            print(f"| {dom} {op} | {len(ok)} of {len(hs)} | "
                  f"{sum(h['result']['lost'] == 0 for _, h in ok)} | {np.mean(top):.2f} |")


def main(argv: list[str]) -> int:
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    cmd, *a = argv
    if cmd == "show":
        sd.setup(a[0])
        print(first_prompt(*a))
    elif cmd == "run":
        run_all(int(a[0]) if a else 2)
    elif cmd in ("validate", "test"):
        {"validate": validate, "test": test}[cmd](a[0], int(a[1]) if len(a) > 1 else 4)
    elif cmd == "table":
        nf.MARK = "|twice" if "twice" in a else ""
        table()
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
