"""The original LESR (Wang et al., ICML 2024) on Gold Miner and CraftWorld
(results/studies/lesr/PLAN.md, "Original version"). Their prompts, loop, network and trainer are
imported from their own folder and not copied; only what the plan names is changed.

    export LESR_HOME=/path/to/LESR PYTHONHASHSEED=0 GRID_SAMPLED=1 OMP_NUM_THREADS=1
    python -m reprel.rddl.lesr_original check DOMAIN [steps]    # no LLM: environment and time
    python -m reprel.rddl.lesr_original plain DOMAIN SEED       # TD3 on the plain state, no LLM
    python -m reprel.rddl.lesr_original search DOMAIN RUN       # 21 calls and all trainings; runs
                                                                # 1 and 2 only if run 0 learned
    python -m reprel.rddl.lesr_original test DOMAIN             # new maps of the training sizes
    python -m reprel.rddl.lesr_original cycles DOMAIN           # plain TD3: do its episodes loop?
    python -m reprel.rddl.lesr_original table
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import typing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import grid_sampled as gs
from . import grid_task as gt
from . import lesr_env as le
from . import same_no_feedback as nf
from . import same_prompt as sp
from . import same_validate as sv
from .propose_runs import ASK, BANNED

HOME = Path("results/studies/lesr/original")
WORK = Path(os.environ.get("LESR_WORK", "/tmp/lesr_work")).resolve()  # networks; not in git
SAMPLES, ROUNDS, RUNS, MOST = 6, 3, 3, 160  # K and I of the paper; MOST: calls, repeats included
SMALL, FULL, SEEDS = 100_000, 300_000, 3  # N_small and N (theirs: 800k and 1M), final networks
WEIGHT = 0.02  # of the intrinsic reward, theirs for MuJoCo
ENOUGH = 0.05  # share of finished episodes that one candidate of run 0 must exceed for more runs
NOISE, DRAWS = 0.1, 5  # of the actions in training: --expl_noise, lesr_train.py line 94
TRIES = 12  # answers asked for in one round until SAMPLES of them run
PLAIN = ("import numpy as np\n\n\ndef revise_state(s):\n    return s\n\n\n"
         "def intrinsic_reward(updated_s):\n    return 0.0\n")


def lesr_home() -> Path:
    return Path(os.environ["LESR_HOME"]).resolve()


# ------------------------------------------------------------------ their prompts
def theirs(dom: str) -> types.ModuleType:
    """Their ``lesr_main`` with our table of observations. The modules that it needs for the GPT
    calls and tmux are empty here."""
    import pandas as pd

    for m in ("openai", "libtmux", "psutil", "pynvml", "requests"):
        if m not in sys.modules and importlib.util.find_spec(m) is None:
            sys.modules[m] = types.ModuleType(m)
    spec = importlib.util.spec_from_file_location("lesr_main", lesr_home() / "lesr_main.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    table = WORK / f"observations_{dom}.xlsx"
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([[k, text, unit, le.TASK[dom]] for k, (text, unit) in enumerate(le.lines(dom))]
                 ).to_excel(table, sheet_name=name(dom).split("-")[0].lower(), header=False,
                            index=False)
    main.args = argparse.Namespace(env=name(dom), observation_path=str(table),
                                   sample_count=SAMPLES)
    return main


def name(dom: str) -> str:
    return le.IDS[dom]


def dialog_text(dialog: list[dict]) -> str:
    """Their chat as one text, because the command line takes one."""
    if len(dialog) == 1:
        return dialog[0]["content"]
    return "\n\n".join(f"[{d['role']}]\n{d['content']}" for d in dialog) + "\n\n[assistant]\n"


def calls() -> int:
    return len(list(HOME.glob("*/run*/round*/reply_*.json")))


def ask(dialog: list[dict], f: Path) -> str:
    """One call of the LLM; the prompt and the whole reply are saved. A saved reply is reused."""
    if not f.exists():
        if calls() >= MOST:
            raise RuntimeError(f"{MOST} calls are used")
        text = dialog_text(dialog)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.with_name(f.name.replace("reply", "prompt").replace(".json", ".txt")).write_text(text)
        with tempfile.TemporaryDirectory() as empty:
            p = subprocess.run([*ASK, "--output-format", "json"], input=text, text=True,
                               capture_output=True, cwd=empty, timeout=900)
        f.write_text(p.stdout or p.stderr)
    return json.loads(f.read_text())["result"]


# ------------------------------------------------------------------ their code from the answers
MODULES = {"heapq", "collections", "itertools", "math"}  # may be imported besides numpy
NAMES = {"functools": {"lru_cache", "cache", "reduce", "partial"},  # only as "from ... import"
         "bisect": {"bisect", "bisect_left", "bisect_right", "insort"},
         # not every name in ``typing``: it also holds ``sys``, and ``get_type_hints`` runs strings
         "typing": {x for x in typing.__all__ if "_" not in x}}
FILES = {"load", "save", "savez", "savetxt", "loadtxt", "fromfile", "tofile", "memmap",
         "genfromtxt", "ctypeslib", "lib", "f2py", "testing"}


def cut(answer: str) -> str:
    """The first code block with both functions. Without one, the code as theirs cuts it out."""
    for block in re.findall(r"```(?:python)?[ \t]*\n(.*?)```", answer, re.S):
        if "def revise_state" in block and "def intrinsic_reward" in block:
            return block
    end = answer.rindex("return")
    stop = answer.find("\n", end)
    return answer[answer.index("import numpy as np"):
                  len(answer) if stop < 0 else stop + 1].replace("`", "") + "\n"


def screen(code: str) -> None:
    """As ``propose_runs.screen``, but numpy and ``MODULES`` may be imported, loops are allowed, and
    a name may start with one underscore (not an attribute or an imported name)."""
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, ast.Import):
            bad = [a.name for a in n.names if a.name not in MODULES
                   and (a.name, a.asname) != ("numpy", "np")]
        elif isinstance(n, ast.ImportFrom):
            bad = [a.name for a in n.names if n.level or a.name.startswith("_") or a.name == "*"
                   or not (n.module in MODULES or a.name in NAMES.get(n.module, ()))]
        elif isinstance(n, ast.Global | ast.ClassDef):
            bad = [type(n).__name__]
        elif isinstance(n, ast.Attribute):
            bad = [n.attr] * (n.attr.startswith("_") or n.attr in BANNED - {"min", "max"} | FILES)
        elif isinstance(n, ast.Name):
            bad = [n.id] * (n.id.startswith("__") or n.id in BANNED - {"min", "max"} | FILES)
        else:
            continue
        if bad:
            raise ValueError(f"not allowed: {bad[0]}")


def sample(dom: str, n: int = 1500) -> list[np.ndarray]:
    env, rng = le.MapEnv(dom, seed=1), np.random.default_rng(1)
    out = [env.reset()[0]]
    while len(out) < n:
        s, _, over, _, _ = env.step(rng.random(env.action_space.shape))
        out.append(s)
        if over or len(out) % 100 == 0:
            out.append(env.reset()[0])
    return out


def runs(dom: str, code: str) -> int:
    """Checks an answer on states of the environment (theirs: on one random vector), so that no
    training fails later. The new number of dimensions."""
    screen(code)
    space: dict = {}
    exec(compile(code, "lesr", "exec"), space)  # noqa: S102 - screened above
    dims = set()
    for s in [np.zeros(len(le.lines(dom))), *sample(dom)]:
        new = space["revise_state"](s.copy())
        if not np.array_equal(new[:len(s)], s) or not np.isfinite(new).all():
            raise ValueError("the state is not kept, or a new entry is not finite")
        r = float(space["intrinsic_reward"](new))
        if not -100 <= r <= 100:
            raise ValueError(f"intrinsic reward {r}")
        dims.add(new.shape)
    if len(dims) != 1 or len(new.shape) != 1:
        raise ValueError(f"shapes {dims}")
    return new.shape[0]


# ------------------------------------------------------------------ their trainer
def train(dom: str, code: Path, tag: str, steps: int, seed: int, w: float = WEIGHT,
          first: int = 25_000) -> dict:
    """Runs their ``lesr_train.py`` as it is. ``first``: random steps before the training starts
    (theirs). {"score": mean of the last ten evaluations, "lipschitz": one constant per entry};
    the networks stay in ``WORK``."""
    d = WORK / dom
    (d / "models").mkdir(parents=True, exist_ok=True)
    (d / "results").mkdir(exist_ok=True)
    res, lip = d / f"{tag}_result.npy", d / f"{tag}_lipschitz.npy"
    if not lip.exists():
        env = {**os.environ, "LESR_SEED": str(seed), "LESR_HOME": str(lesr_home()),
               "OMP_NUM_THREADS": "1",
               "PYTHONPATH": os.pathsep.join([str(code.parent.resolve()), str(Path.cwd())])}
        t0 = time.time()
        with (d / f"{tag}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", "reprel.rddl.lesr_keep", "--env",
                 f"reprel.rddl.lesr_env:{name(dom)}", "--revise_path", code.stem, "--version", tag,
                 "--sid_result_path", str(res), "--corr_result_path", str(lip), "--seed", str(seed),
                 "--max_timesteps", str(steps), "--intrinsic_w", str(w),
                 "--start_timesteps", str(first)],
                cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        (d / f"{tag}_seconds.txt").write_text(f"{time.time() - t0:.0f}")
    return {"score": float(np.load(res)[-10:, 0].mean()),
            "lipschitz": np.abs(np.load(lip)).tolist(),
            "seconds": int((d / f"{tag}_seconds.txt").read_text())}


def search(dom: str, n: int, small: int = SMALL, full: int = FULL) -> None:
    """Their main loop for one run. Finished calls and trainings are reused."""
    if n and not learned(dom):
        print(f"{dom}: no candidate of run 0 finishes more than {ENOUGH:.0%} of the episodes on "
              "the training maps; no further run", flush=True)
        return
    main, d = theirs(dom), HOME / dom / f"run{n}"
    first, _ = main.init_prompt()
    dim, dialog = len(le.lines(dom)), [{"role": "user", "content": first}]
    results, hints, best = [], [], []
    for it in range(ROUNDS):
        rd, codes, dims, answers, k = d / f"round{it}", [], [], [], 0
        while len(codes) < SAMPLES:
            if k >= TRIES:
                raise RuntimeError(f"{rd}: only {len(codes)} of {TRIES} answers run")
            answer = ask(dialog, rd / f"reply_{k}.json")
            f = rd / f"lesr_{dom}_{n}_{it}_{k}.py"
            k += 1
            try:
                code = cut(answer)
                dims.append(runs(dom, code))
            except Exception as e:  # noqa: BLE001 - the LLM's code
                f.with_suffix(".error").write_text(f"{type(e).__name__}: {e}")
                continue
            f.write_text(code)
            codes.append(f)
            answers.append(answer)
        seeds = [1000 * n + 10 * it + j for j in range(len(codes))]
        with ThreadPoolExecutor(int(os.environ.get("LESR_JOBS", 1))) as pool:
            got = list(pool.map(lambda f, s: train(dom, f, f.stem, small, s), codes, seeds))
        scores = [g["score"] for g in got]
        j = int(np.argmax(scores))
        best.append((scores[j], str(codes[j])))
        (rd / "scores.json").write_text(json.dumps(
            [{"code": f.name, "dimensions": m, **g, **on_training(
                dom, actor(dom, f.stem, s, f.read_text()))} for f, m, g, s in zip(
                codes, dims, got, seeds, strict=True)], indent=1))  # the LLM is told only theirs
        print(f"{d} round {it}: scores {np.round(scores, 2).tolist()}", flush=True)
        ask_for, told = main.get_cot_prompt([f.read_text() for f in codes], scores, j,
                                            [g["lipschitz"] for g in got], dims, dim)
        results.append(told)
        hints.append(ask([*dialog, {"role": "assistant", "content": answers[j]},
                          {"role": "user", "content": ask_for}], rd / "reply_hints.json"))
        dialog = [{"role": "user", "content": main.get_next_iteration_prompt(results, hints)}]
    code = Path(max(best)[1])
    with ThreadPoolExecutor(int(os.environ.get("LESR_JOBS", 1))) as pool:
        last = list(pool.map(lambda s: train(dom, code, f"final_{dom}_{n}_{s}", full,
                                             5000 + 100 * n + s), range(SEEDS)))
    (d / "final.json").write_text(json.dumps(
        {"code": str(code), "scores": [x["score"] for x in last],
         "seconds": [x["seconds"] for x in last]}, indent=1))
    print(f"{d} final: {[round(x['score'], 2) for x in last]}", flush=True)


def learned(dom: str) -> bool:
    """Whether any of the 18 candidates of run 0 finishes more than ``ENOUGH`` of the episodes."""
    files = [HOME / dom / "run0" / f"round{it}" / "scores.json" for it in range(ROUNDS)]
    return max(x["finished"] for f in files for x in json.loads(f.read_text())) > ENOUGH


def curve(dom: str, seed: int) -> list[dict]:
    """Plain TD3 on the training maps after every 100k steps."""
    tag = f"plain_{dom}_{seed}"
    out = [{"steps": n, **on_training(dom, actor(dom, tag, 9000 + seed, PLAIN, n))}
           for n in range(SMALL, FULL + 1, SMALL)]
    f = HOME / "plain" / f"{dom}_{seed}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def plain(dom: str, seed: int, steps: int = FULL, tag: str = "plain", first: int = 25_000
          ) -> dict:
    f = WORK / dom / "lesr_plain.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(PLAIN)
    return train(dom, f, f"{tag}_{dom}_{seed}", steps, 9000 + seed, 0.0, first)


# ------------------------------------------------------------------ new maps of the training sizes
def actor(dom: str, tag: str, seed: int, code: str, steps: int = 0):  # noqa: ANN201
    """state -> scores, with the network as it was after ``steps`` (0: the last step)."""
    import torch

    sys.path.insert(0, str(lesr_home()))
    import TD3  # theirs

    space: dict = {}
    screen(code)
    exec(compile(code, "lesr", "exec"), space)  # noqa: S102 - screened
    dim = len(space["revise_state"](np.zeros(len(le.lines(dom)))))
    net = TD3.Actor(dim, len(le.ACTIONS[dom]), 1.0)
    f = f"{tag}_seed{seed}" + (f"_{steps}" if steps else "") + "_actor"
    net.load_state_dict(torch.load(WORK / dom / "models" / f, map_location="cpu",
                                   weights_only=True))
    return lambda s: net(torch.tensor(space["revise_state"](s).reshape(1, -1), dtype=torch.float32)
                         ).detach().numpy().ravel()


def noisy(act, seed: int):  # noqa: ANN001, ANN201
    """The network with the noise that theirs adds in training (lesr_train.py, lines 217 to 220)."""
    rng = np.random.default_rng(seed)

    def f(s: np.ndarray) -> np.ndarray:
        a = act(s)
        return (a + rng.normal(0, NOISE, a.shape)).clip(-1, 1)

    return f


def play(dom: str, act, maps: list[tuple]) -> list[list[tuple[bool, float]]]:  # noqa: ANN001
    """(done within the step limit, reward) of every start of every (map, starts)."""
    env, out = le.MapEnv(dom, seed=0), []
    for i, starts in maps:
        out.append([])
        for s0 in starts:
            s, how, total = env.start(i, s0), None, 0.0
            for _ in range(le.HORIZON):
                s, r, over, _, info = env.step(act(s))
                total += r
                if over:
                    how = info["end"]
                    break
            out[-1].append((how == "done", total))
    return out


def success(dom: str, act) -> list[float]:  # noqa: ANN001
    """The share of starts that are done, for every test map."""
    return [float(np.mean([d for d, _ in x])) for x in play(
        dom, act, [(i, i.starts) for i in le.testing(dom)])]


def some_starts(dom: str) -> list[tuple]:
    return [(i, [i.starts[k] for k in sorted({0, len(i.starts) // 2, len(i.starts) - 1})])
            for i in le.training(dom)]


def on_training(dom: str, act) -> dict[str, float]:  # noqa: ANN001
    """Share of finished episodes and reward per episode on every training map, from at most three
    starts that are spread evenly over the saved ones."""
    x = [y for m in play(dom, act, some_starts(dom)) for y in m]
    return {"finished": float(np.mean([d for d, _ in x])),
            "reward": float(np.mean([r for _, r in x]))}


def cycles(dom: str) -> list[dict]:
    """The final plain networks on the training maps. The network and the map are deterministic, so
    an episode that comes back to a state repeats the same steps until the limit."""
    env, out = le.MapEnv(dom, seed=0), []
    for seed in range(SEEDS):
        act, open_, loops, lengths = actor(dom, f"plain_{dom}_{seed}", 9000 + seed, PLAIN), 0, 0, []
        for i, starts in some_starts(dom):
            for s0 in starts:
                s, seen, back = env.start(i, s0), {}, None
                for k in range(le.HORIZON):
                    back = back or (k - seen[env.state] if env.state in seen else None)
                    seen.setdefault(env.state, k)
                    s, _, over, _, _ = env.step(act(s))
                    if over:
                        break
                else:
                    open_, loops = open_ + 1, loops + (back is not None)
                    lengths += [back] if back else []
        out.append({"seed": seed, "unfinished": open_, "of them in a cycle": loops,
                    "median length of the cycle": float(np.median(lengths)) if lengths else None,
                    "with noise": {k: float(np.mean([on_training(dom, noisy(act, d))[k]
                                                     for d in range(DRAWS)]))
                                   for k in ("finished", "reward")}})
    return out


def ours(dom: str) -> dict[str, list[float]]:
    """Our picks held_0 to held_4 on the same maps, the seeds of the ties averaged."""
    sp.use(nf.VERSION)
    task = gt.Task(dom, "train", list(le.testing(dom)))
    if dom == "craftworld":
        task.plan = gs.hammer_only(task.plan)
    starts = [(k, s, task.plan_steps(task.enter(k, s))) for k, i in enumerate(le.testing(dom))
              for s in i.starts]
    out = {}
    for k, (_, p) in nf.names_of(dom).items():
        side, _, n = k.partition("_")
        if side != "feedback":
            continue
        agents = {op: gt.Table(gt.gr.Values(gt.gr.training(dom, op), sp.gp.candidate_code(
            h["cand"])), "zero") for op, h in p.items()}
        out[f"ours_{n}"] = np.mean([nf.per_map(task, agents, starts, s)[0]
                                    for s in gt.gr.SEEDS], 0).tolist()
    return out


def both(res: dict, dom: str, name: str, act) -> None:  # noqa: ANN001
    """The network alone (the main number) and with noise, mean of ``DRAWS`` draws."""
    res[name] = success(dom, act)
    res[f"noise_{name}"] = np.mean([success(dom, noisy(act, d)) for d in range(DRAWS)], 0).tolist()


def test(dom: str) -> None:
    f = HOME / "test" / f"{dom}.json"
    res = sv.read(f)
    if "random" not in res:
        rng = np.random.default_rng(0)
        n = len(le.ACTIONS[dom])
        res["random"] = np.mean([success(dom, lambda _: rng.random(n)) for _ in range(5)],
                                0).tolist()
    if "ours_0" not in res:
        res |= ours(dom)
    for s in range(SEEDS):
        if f"plain_{s}" not in res and (WORK / dom / f"plain_{dom}_{s}_lipschitz.npy").exists():
            both(res, dom, f"plain_{s}", actor(dom, f"plain_{dom}_{s}", 9000 + s, PLAIN))
    for n in range(RUNS):
        g = HOME / dom / f"run{n}" / "final.json"
        if g.exists():
            code = Path(json.loads(g.read_text())["code"]).read_text()
            for s in range(SEEDS):
                if f"lesr_{n}_{s}" not in res:
                    both(res, dom, f"lesr_{n}_{s}",
                         actor(dom, f"final_{dom}_{n}_{s}", 5000 + 100 * n + s, code))
    sv.write(f, res)
    print(dom, {k: round(float(np.mean(v)), 3) for k, v in res.items()}, flush=True)


def table() -> None:
    print("Whole task within 300 steps on 32 new maps of the training sizes. LESR and TD3: 100k "
          "and 300k steps in place of the paper's 800k and 1M.\n")
    print("| Domain | Random actions | TD3, plain state | with noise | LESR, original | "
          "with noise | Ours |\n|---|---|---|---|---|---|---|")
    for dom in le.IDS:
        res = sv.read(HOME / "test" / f"{dom}.json")
        mean = lambda p: [float(np.mean(v)) for k, v in res.items() if k.startswith(p)]  # noqa: B023,E731
        show = lambda x: (f"{np.mean(x):.2f} [{min(x):.2f}, {max(x):.2f}]" if x  # noqa: E731
                          else "not run")
        print(f"| {dom} | " + " | ".join(show(mean(p)) for p in (
            "random", "plain", "noise_plain", "lesr", "noise_lesr", "ours")) + " |")
    print("\nMean and [lowest, highest] network or run. With noise: the exploration noise of "
          "LESR's own training (0.1); the numbers without it are the main ones.")


def check(dom: str, steps: int) -> None:
    """The training starts after 5,000 steps here, or 20,000 steps would hold none of it."""
    t = plain(dom, 0, steps, "check", 5_000)
    print(f"{dom}: {steps} steps in {t['seconds']} s, {1000 * t['seconds'] / steps:.1f} ms per "
          f"step; reward per episode at the end {t['score']:.2f}")
    hours = (SAMPLES * ROUNDS * SMALL + SEEDS * FULL) * t["seconds"] / steps / 3600
    print(f"one run of LESR: {hours:.1f} core-hours", flush=True)


def main(argv: list[str]) -> int:
    cmd, *a = argv
    if cmd == "check":
        check(a[0], int(a[1]) if len(a) > 1 else 20_000)
    elif cmd == "plain":
        plain(a[0], int(a[1]))
        print(a[0], a[1], curve(a[0], int(a[1])), flush=True)
    elif cmd == "search":
        search(a[0], int(a[1]))
    elif cmd == "test":
        test(a[0])
    elif cmd == "cycles":
        f = HOME / "plain" / f"cycles_{a[0]}.json"
        f.write_text(json.dumps(cycles(a[0]), indent=1))
        print(f.read_text(), flush=True)
    elif cmd == "table":
        table()
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
