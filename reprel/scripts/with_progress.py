"""Run a learning script and append each evaluation point to $PROGRESS_FILE (jsonl) as it
happens. With $CKPT_FILE set, train in chunks of $CKPT_EVERY steps (default 200k) and save the
agents, RNGs and history after each chunk; a restarted run resumes from the last chunk (the
container can restart and kill all processes). Usage:
    PROGRESS_FILE=out/progress.jsonl CKPT_FILE=out/ckpt.pkl python reprel/scripts/with_progress.py SCRIPT.py ARGS...
"""
import json
import os
import pickle
import runpy
import sys
import time

import numpy as np

import reprel.scripts.largo_learn as L

_train = L.train
PF = os.environ["PROGRESS_FILE"]
CK = os.environ.get("CKPT_FILE")
EVERY = int(os.environ.get("CKPT_EVERY", 200_000))


def on_eval(p):  # noqa: ANN001, ANN202
    with open(PF, "a") as f:
        f.write(json.dumps({"step": p.env_steps, "success": p.eval.success_rate,
                            "return": p.eval.return_mean, "t": time.time()}) + "\n")


def train(runner, rng, *, total_steps, **kw):  # noqa: ANN001, ANN202
    kw["on_eval"] = on_eval
    if not CK:
        return _train(runner, rng, total_steps=total_steps, **kw)
    eval_rng = kw.pop("eval_rng", None) or np.random.default_rng(rng.integers(2**32))
    history, steps, episode, first = [], 0, 0, True
    if os.path.exists(CK):
        with open(CK, "rb") as f:
            st = pickle.load(f)
        runner.pool._agents = st["agents"]
        rng.bit_generator.state = st["rng"]
        eval_rng = st["eval_rng"]
        history, steps, episode = st["history"], st["steps"], st["episode"]
        runner.episode_counter = st["episode_counter"]
        first = False
        print(f"resumed from {CK} at step {steps}", flush=True)
    while steps < total_steps:
        chunk = min(EVERY, total_steps - steps)
        h = _train(runner, rng, total_steps=chunk, eval_rng=eval_rng, step_offset=steps,
                   episode_offset=episode, **{**kw, "initial_eval": first and kw.get("initial_eval", False)})
        first = False
        history += h
        steps = h[-1].env_steps if h else steps + chunk
        episode = h[-1].episodes if h else episode
        tmp = CK + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"agents": runner.pool._agents, "rng": rng.bit_generator.state,
                         "eval_rng": eval_rng, "history": history, "steps": steps,
                         "episode": episode, "episode_counter": runner.episode_counter},
                        f, protocol=5)
        os.replace(tmp, CK)
    return history


L.train = train
script, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(script, run_name="__main__")
