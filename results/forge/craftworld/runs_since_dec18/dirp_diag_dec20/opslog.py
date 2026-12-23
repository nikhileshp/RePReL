"""Per-operator eval logging, outside the repo. Wraps reprel.execution.evaluation.evaluate
(the module global that evaluation.train calls) so each eval also appends one line to
$OPS_FILE: episodes, successes, and for each failed episode the operator active at the end
(last of operators_run), plus operators started. For pick(<target>) on states where the agent
stands on the target's cell (target still on the floor): count, share where the action taken /
the greedy argmax is pickup, mean Q(pickup), mean max Q, mean max-Q minus Q(pickup). Q is read
after act() with the same key (no RNG use, nothing new encoded). Same episodes, same RNG use: training and
the eval numbers are unchanged. Usage (repo root):
  OPS_FILE=... PROGRESS_FILE=... CKPT_FILE=... python opslog.py reprel/scripts/with_progress.py SCRIPT ARGS..."""
import collections, json, os, runpy, sys, time
import numpy as np
import reprel.execution.evaluation as E
from reprel.execution.results import EvalResult

OF = os.environ["OPS_FILE"]

def _loc(state, obj):
    for a in state.atoms_with("at"):
        if a.args[0] == obj:
            return a.args[1]
    return None


def evaluate(runner, rng, episodes, epsilon):
    names = [str(a) for a in runner.domain.actions]
    PU = names.index("pickup")
    cur = {}
    pk = {"n": 0, "taken": 0, "greedy": 0, "q_pu": 0.0, "q_max": 0.0}
    abstract0, get0 = runner.abstraction.abstract, runner.pool.get
    def abstract(state, op):
        cur["state"], cur["op"] = state, op
        return abstract0(state, op)
    def get(name):
        agent = get0(name)
        if name != "pick":
            return agent
        class W:
            def __getattr__(self, k): return getattr(agent, k)
            def act(self, key, r, eps):
                i = agent.act(key, r, eps)
                st, op = cur.get("state"), cur.get("op")
                tgt = op.args[0] if op is not None and op.args else None
                if tgt is not None and _loc(st, tgt) is not None and _loc(st, tgt) == _loc(st, "agent"):
                    q = agent.q_values(key)
                    pk["n"] += 1; pk["taken"] += int(i == PU); pk["greedy"] += int(int(q.argmax()) == PU)
                    pk["q_pu"] += float(q[PU]); pk["q_max"] += float(q.max())
                return i
        return W()
    runner.abstraction.abstract, runner.pool.get = abstract, get
    try:
        res = [runner.run_episode(rng, epsilon, learn=False) for _ in range(episodes)]
    finally:
        runner.abstraction.abstract, runner.pool.get = abstract0, get0
    n = pk["n"]
    pick_on_target = {"n": n, "taken_pickup": pk["taken"] / n if n else None,
                      "greedy_pickup": pk["greedy"] / n if n else None,
                      "q_pickup": pk["q_pu"] / n if n else None, "q_max": pk["q_max"] / n if n else None,
                      "gap": (pk["q_max"] - pk["q_pu"]) / n if n else None}
    returns = np.array([r.env_return for r in res])
    succ = [r.env_steps for r in res if r.success]
    stuck, started = collections.Counter(), collections.Counter()
    for r in res:
        for o in r.operators_run:
            started[o.split("(")[0]] += 1
        if not r.success:
            stuck[r.operators_run[-1] if r.operators_run else "<none>"] += 1
    with open(OF, "a") as f:
        f.write(json.dumps({"t": time.time(), "episodes": episodes, "success": len(succ) / episodes,
                            "failed_in": dict(stuck), "started": dict(started),
                            "mean_steps": float(np.mean([r.env_steps for r in res])),
                            "subtask_failures": int(sum(r.subtask_failures for r in res)),
                            "pick_on_target": pick_on_target}) + "\n")
    return EvalResult(return_mean=float(returns.mean()), return_std=float(returns.std()),
                      success_rate=len(succ) / episodes,
                      mean_steps_to_success=float(np.mean(succ)) if succ else float("nan"),
                      episodes=episodes)

E.evaluate = evaluate
script, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(script, run_name="__main__")
