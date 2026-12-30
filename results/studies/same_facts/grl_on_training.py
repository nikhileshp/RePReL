"""How the saved GRL networks do on their own training maps (greedy, no further learning).

    GRID_SAMPLED=1 PYTHONHASHSEED=0 python results/studies/same_facts/grl_on_training.py DOMAIN OP VERSION

optimal: share of training states whose greedy action is optimal; random_optimal: the same for a
random action; success: share of training episodes that finish the operator within 300 steps.
"""

import json
import pickle
import random
import sys

import numpy as np

from reprel.rddl import grid_domains as gd
from reprel.rddl import planning_grl as grl
from reprel.rddl import same_run as sr


def main(name: str, op: str, version: str) -> None:
    sr.use(version, sr.ForGRL)
    inp, tr = sr._inputs(name, op, version)  # noqa: SLF001
    env, rng = tr.env, random.Random(0)
    states = [m for m in range(tr.n) if env.rows(m)]
    states = rng.sample(states, min(400, len(states)))
    starts = [rng.choice([m for m in tr.episodes() if env.rows(m)]) for _ in range(200)]

    def reach(best, m: int, r: random.Random) -> bool:  # noqa: ANN001
        for _ in range(300):
            m = env.outcome(env.rows(m)[r.choice(best(m))][1])
            if m < 0:
                return m == gd.SUCCESS
        return False

    out = {"random_optimal": np.mean([tr.row_opt[tr.first[m]:tr.first[m + 1]].mean()
                                      for m in states]),
           "random_success": np.mean([reach(lambda m: range(len(env.rows(m))), m,
                                            random.Random(k)) for k, m in enumerate(starts)])}
    for seed, p in pickle.loads(sr.net_file(version, name, op).read_bytes())[1].items():  # noqa: S301
        net = grl.MLP(inp.size, np.random.default_rng(seed))
        net.p, memo = p, {}

        def best(m: int, net=net, memo=memo) -> list:  # noqa: ANN001
            if m not in memo:
                q = np.round(net.predict(inp.rows(env, m)), 9)
                memo[m] = np.flatnonzero(q == q.max()).tolist()
            return memo[m]
        out[f"optimal_{seed}"] = np.mean([np.mean(tr.row_opt[tr.first[m] + np.array(best(m))])
                                          for m in states])
        out[f"success_{seed}"] = np.mean([reach(best, m, random.Random(k))
                                          for k, m in enumerate(starts)])
    print(json.dumps({"domain": name, "op": op, "version": version,
                      **{k: round(float(v), 3) for k, v in out.items()}}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
