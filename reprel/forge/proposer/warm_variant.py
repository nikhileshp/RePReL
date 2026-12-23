"""Warm-start variants for tabular transfer (not in repo). Usage: warm_variant.py MODE -- <propose.py learn args>
MODE optimistic: at the transfer, shift each Q row so its max is 0 (keeps greedy order, restores optimism).
MODE long_eps: on the target, epsilon decays 0.75 -> 0.01 over 6000 episodes instead of 2000."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
mode = sys.argv[1]; rest = sys.argv[sys.argv.index("--") + 1:]
from propose import patch_learner
patch_learner()
import reprel.scripts.largo_learn as LL
from reprel.agents.schedules import LinearSchedule
orig = LL.train; calls = {"n": 0}
def train(runner, rng, **kw):
    calls["n"] += 1
    if calls["n"] == 2:
        if mode == "optimistic":
            for name in runner.pool.names:
                ag = runner.pool.get(name)
                for k, row in ag.q.items():
                    row -= row.max()
        elif mode == "long_eps":
            kw["schedule"] = LinearSchedule(0.75, 0.01, 6000)
    return orig(runner, rng, **kw)
LL.train = train
sys.exit(LL.main(rest))
