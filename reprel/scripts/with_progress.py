"""Run a learning script and append each evaluation point to $PROGRESS_FILE (jsonl) as it
happens, so a killed run keeps its partial curve. Usage:
    PROGRESS_FILE=out/progress.jsonl python reprel/scripts/with_progress.py SCRIPT.py ARGS...
"""
import json
import os
import runpy
import sys
import time

import reprel.scripts.largo_learn as L

_train = L.train
PF = os.environ["PROGRESS_FILE"]


def train(*a, **kw):  # noqa: ANN001, ANN202
    def on_eval(p):  # noqa: ANN001, ANN202
        with open(PF, "a") as f:
            f.write(json.dumps({"step": p.env_steps, "success": p.eval.success_rate,
                                "return": p.eval.return_mean, "t": time.time()}) + "\n")
    kw["on_eval"] = on_eval
    return _train(*a, **kw)


L.train = train
script, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(script, run_name="__main__")
