"""5 runs x 3 rounds per operator, 8 chains at once; no new round above load 70."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path("/home/nick/Projects/reprel-planning/results/rddl_planning/haiku")
OPS = [("blocksworld", "put_on"), ("hanoi", "move_disk"), ("blocksworld", "clear"),
       ("logistics", "load"), ("logistics", "deliver")]


def chain(job: tuple) -> str:
    dom, op, n = job
    for r in (1, 2, 3):
        if (OUT / f"run{n}/r{r}/scores_{op}.json").exists():
            continue
        while os.getloadavg()[0] > 70:
            time.sleep(10)
        t = time.time()
        p = subprocess.run([sys.executable, HERE / "ask.py", dom, op, OUT / f"run{n}", str(r)],
                           capture_output=True, text=True)
        print(time.strftime("%T"), op, f"run{n} r{r} rc={p.returncode} {time.time() - t:.0f}s",
              flush=True)
        print(p.stdout + p.stderr[-1500:], flush=True)
        if p.returncode:
            return f"{op} run{n} FAILED at r{r}"
    return f"{op} run{n} ok"


jobs = [(d, o, n) for d, o in OPS for n in range(5)]
with ThreadPoolExecutor(8) as ex:
    for x in ex.map(chain, jobs):
        print("CHAIN", x, flush=True)
print("ALL DONE", time.strftime("%T"), flush=True)
