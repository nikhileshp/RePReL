"""Control: neutral names (--disguise), 5 runs x 3 rounds of put_on and move_disk; Haiku runs in
/tmp/w0. Otherwise as run_all.py."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path("/home/nick/Projects/reprel-planning/results/rddl_planning/haiku/control")
OPS = [("blocksworld", "put_on", 0), ("hanoi", "move_disk", 5)]
os.environ |= {"ASK_CWD": "/tmp/w0", "ASK_DISGUISE": "1"}


def chain(job: tuple) -> str:
    dom, op, n = job
    for r in (1, 2, 3):
        if (OUT / f"c{n}/r{r}/scores_{op}.json").exists():
            continue
        while os.getloadavg()[0] > 70:
            time.sleep(10)
        t = time.time()
        p = subprocess.run([sys.executable, HERE / "ask.py", dom, op, OUT / f"c{n}", str(r)],
                           capture_output=True, text=True)
        print(time.strftime("%T"), op, f"c{n} r{r} rc={p.returncode} {time.time() - t:.0f}s",
              flush=True)
        print(p.stdout + p.stderr[-1500:], flush=True)
        if p.returncode:
            return f"{op} run{n} FAILED at r{r}"
    return f"{op} run{n} ok"


jobs = [(d, o, n) for d, o, k in OPS for n in range(k, k + 5)]
with ThreadPoolExecutor(8) as ex:
    for x in ex.map(chain, jobs):
        print("CHAIN", x, flush=True)
print("ALL DONE", time.strftime("%T"), flush=True)
