"""Box World pick_key with the no-solving rule in the prompt: 5 runs x 3 rounds x 4 candidates."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path("/home/nick/Projects/reprel-bweval/results/rddl_boxworld/proposer_rule/pick_key")


def chain(n: int) -> str:
    for r in (1, 2, 3):
        while os.getloadavg()[0] > 70:
            time.sleep(10)
        t = time.time()
        p = subprocess.run([sys.executable, HERE / "ask.py", "pick_key", OUT / f"run{n}", str(r)],
                           capture_output=True, text=True)
        print(time.strftime("%T"), f"run{n} r{r} rc={p.returncode} {time.time() - t:.0f}s", flush=True)
        print(p.stdout + p.stderr[-1500:], flush=True)
        if p.returncode:
            return f"run{n} FAILED at r{r}"
    return f"run{n} ok"


with ThreadPoolExecutor(5) as ex:
    for x in ex.map(chain, range(5)):
        print("CHAIN", x, flush=True)
print("ALL DONE", time.strftime("%T"), flush=True)
