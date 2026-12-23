"""One proposer round: prompt -> Haiku (claude CLI, no tools, empty folder) -> answer -> eval.
Every raw reply is kept (reply_OP_a<attempt>.txt). Code is screened before it is run.

    python ask.py DOM OP RUN_DIR ROUND
"""
import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/home/nick/Projects/reprel-planning")
PY = "/home/nick/Projects/reprel-rddl/.venv/bin/python"
EMPTY = Path(os.environ.get("ASK_CWD", Path(__file__).parent / "empty"))
DISGUISE = os.environ.get("ASK_DISGUISE") == "1"
ENV = {**os.environ, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
       "MKL_NUM_THREADS": "2"}
BANNED = {"open", "exec", "eval", "compile", "getattr", "setattr", "globals", "locals", "vars",
          "input", "breakpoint", "delattr", "type", "super"}


def tool(cmd: str, dom: str, op: str, run: Path, r: int, timeout: int = 1200) -> None:
    extra = ["--disguise"] if DISGUISE and cmd == "prompt" and r == 1 else []
    subprocess.run([PY, "-m", "reprel.rddl.planning_propose", cmd, "--dom", dom, "--op", op, "--dir",
                    str(run), "--round", str(r), *extra], cwd=REPO, env=ENV, check=True, timeout=timeout)


def screen(code: str) -> None:
    """No imports, no underscore names or attributes, no banned names, exactly one function."""
    tree = ast.parse(code)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.Global, ast.ClassDef)):
            raise ValueError(f"screen: {type(n).__name__}")
        name = n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else ""
        if name in BANNED or name.startswith("__") or (isinstance(n, ast.Attribute)
                                                      and name.startswith("_")):
            raise ValueError(f"screen: name {name}")


def parse(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text[text.index("{"):text.rindex("}") + 1]
    ans = json.loads(body)
    cands = ans["candidates"]
    if not cands or not all(isinstance(c.get("phi"), list) for c in cands):
        raise ValueError("no candidates")
    for c in cands:
        for f in c.get("phi", []) + c.get("psi", []):
            f["name"], _ = str(f["name"]), screen(f["code"])
    return ans


def main() -> int:
    dom, op, run, r = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve(), int(sys.argv[4])
    t0 = time.time()
    tool("prompt", dom, op, run, r)
    rd = run / f"r{r}"
    t1 = time.time()
    for attempt in range(1, 4):
        p = subprocess.run(["claude", "-p", "--model", "haiku", "--tools", "", "--setting-sources",
                            "", "--strict-mcp-config", "--no-session-persistence"],
                           input=(rd / f"prompt_{op}.txt").read_text(), capture_output=True,
                           text=True, cwd=EMPTY, timeout=900)
        (rd / f"reply_{op}_a{attempt}.txt").write_text(p.stdout + (f"\n[stderr]\n{p.stderr}"
                                                                   if p.returncode else ""))
        try:
            ans = parse(p.stdout)
            break
        except (ValueError, KeyError, SyntaxError, TypeError) as e:
            print(f"{op} {run.name} r{r} attempt {attempt}: invalid ({type(e).__name__}: {e})",
                  flush=True)
            time.sleep(5)
    else:
        return 1
    (rd / f"answer_{op}.json").write_text(json.dumps(ans, indent=1))
    t2 = time.time()
    tool("eval", dom, op, run, r)
    (rd / f"time_{op}.json").write_text(json.dumps(
        {"prompt_s": t1 - t0, "haiku_s": t2 - t1, "eval_s": time.time() - t2, "attempts": attempt}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
