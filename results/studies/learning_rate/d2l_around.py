"""D2L with "around" for the learning curves: run 0 of ``results/studies/d2l_runs/around``, which is
made on another branch; Box World's only selection. No selection is made here.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/d2l_around.py BRANCH      # writes d2l_around.json
"""

from __future__ import annotations

import json
import subprocess
import sys

import new_maps as nm

from reprel.rddl import same_no_feedback as nf

FILE = nm.HOME / "d2l_around.json"
METHODS = {"d2l-around": "d2l", "d2l-slack-around": "slack"}  # curve -> name in the picks


def _show(branch: str, f: str) -> dict | None:
    p = subprocess.run(["git", "show", f"{branch}:results/studies/{f}"], capture_output=True,
                       text=True, check=False)
    return json.loads(p.stdout) if p.returncode == 0 else None


def fetch(branch: str) -> None:
    """domain -> curve -> operator -> [name, features], with the commit they come from."""
    out: dict = {"commit": subprocess.run(["git", "rev-parse", branch], capture_output=True,
                                          text=True, check=True).stdout.strip()}
    for dom in ("minigrid", "dungeon", "craftworld", "goldminer", "office"):
        p = _show(branch, f"d2l_runs/around/picks_{dom}.json")
        if p is None:
            print(dom, "has no picks yet")
            continue
        out[dom] = {m: {op: [k, _show(branch, f"d2l_runs/around/select/{dom}_{op}_run0.json")[
            kind][k]["features"]] for op, k in p[f"{kind}_run0"].items()}
            for m, kind in METHODS.items()}
    held = _show(branch, "validation/d2l_around/picks_boxworld.json")["d2l-held"]
    slack = next(iter(_show(branch, "validation/d2l_greedy_slack2_tol/around/fresh_boxworld.json"))
                 ).split("|")[0].split(",")
    out["boxworld"] = {
        "d2l-around": {op: [k, _show(branch, f"validation/d2l_around/boxworld_{op}.json")[k][
            "features"]] for op, k in held.items()},
        "d2l-slack-around": {op: [k, _show(
            branch, f"validation/d2l_greedy_slack2_tol/around/boxworld_{op}.json")[
                k.removesuffix("+q")]["features"]]
            for op, k in zip(nf.OPS["boxworld"], slack, strict=True)}}
    FILE.write_text(json.dumps(out, indent=1))
    for dom, x in out.items():
        if dom != "commit":
            print(dom, {m: {op: (k, len(f)) for op, (k, f) in y.items()} for m, y in x.items()})


def load(dom: str, method: str) -> None:
    """Fills ``new_maps.PICKS``. Learning starts from the mean training values on the features, also
    with slack, whose zero-shot policy is another one."""
    nm.base.V = "around"
    nm.sd.candidates = lambda _: {}
    nm.setup(dom)
    x = json.loads(FILE.read_text())[dom][method]
    nm.PICKS[f"{method}:" + ",".join(k for k, _ in x.values())] = {
        op: nm.values(dom, op, "d2l", {"features": f}) for op, (_, f) in x.items()}


if __name__ == "__main__":
    fetch(sys.argv[1])
