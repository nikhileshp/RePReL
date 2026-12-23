"""D2L's own feature selection (least total complexity) on Box World, as taxi_d2l_maxsat: the
pool is every D2L feature of complexity <= k on a stratified sample of exact states (``ROOTS`` per
instance and all their successors), without the BFS features; good transitions = optimal moves
under exact Q*; solved exactly by d2l_ilp.

    uv run python -m reprel.rddl.bw_d2l_maxsat pool --op unlock      # DIR/op/pool: the sample
    GHN/grl_env/bin/python DIR/run_d2l.py --dir DIR/op/pool --max-concept-size 12 --timeout 7200
    uv run python -m reprel.rddl.bw_d2l_maxsat select --op unlock    # -> d2l_maxsat_nobfs/op
    GHN/grl_env/bin/python DIR/eval_features.py ...                  # values on every set
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import bw_eval as be
from .bw_d2l import GHN_BW
from .d2l_ilp import is_bfs, select

ROOT = Path(GHN_BW).with_name("bw_maxsat")
OUT = be.OUT / "abstractions/d2l_maxsat_nobfs"
ROOTS, SEED = 100, 0
OPS = (*be.OPS, "task")


def stages(states: list[int], live: list[int]) -> list[list[int]]:
    """The live nodes of the whole task by the operator the plan asks for in them."""
    from .bw_overall import next_operator

    model = be.load(be.TRAIN).model
    out: dict[str, list[int]] = defaultdict(list)
    for n in live:
        out[next_operator(model.states[states[n]])].append(n)
    return [out[k] for k in sorted(out)]


def pool(op: str) -> None:
    """taxi_d2l_maxsat.pool on the Box World export."""
    src, dst = Path(GHN_BW) / op, ROOT / op / "pool"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "boxworld.domain.pddl").write_text((src / "boxworld.domain.pddl").read_text())
    meta = json.loads((src / "instances.json").read_text())
    rng = np.random.default_rng(SEED)
    out = []
    for it in meta["instances"]:
        nodes, edges = [], []
        for line in (src / f"{it['name']}.sampled").read_text().splitlines():
            if line.startswith("(N)"):
                nodes.append(line)
            elif line.startswith("(E)"):
                a, b = line[4:].split()
                edges.append((int(a), int(b)))
        goals = {n for n, i in enumerate(it["states"]) if i in set(it["goals"])}
        live = [n for n in range(len(nodes)) if n not in goals]
        if op == "task":  # as many roots per stage of the plan as the operators' pools
            pick = set()
            for part in stages(it["states"], live):
                pick |= set(rng.choice(part, size=min(ROOTS, len(part)), replace=False).tolist())
        else:
            pick = set(rng.choice(live, size=min(ROOTS, len(live)), replace=False).tolist())
        succ = defaultdict(list)
        for a, b in edges:
            succ[a].append(b)
        keep = sorted(pick | {b for a in pick for b in succ[a]})
        new = {n: k for k, n in enumerate(keep)}
        name = it["name"]
        (dst / f"{name}.problem.pddl").write_text((src / f"{name}.problem.pddl").read_text())
        with open(dst / f"{name}.sampled", "w") as f:
            for n in keep:
                f.write(f"(N) {new[n]} {nodes[n].split(' ', 2)[2]}\n")
            for a, b in edges:
                if a in pick:
                    f.write(f"(E) {new[a]} {new[b]}\n")
        out.append({**it, "states": [it["states"][n] for n in keep],
                    "goals": [it["states"][n] for n in keep if n in goals],
                    "roots": [it["states"][n] for n in sorted(pick)]})
        print(name, len(pick), "roots", len(keep), "states", flush=True)
    (dst / "instances.json").write_text(json.dumps({**meta, "instances": out,
                                                    "roots_per_instance": ROOTS, "seed": SEED}))


def run_select(op: str, deadline: float | None) -> None:
    d = ROOT / op / "pool"
    lines = (d / "feature-info.io").read_text().splitlines()
    names = [n.replace(" ", "") for n in lines[0].split("\t")]
    comp = [int(x) for x in lines[1].split("\t")]
    mat = np.loadtxt(d / "feature-matrix.io", dtype=np.int64, ndmin=2)
    cols = [k for k, n in enumerate(names) if not is_bfs(n)]
    names, comp, mat = [names[k] for k in cols], [comp[k] for k in cols], mat[:, cols]
    inst = json.loads((d / "instances.json").read_text())["instances"]
    row, goal, off = {}, np.zeros(len(mat), dtype=bool), 0
    for it in inst:
        for n, i in enumerate(it["states"]):
            row[(it["key"], i)] = off + n
            goal[off + n] = i in set(it["goals"])
        off += len(it["states"])
    roots = {(it["key"], i) for it in inst for i in it["roots"]}
    data = be.load(be.TRAIN)
    src, dst, good, tried = [], [], [], []
    for key, _x, i, a, j in be.rows_of(data, op):
        if (key, i) in roots:
            tried.append((key, _x, i, a, j))
            src.append(row[(key, i)])
            dst.append(row[(key, j)])
            good.append(be._loss(data, key, i, a) <= be.TOL)
    s, t = mat[src], mat[dst]
    codes = (3 * (s != 0) + np.sign(t - s) + 1).astype(np.int8)
    nz = (mat != 0).astype(np.int8)
    out = OUT / op
    out.mkdir(parents=True, exist_ok=True)
    print(f"{op}: {len(names)} pool features, {len(good)} transitions ({sum(good)} good), "
          f"{int(goal.sum())} goal / {int((~goal).sum())} non-goal states", flush=True)

    def write(rounds: int, chosen: list[int], extra: dict | None = None) -> None:
        (out / ("selection.json" if extra else "progress.json")).write_text(json.dumps(
            {"op": op, "rounds": rounds, "pool_features": len(names), **(extra or {}),
             "selected": [{"feature": names[c], "complexity": comp[c]} for c in chosen]}, indent=1))

    res = select(codes, np.zeros(len(good), dtype=np.int64), np.array(good), nz[goal], nz[~goal],
                 comp, deadline, True, lambda m: print(m, flush=True), write)
    for k in res.pop("left_out", []):
        key, _x, i, act, _j = tried[k]
        print("  left out:", key, i, act, "good" if good[k] else "bad", flush=True)
    chosen = res.pop("chosen", [])
    print(op, res, flush=True)
    write(res.get("rounds", 0), chosen, res)
    (out / "selected.txt").write_text("".join(f"{names[c]}\t{comp[c]}\n" for c in chosen))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["pool", "select"])
    ap.add_argument("--op", required=True, choices=list(OPS))
    ap.add_argument("--deadline", type=float, default=None, help="unix time")
    a = ap.parse_args(argv)
    pool(a.op) if a.cmd == "pool" else run_select(a.op, a.deadline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
