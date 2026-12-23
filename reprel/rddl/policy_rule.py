"""Do the Taxi pickup(P) findings survive another policy rule?

Rule used by the RDDL evaluation: in abstract state x take the action with the best mean exact Q*
over the training members of x, among the actions available in the current state. A pair (x, a)
never available in training is not used; an unseen x, or no usable action, fails. Ties between
actions are broken at random (mean over 5 seeds).

    python -m reprel.rddl.policy_rule [--routes | blocks WALL_BLOCK_SIZE | search PART_OF_4]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import locality
from .locality import ACT, encode, fit
from .loop_ablation import NAMES, views
from .loop_summary import LOCAL, ROOT
from .selection import ids_of, run_code

SEEDS = 5
# --routes: allow a fixed check that an L-shaped route from the taxi's own cell is clear, as in
# Box World's pick_key. Read by hand, these candidates repeat the check after every possible move,
# which works out the best move, so they stay out.
ROUTES = False
PER_MOVE = {("0", "r3c2"), ("0", "r3c3"), ("4", "r2c0"), ("4", "r2c1"), ("4", "r2c2"),
            ("4", "r2c3")}
NEW = "four_w3+four_w4+four_w5"  # the three new 4x4 maps of the RDDL evaluation
TESTS = ("train", NEW, "five", "six_open", "six_walls")
GAMMA, STEP, WIN, ILLEGAL = 0.99, -0.1, 11.0, -1.0


def q_star(rows: locality.Rows) -> np.ndarray:
    """Exact Q* per state and action (4 moves, pickup); nan where a wall blocks the move."""
    n = len(rows)
    v = np.full(n, -np.inf)
    v[rows.opt[:, ACT]] = STEP + WIN
    while np.isinf(v).any():  # optimal moves lead one step closer, so values spread from the goal
        for a in range(4):
            i = np.nonzero(rows.opt[:, a])[0]
            v[i] = np.maximum(v[i], STEP + GAMMA * v[rows.nxt[i, a]])
    q = np.full((n, 5), np.nan)
    for a in range(4):
        i = np.nonzero(rows.nxt[:, a] >= 0)[0]
        q[i, a] = STEP + GAMMA * v[rows.nxt[i, a]]
    q[:, ACT] = np.where(rows.opt[:, ACT], STEP + WIN, STEP + ILLEGAL + GAMMA * v)
    return q


def fewest(rows: locality.Rows) -> np.ndarray:
    """Fewest steps to complete pickup(P), the pickup included."""
    d = np.where(rows.opt[:, ACT], 1, 0)
    while (d == 0).any():
        i = np.nonzero(d == 0)[0]
        n = d[rows.nxt[i, rows.opt[i].argmax(1)]]
        d[i[n > 0]] = n[n > 0] + 1
    return d


def score(q: np.ndarray, te: locality.Rows, xtr: np.ndarray, xte: np.ndarray,
          part: np.ndarray | None = None) -> dict:
    """Share of the states of ``te`` (or of ``part``) that succeed, fail in an unseen x, fail by a
    wrong action. ``twice``: succeed within twice the fewest steps."""
    a, b, n = encode(xtr, xte)
    tot, cnt = np.zeros((n, 5)), np.zeros((n, 5))
    np.add.at(tot, a, np.nan_to_num(q))
    np.add.at(cnt, a, ~np.isnan(q))
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), -np.inf)
    val = np.where((b >= 0)[:, None], mean[np.maximum(b, 0)], -np.inf)
    val[:, :4][te.nxt < 0] = -np.inf
    val = np.round(val, 9)
    best = (val == val.max(1, keepdims=True)) & np.isfinite(val)
    part = np.ones(len(te), bool) if part is None else part
    out, short = [], 2 * fewest(te)
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        ok, unseen, quick = (np.zeros(len(te), bool) for _ in range(3))
        start = np.nonzero(part)[0]  # runs still going, and where each one is now
        cur = start
        for t in range(1, 201):
            if not len(cur):
                break
            unseen[start[b[cur] < 0]] = True
            use = best[cur]
            act = np.where(use.any(1), (use * rng.random((len(cur), 5))).argmax(1), -1)
            fin = start[(act == ACT) & te.opt[cur, ACT]]
            ok[fin] = True
            quick[fin[t <= short[fin]]] = True
            go = (act >= 0) & (act < 4)
            start, cur = start[go], te.nxt[cur[go], act[go]]
        out.append([ok[part].mean(), unseen[part].mean(), (~ok & ~unseen)[part].mean(),
                    quick[part].mean()])
    return dict(zip(("success", "unseen", "wrong", "twice"), np.mean(out, 0).tolist(), strict=True))


def judge(data: dict, q: np.ndarray, xs: dict) -> dict:
    tr = data["train"][0]
    held = [score(q[tr.map != m], tr, xs["train"][tr.map != m],
                  xs["train"], tr.map == m)["success"] for m in np.unique(tr.map)]
    a, _, n = encode(xs["train"], xs["train"][:0])
    return {"abstract_states": n, "unsafe": int(fit(a, tr.opt, n)[1].sum()),
            "held_out": float(np.mean(held)),
            "zero_shot": {t: score(q, d[0], xs["train"], xs[t]) for t, d in data.items()}}


def blocks(w: int, seeds: int = 3, k: int = 256, n_test: int = 60) -> list[dict]:
    """The wall-block maps of ``locality.blocks`` (same seeds, 8x8, 12 wall cells)."""
    out = []
    for seed in range(seeds):
        rng = np.random.default_rng([seed, w, 8])
        te = locality.Rows([locality.block_map(8, 12, w, rng) for _ in range(n_test)])
        tr = locality.Rows([locality.block_map(8, 12, w, rng) for _ in range(k)])
        q = q_star(tr)
        for r in (0, 1, 2):
            res = score(q, te, locality.phi(tr, 2, r), locality.phi(te, 2, r))
            out.append({"block": w, "seed": seed, "train_maps": k, "radius": r, **res})
            print(out[-1], flush=True)
    return out


def search(part: int, parts: int) -> list[dict]:
    """The enumerated features (no LLM) under this rule, held-out success only."""
    rows = json.loads(Path("results/studies/locality/taxi/search.json").read_text())[1:]
    tr = views("train", True)[0]
    q = q_star(tr)
    out = []
    for o in rows[part::parts]:
        x = np.stack([np.asarray(c).astype(np.int16) for n in o["features"]
                      for c in locality.PRIMS[n](tr)], 1)
        held = [score(q[tr.map != m], tr, x[tr.map != m], x, tr.map == m)["success"]
                for m in np.unique(tr.map)]
        out.append({**{k: o[k] for k in ("features", "abstract_states", "unsafe")},
                    "held_out": float(np.mean(held))})
    return out


def main() -> int:
    global ROUTES
    ROUTES = "--routes" in sys.argv
    if len(sys.argv) > 2:
        cmd, arg = sys.argv[1:3]
        res = blocks(int(arg)) if cmd == "blocks" else search(int(arg), 4)
        Path(f"results/studies/selection/policy_rule_{cmd}_{arg}.json").write_text(json.dumps(res))
        return 0
    cands = json.loads((ROOT / "summary.json").read_text())["candidates"]
    out: dict = {"loop": {}, "ladder": []}
    NAMES[NEW] = NEW.split("+")
    data = {c: {t: views(t, c == "on") for t in TESTS} for c in ("on", "off")}
    q = {c: q_star(d["train"][0]) for c, d in data.items()}

    def rate(c: str, cand: dict) -> dict:
        table: dict = {}
        return judge(data[c], q[c], {t: ids_of(run_code(cand, d[1]), table)
                                     for t, d in data[c].items()})
    for cond, runs in cands.items():
        c, arm = cond.split("/")
        picks = []
        for run, cs in runs.items():
            best = None
            for m in cs:
                # nested neighbour look-ahead is search; with coordinates, a longer reach is a
                # fixed route check, kept or left out by ROUTES
                if m["reach"] > LOCAL and not (ROUTES and c == "on"
                                               and (run, m["id"]) not in PER_MOVE):
                    continue
                f = ROOT / c / run / ("loop" if m["round"] == 1 else arm) / f"r{m['round']}"
                code = next(x for x in json.loads((f / "scores.json").read_text())
                            if x["id"] == m["id"])
                s = {**{k: m[k] for k in ("id", "abstract_states", "unsafe")}, **rate(c, code)}
                key = (-round(s["held_out"], 6), s["abstract_states"])
                if best is None or key < best[0]:
                    best = key, s
            picks.append(best[1])
        out["loop"][cond] = {"picks": picks, **{name: {
            t: float(np.mean([p["zero_shot"][t][m] for p in picks])) for t in TESTS}
            for name, m in (("mean", "success"), ("mean_twice", "twice"))}}
        print("within twice the fewest steps",
              {t: round(v, 2) for t, v in out["loop"][cond]["mean_twice"].items()})
        print(cond, {t: round(v, 2) for t, v in out["loop"][cond]["mean"].items()},
              [p["abstract_states"] for p in picks])
    def prims(*names: str):  # noqa: ANN202
        return lambda r: np.stack([np.asarray(c).astype(np.int16)
                                   for n in names for c in locality.PRIMS[n](r)], 1)
    ladder = {"offset signs": prims("sign_dr", "sign_dc"),
              "+ next cell toward P free": prims("sign_dr", "sign_dc", "free_toward"),
              "offset 2, 4 neighbours": lambda r: locality.phi(r, 2, 1),
              "offset 2, 8 neighbours": lambda r: locality.phi(r, 2, 1.5),
              "offset 2, 5x5 patch": lambda r: locality.phi(r, 2, 2)}
    for name, f in ladder.items():
        r = judge(data["on"], q["on"], {t: f(d[0]) for t, d in data["on"].items()})
        out["ladder"].append({"features": name, **r})
        print(name, r["abstract_states"], r["unsafe"], round(r["held_out"], 2),
              {t: [round(x, 2) for x in v.values()] for t, v in r["zero_shot"].items()})
    name = "policy_rule_routes.json" if ROUTES else "policy_rule.json"
    Path("results/studies/selection", name).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
