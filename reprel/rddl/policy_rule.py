"""Do the Taxi pickup(P) findings survive another policy rule?

Rule used by the RDDL evaluation: in abstract state x take the action with the best mean exact Q*
over the training members of x, among the actions available in the current state. A pair (x, a)
never available in training is not used; an unseen x, or no usable action, fails.

    python -m reprel.rddl.policy_rule
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import locality
from .locality import ACT, encode
from .loop_ablation import views
from .loop_summary import LOCAL, ROOT
from .selection import ids_of, run_code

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


def success(tr: locality.Rows, q: np.ndarray, te: locality.Rows, xtr: np.ndarray,
            xte: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    a, b, n = encode(xtr if keep is None else xtr[keep], xte)
    q = q if keep is None else q[keep]
    tot, cnt = np.zeros((n, 5)), np.zeros((n, 5))
    np.add.at(tot, a, np.nan_to_num(q))
    np.add.at(cnt, a, ~np.isnan(q))
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), -np.inf)
    val = np.where((b >= 0)[:, None], mean[np.maximum(b, 0)], -np.inf)
    val[:, :4][te.nxt < 0] = -np.inf
    # ties broken towards the first action; -1 = no usable action
    act = np.where(np.isfinite(val.max(1)), np.round(val, 9).argmax(1), -1)
    cur, ok = np.arange(len(te)), np.zeros(len(te), bool)
    for _ in range(200):
        c = np.maximum(cur, 0)
        ok |= (cur >= 0) & (act[c] == ACT) & te.opt[c, ACT]
        move = (cur >= 0) & (act[c] >= 0) & (act[c] < 4)
        cur = np.where(move, te.nxt[c, np.clip(act[c], 0, 3)], -1)
    return ok


def judge(data: dict, q: np.ndarray, xs: dict) -> dict:
    tr = data["train"][0]
    held = [success(tr, q, tr, xs["train"], xs["train"], tr.map != m)[tr.map == m].mean()
            for m in np.unique(tr.map)]
    return {"held_out": float(np.mean(held)), "zero_shot": {
        t: float(success(tr, q, d[0], xs["train"], xs[t]).mean()) for t, d in data.items()}}


def main() -> int:
    cands = json.loads((ROOT / "summary.json").read_text())["candidates"]
    out: dict = {"loop": {}, "logged": []}
    data = {c: {t: views(t, c == "on") for t in ("train", "four_w3+four_w4", "five", "six_open",
                                                 "six_walls")} for c in ("on", "off")}
    q = {c: q_star(d["train"][0]) for c, d in data.items()}

    def score(c: str, cand: dict) -> dict:
        table: dict = {}
        return judge(data[c], q[c], {t: ids_of(run_code(cand, d[1]), table)
                                     for t, d in data[c].items()})
    for cond, runs in cands.items():
        c, arm = cond.split("/")
        picks = []
        for run, cs in runs.items():
            best = None
            for m in cs:
                if m["reach"] > LOCAL:
                    continue
                f = ROOT / c / run / ("loop" if m["round"] == 1 else arm) / f"r{m['round']}"
                code = next(x for x in json.loads((f / "scores.json").read_text())
                            if x["id"] == m["id"])
                s = {**{k: m[k] for k in ("id", "abstract_states", "unsafe")}, **score(c, code)}
                key = (-round(s["held_out"], 6), s["abstract_states"])
                if best is None or key < best[0]:
                    best = key, s
            picks.append(best[1])
        out["loop"][cond] = {"picks": picks, "mean": {
            t: float(np.mean([p["zero_shot"][t] for p in picks])) for t in data["on"]}}
        print(cond, {t: round(v, 2) for t, v in out["loop"][cond]["mean"].items()},
              [p["abstract_states"] for p in picks])
    P = locality.PRIMS
    ladder = {"9": ("sign_dr", "sign_dc"), "21": ("sign_dr", "sign_dc", "free_toward"),
              "119": ("cap2_offset", "free4"), "164": ("cap2_offset", "free4", "free_diag")}
    for name, ns in ladder.items():
        xs = {t: np.stack([np.asarray(c).astype(np.int16) for n in ns for c in P[n](d[0])], 1)
              for t, d in data["on"].items()}
        r = judge(data["on"], q["on"], xs)
        out["logged"].append({"states": name, **r})
        print(name, round(r["held_out"], 2), {t: round(v, 2) for t, v in r["zero_shot"].items()})
    Path("results/selection/policy_rule.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
