"""CDL baseline (Wang et al., ICML 2022): the official CMI dynamics learner on our ground data.

CDL learns a ground causal graph between the next value of every state variable and the
current variables + action, by comparing a full model with models that drop one input
(CMI estimated with neural networks, threshold ``CMI_threshold``). It uses the official
code (github.com/wangzizhao/CausalDynamicsLearning, ``--cdl``) unchanged: ``InferenceCMI``
and ``IdentityEncoder``; only ``utils.utils`` (which imports robosuite) is stubbed with its
three helpers that the model uses, copied verbatim.

Setup (as agreed in the review thread):
- one ground operator (its first grounding, e.g. ``pickup(p1)``), state = the same ground
  columns as grounded TRIM (``largo_ground``), each a discrete variable;
- the subtask's reward R_o and termination beta_o are added as two extra predicted variables
  (CDL's graph is reward-free); their "current" value is a constant;
- the abstraction = TRIM's Unroll from R_o and beta_o over CDL's learned graph (also CDL's
  own abstraction, controllable + action-relevant, is reported).

Metric: held-out conflict rate = share of held-out in-scope rows whose (kept values, action)
group has more than one distinct outcome (R_o, beta_o, next kept values); 0 = model-irrelevant
on the held-out rows. Grounded TRIM is refined on the same training rows and scored on the
same held-out rows.

Usage (needs torch: ``uv run --with torch python -m reprel.scripts.cdl_baseline ...``):
    uv run --with torch python -m reprel.scripts.cdl_baseline --cdl third_party/CDL \
        --domain taxi --passengers 3 --rows 1000,3000,10000 --out results/archive/largo/cdl/taxi
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

from reprel.abstraction.nodes import ACTION, REWARD, TERMINATED
from reprel.problems import make_problem
from reprel.scripts.largo_ground import build_tables, collect_ground, ground_start
from reprel.scripts.largo_run import refine


def conflict_rate(table, rows: np.ndarray, kept: list[str]) -> float:  # noqa: ANN001
    """Share of ``rows`` in a (kept, action) group with more than one outcome."""
    if len(rows) == 0:
        return float("nan")
    keys = [np.asarray(table._now[k])[rows] for k in kept] + [np.asarray(table.actions)[rows]]
    outs = [np.asarray(table.rewards)[rows], np.asarray(table.outcomes)[rows]]
    outs += [np.asarray(table._next[k])[rows] for k in kept if k in table._next]
    key = np.stack(keys, 1) if keys else np.zeros((len(rows), 1), dtype=np.int64)
    out = np.stack(outs, 1)
    groups: dict[tuple, set] = {}
    for k, o in zip(map(tuple, key), map(tuple, out), strict=True):
        groups.setdefault(k, set()).add(o)
    bad = {k for k, v in groups.items() if len(v) > 1}
    return float(np.mean([tuple(k) in bad for k in key]))


def unroll(parents: dict[str, set[str]]) -> list[str]:
    seen: set[str] = set()
    frontier = [*parents.get(REWARD, ()), *parents.get(TERMINATED, ())]
    while frontier:
        n = frontier.pop()
        if n in seen or n in (ACTION, REWARD, TERMINATED):
            continue
        seen.add(n)
        frontier.extend(parents.get(n, ()))
    return sorted(seen)


def load_cdl(path: str):  # noqa: ANN201
    """Import the official CDL model code without robosuite (stub utils.utils)."""
    root = str(Path(path) / "cdl")
    if root not in sys.path:
        sys.path.insert(0, root)
    stub = types.ModuleType("utils.utils")

    def to_numpy(tensor):  # noqa: ANN001, ANN202 (verbatim from cdl/utils/utils.py)
        return tensor.cpu().detach().numpy()

    def preprocess_obs(obs, params):  # noqa: ANN001, ANN202 (1-D obs part, verbatim)
        new_obs = {}
        for k in params.obs_keys + params.goal_keys:
            val = obs[k]
            if params.obs_spec[k].ndim == 1 and val.dtype != np.float32:
                val = val.astype(np.float32)
            new_obs[k] = val
        return new_obs

    def postprocess_obs(obs):  # noqa: ANN001, ANN202
        return {
            k: (v.astype(np.float32) / 255 if v.dtype == np.uint8 else v) for k, v in obs.items()
        }

    stub.to_numpy, stub.preprocess_obs, stub.postprocess_obs = (
        to_numpy,
        preprocess_obs,
        postprocess_obs,
    )
    pkg = types.ModuleType("utils")
    pkg.__path__ = []  # type: ignore[attr-defined]
    pkg.utils = stub  # type: ignore[attr-defined]
    sys.modules["utils"], sys.modules["utils.utils"] = pkg, stub
    from model.encoder import IdentityEncoder  # type: ignore[import-not-found]
    from model.inference_cmi import InferenceCMI  # type: ignore[import-not-found]

    return IdentityEncoder, InferenceCMI


class AttrDict(dict):
    def __init__(self, *a, **k) -> None:  # noqa: ANN002, ANN003
        super().__init__(*a, **k)
        self.__dict__ = self


def attr(d):  # noqa: ANN001, ANN201
    return AttrDict({k: attr(v) for k, v in d.items()}) if isinstance(d, dict) else d


def run_cdl(cdl, table, train: np.ndarray, variables: list[str], n_actions: int, args):  # noqa: ANN001, ANN201
    import torch

    IdentityEncoder, InferenceCMI = cdl
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    names = [*variables, REWARD, TERMINATED]
    cards = [max(2, len(table.values(v))) for v in variables]
    cards += [max(2, len(table.values(REWARD))), max(2, len(table.values(TERMINATED)))]
    keys = [f"v{i}" for i in range(len(names))]
    params = attr(
        {
            "device": torch.device("cpu"),
            "obs_keys": keys,
            "goal_keys": [],
            "obs_spec": {k: np.zeros(1, dtype=np.float32) for k in keys},
            "obs_dims": {k: np.array([c]) for k, c in zip(keys, cards, strict=True)},
            "continuous_state": False,
            "continuous_action": False,
            "continuous_factor": False,
            "action_dim": n_actions,
            "encoder_params": {"encoder_type": "identity"},
            "env_params": {"num_env": 1, "env_name": "ours"},
            "training_params": {"inference_gradient_steps": 1, "load_inference": ""},
            "inference_params": {
                "n_pred_step": 1,
                "batch_size": 64,
                "lr": 1e-4,
                "train_prop": 0.9,
                "residual": False,
                "log_std_min": -20,
                "log_std_max": 0,
                "grad_clip_norm": 20000,
                "cmi_params": {
                    "feature_fc_dims": [64, 64],
                    "generative_fc_dims": [64, 64],
                    "causal_pred_reward_weight": 0.0,
                    "pred_diff_reward_weight": 1.0,
                    "eval_tau": 0.999,
                    "eval_freq": 10,
                    "eval_steps": 1,
                    "eval_batch_size": 32,
                    "CMI_threshold": args.cmi_threshold,
                },
            },
        }
    )
    encoder = IdentityEncoder(params)
    model = InferenceCMI(encoder, params)
    cur = np.stack(
        [np.asarray(table._now[v])[train] for v in variables]
        + [np.zeros(len(train), np.int64)] * 2,
        1,
    )
    nxt = np.stack(
        [np.asarray(table._next[v])[train] for v in variables]
        + [np.asarray(table.rewards)[train], np.asarray(table.outcomes)[train]],
        1,
    )
    act = np.asarray(table.actions)[train]
    rng = np.random.default_rng(args.seed)
    cp = params.inference_params.cmi_params

    def batch(n):  # noqa: ANN001, ANN202
        i = rng.integers(len(train), size=n)
        obs = {k: torch.tensor(cur[i, j : j + 1], dtype=torch.float32) for j, k in enumerate(keys)}
        nob = {
            k: torch.tensor(nxt[i, None, j : j + 1], dtype=torch.float32)
            for j, k in enumerate(keys)
        }
        return obs, torch.tensor(act[i, None, None], dtype=torch.int64), nob

    for step in range(args.grad_steps):
        model.train()
        model.update(*batch(params.inference_params.batch_size))
        if (step + 1) % cp.eval_freq == 0:
            model.eval()
            model.update_mask(*batch(cp.eval_batch_size))
    mask = model.get_mask().cpu().numpy()  # (d, d+1): mask[i, j]: j -> next i; j = d: action
    d = len(names)
    parents = {
        names[i]: {names[j] if j < d else ACTION for j in range(d + 1) if mask[i, j] and j != i}
        for i in range(d)
    }
    # Self-edges are always on in CDL; a variable's own current value is a parent of its next
    # value unless it is R_o/beta_o (whose "current" value is a constant).
    for n in names[:-2]:
        parents[n].add(n)
    from model.inference_utils import get_state_abstraction  # type: ignore[import-not-found]

    own = [names[i] for i in get_state_abstraction(mask) if i < len(variables)]
    cmi = model.mask_CMI.cpu().numpy()
    return parents, own, cmi


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cdl", required=True, help="clone of wangzizhao/CausalDynamicsLearning")
    parser.add_argument("--domain", default="taxi")
    parser.add_argument("--passengers", type=int, default=3)
    parser.add_argument("--operator", default="", help="lifted operator; default: all")
    parser.add_argument("--rows", default="1000,3000,10000", help="training rows per ground op")
    parser.add_argument("--heldout", type=int, default=5000)
    parser.add_argument("--grad-steps", type=int, default=30000)
    parser.add_argument("--cmi-threshold", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/archive/largo/cdl/run")
    args = parser.parse_args(argv)
    cdl = load_cdl(args.cdl)
    problem = make_problem(args.domain, passengers=args.passengers)
    sizes = [int(x) for x in args.rows.split(",")]
    tables = build_tables(problem, collect_ground(problem, max(sizes) + args.heldout, args.seed))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# CDL vs grounded TRIM, {args.domain}"
        + (f", {args.passengers} passengers" if args.domain == "taxi" else "")
        + f", seed {args.seed}, CMI threshold {args.cmi_threshold}, {args.grad_steps} gradient steps\n",
        "| ground operator | train rows | method | kept | held-out conflict rate | s |",
        "|---|---|---|---|---|---|",
    ]
    record = []
    done_ops: set[str] = set()
    for key, (table, op) in sorted(tables.items()):
        if op.name in done_ops or (args.operator and op.name != args.operator):
            continue  # one grounding per lifted operator
        done_ops.add(op.name)
        rows = np.flatnonzero(np.asarray(table.in_scope, dtype=bool))
        held = rows[-args.heldout :]
        variables = [c.name for c in table.columns if not c.static]
        for n in sizes:
            train = rows[: min(n, len(rows) - len(held))]
            # Grounded TRIM refined on the same rows (a copy restricted to them).
            res = {}
            sub = _subset(table, train)
            statics = [c.name for c in sub.columns if c.static]
            for start in ("empty", "pddl"):
                t0 = time.time()
                g = ground_start(problem, op, start, sub)
                refine(sub, g)
                trim_kept = sorted(k for k in g.kept(statics, {}) if k not in statics)
                res[f"grounded TRIM ({start} start)"] = (trim_kept, time.time() - t0)
            t0 = time.time()
            parents, own, cmi = run_cdl(
                cdl, table, train, variables, problem.domain.n_actions, args
            )
            res["CDL + Unroll(R, beta)"] = (unroll(parents), time.time() - t0)
            res["CDL own abstraction"] = (own, 0.0)
            res["full ground state"] = (variables, 0.0)
            for method, (kept, secs) in res.items():
                rate = conflict_rate(table, held, kept)
                lines.append(
                    f"| {key} | {len(train)} | {method} | {', '.join(kept) or 'none'} | "
                    f"{rate:.4f} | {secs:.0f} |"
                )
                print(lines[-1], flush=True)
                record.append(
                    {
                        "operator": key,
                        "rows": int(len(train)),
                        "method": method,
                        "kept": kept,
                        "conflict_rate": rate,
                        "seconds": secs,
                    }
                )
            (out / "summary.md").write_text("\n".join(lines) + "\n")
            (out / "record.json").write_text(json.dumps(record, indent=1))
    return 0


def _subset(table, idx: np.ndarray):  # noqa: ANN001, ANN202
    """A table with only rows ``idx`` (codes kept, so values stay comparable)."""
    import copy

    sub = copy.copy(table)
    sub.states = [table.states[i] for i in idx]
    sub.next_states = [table.next_states[i] for i in idx]
    sub.bindings = [table.bindings[i] for i in idx]
    for f in ("actions", "rewards", "outcomes", "in_scope", "episodes"):
        setattr(sub, f, [getattr(table, f)[i] for i in idx])
    sub._now = {k: [v[i] for i in idx] for k, v in table._now.items()}
    sub._next = {k: [v[i] for i in idx] for k, v in table._next.items()}
    sub._others, sub._world = [], []
    return sub


if __name__ == "__main__":
    raise SystemExit(main())
