"""Do more training maps, with more walls, make split abstractions transfer? No new LLM calls.

    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_more_maps learn [jobs]
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_more_maps pick [jobs]
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_more_maps split [jobs]
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_more_maps run [jobs]
    python -m reprel.rddl.taxi_more_maps table

Adds twelve 4 x 4 maps to the four training maps: four each with 3, 4 and 5 wall cells, drawn with
one fixed seed (the maps so far have at most 2). The abstractions are the picks "6_least".
Training Q-values are learned from acting and resetting on each map (``sampled_q``), and only states
are used whose values do not lean on an action that was never tried (``sampled_select``).

  split_4    split on the four maps, as ``taxi_train_split`` does with exact Q-values
  as_is_16   not split; the starting Q-values come from all sixteen maps
  split_16   split on the sixteen maps
  pick_16    picked again, by the same rule, with every saved candidate scored on the sixteen maps
  pick_split_16  the same, then split on the sixteen maps

Fixed before the runs: more maps help if ``split_16`` is at least .10 above the .62 that splitting
on the four maps reaches on the 6 x 6 maps, and better in at least 4 of the 5 proposal runs.
Result: .67, and better in 3 of 5 runs, so no. On the 5 x 5 maps .87 becomes .95 (``table.md``).
``pick`` was added after that result and is judged by the same two numbers. None of the 236 saved
candidates is safe on the sixteen maps, three of ten picks change, and .62 on 6 x 6 is no gain.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
from functools import cache
from statistics import mean

import numpy as np

from . import sampled_q as sq
from . import taxi_exact as tx
from . import taxi_new_maps as nm
from . import taxi_propose as tp
from . import taxi_train_split as ts
from .proposal_picks import EXCLUDED, RUNS, folder, least_rank, picks
from .sampled_select import sampled_rows, trusted_states

STEPS, DEPTH = 1_250_000, 3  # per map; as many as in the 5 million steps on the four maps
FIRST = ("four_open", "four_w0", "four_w1", "four_w2")
WALLS = (3, 4, 5)
ADDED = tuple(f"four_{w}walls{k}" for w in WALLS for k in range(4))
KINDS = {"split_4": FIRST, "as_is_16": FIRST + ADDED, "split_16": FIRST + ADDED,
         "pick_16": FIRST + ADDED, "pick_split_16": FIRST + ADDED}
DIR = nm.DIR.parent / "more_maps"
LEARNED = tx.OUT / "models/more_maps"


def register() -> dict[str, str]:
    """The added maps, also put in ``taxi_layouts``."""
    from reprel.domains.taxi_layouts import LAYOUTS, parse_layout

    tx.four_wall_layouts(8)
    rng, out = np.random.default_rng(16), {}
    label = {(0, 0): "R", (0, 3): "G", (3, 0): "Y", (3, 3): "B"}
    cells = {(r, c) for r in range(4) for c in range(4)}
    inner = sorted(cells - set(label))
    for name in ADDED:
        while True:
            wall = {inner[int(i)] for i in rng.choice(len(inner), int(name[5]), replace=False)}
            todo, reach = [(0, 0)], {(0, 0)}
            while todo:
                r, c = todo.pop()
                for cell in ({(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)}
                             & cells - wall - reach):
                    reach.add(cell)
                    todo.append(cell)
            text = "\n".join(["w" * 6, *("w" + "".join(
                "w" if (r, c) in wall else label.get((r, c), " ") for c in range(4)) + "w"
                for r in range(4)), "w" * 6]) + "\n"
            if reach == cells - wall and text not in out.values():
                break
        out[name], LAYOUTS[name] = text, parse_layout(text)
    return out


register()


def learn(name: str) -> None:
    f = LEARNED / f"{name}.pkl"
    if f.exists():
        return
    model = tx.build(name, 2, log_every=0)
    exact = {str(o): tx.q_star(model, o) for o in tx.operator_instances(model)
             if str(o) != tx.TASK}
    got, _ = sq.collect(model, STEPS, seed=0, checkpoints=1, log=lambda _: None)
    q = sq.learned_q(got, exact, replay=True)
    trusted = {k: trusted_states(got.data[k], got.legal, DEPTH) for k in q}
    kept = {k: tx.OperatorQ(k, [i for i in v.states if i in trusted[k]],
                            {i: v.q[i] for i in v.states if i in trusted[k]}) for k, v in q.items()}
    report = {"map": name, "states": sum(len(v.states) for v in exact.values()),
              "kept": sum(len(v.states) for v in kept.values()), **sq.compare_q(kept, exact)}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps({"model": model, "q": kept, "legal": got.legal, "report": report}))
    print(json.dumps(report), flush=True)


@cache
def training(maps: tuple[str, ...]) -> tuple[dict, dict]:
    """Merged model and learned Q-values of ``maps``."""
    models, qs, legal, off = [], {}, {}, 0
    for name in maps:
        d = pickle.loads((LEARNED / f"{name}.pkl").read_bytes())  # noqa: S301 - from ``learn``
        for k, v in d["q"].items():
            all_ = qs.setdefault(k, tx.OperatorQ(k, [], {}))
            all_.states += [i + off for i in v.states]
            all_.q.update({i + off: q for i, q in v.q.items()})
        legal.update({i + off: a for i, a in d["legal"].items()})
        models.append(d["model"])
        off += len(d["model"].states)
    return {"model": tx.merge(models, "more_maps"), "q": qs}, legal


def loader(maps: tuple[str, ...]):  # noqa: ANN201
    """Stands in for ``taxi_propose.load_rows``."""
    @cache
    def rows(op: str) -> tuple[list[tuple], dict]:
        data, legal = training(maps)
        return sampled_rows(op, data["q"], legal), data
    return rows


def one_pick(job: tuple) -> None:
    op, run = job
    f = DIR / "pick_16" / f"{op}_run{run}.json"
    if f.exists():
        return
    rows, data = loader(KINDS["pick_16"])(op)
    old = picks("taxi")["6_least"][op][run]
    hist = [h for h in tp.history(folder(op) / op / f"run{run}", op, lambda h: (h["round"],))
            if "error" not in h["result"] and (op, run, h["round"], h["index"]) not in EXCLUDED]
    for h in hist:
        h["result"] = tp.score(op, h["cand"], rows, data)
    ok = [h for h in hist if "error" not in h["result"]]
    best = min(ok, key=least_rank)
    keep = ("abstract_states", "unsafe", "mean_dev", "uncovered_share")
    at = {(h["round"], h["index"]): {k: h["result"][k] for k in keep} for h in ok}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({
        "cand": best["cand"], "round": best["round"], "index": best["index"],
        "before": at[old["round"], old["index"]], "after": at[best["round"], best["index"]],
        "scored": len(ok), "failed": len(hist) - len(ok),
        "safe": sum(v["unsafe"] == 0 for v in at.values())}, indent=1, default=list))
    print(op, run, "old", (old["round"], old["index"]), "new", (best["round"], best["index"]),
          at[old["round"], old["index"]], at[best["round"], best["index"]],
          "safe", sum(v["unsafe"] == 0 for v in at.values()), "of", len(ok), flush=True)


def one_split(job: tuple) -> None:
    op, run, kind = job
    f = DIR / kind / f"{op}_run{run}.json"
    if f.exists():
        return
    tp.load_rows = loader(KINDS[kind])
    if kind == "pick_split_16":
        new = json.loads((DIR / "pick_16" / f"{op}_run{run}.json").read_text())
        ts.picks = lambda _domain: {"6_least": {op: {run: new}}}
    r = ts.refine(op, run)
    if kind == "as_is_16":
        r = {"cand": picks("taxi")["6_least"][op][run]["cand"], "before": r["before"],
             "after": r["before"]}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r, indent=1))
    print(kind, op, run, r["before"], r["after"], flush=True)


def cand_of(kind: str, op: str, run: int) -> dict:
    return json.loads((DIR / kind / f"{op}_run{run}.json").read_text())["cand"]


def one(job: tuple) -> None:
    kind, s, n = job
    same = {"pick_16": "as_is_16", "pick_split_16": "split_16"}.get(kind)
    if same and all(cand_of(kind, op, n) == cand_of(same, op, n) for op in ts.OPS):
        f = DIR / kind / s / f"run{n}.json"  # the same abstractions, seeds and maps: not run twice
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text((DIR / same / s / f"run{n}.json").read_text())
        return
    ts.DIR = DIR / kind
    nm._train = loader(KINDS[kind])  # noqa: SLF001
    ts.one((s, n))


def table() -> None:
    P = picks("taxi")["6_least"]

    def of(place, s: str, n: int) -> tuple[float, float, float]:  # noqa: ANN001
        d = json.loads((place / s / f"run{n}.json").read_text())
        z = d["zero_shot"]
        return z["success_random"], mean(c[-1] for c in d["few_shot"]), 1 - z["coverage"]

    def before(s: str, n: int) -> tuple[float, float, float]:
        stem = "_".join(f"r{P[op][n]['round']}c{P[op][n]['index']}" for op in ts.OPS)
        d = json.loads((nm.DIR / s / f"run{n}_{stem}.json").read_text())
        z = d["zero_shot"]
        return z["success_random"], mean(c[-1] for c in d["few_shot"]), 1 - z["coverage"]

    text = ["Whole task on the eight new maps. Mean over the maps of a size, five proposal runs and"
            " five seeds.", "",
            "| size | training | zero-shot | states without a value | 50,000 steps | per run |",
            "|---" * 6 + "|"]
    rows = {"as is, 4 maps (exact Q)": before,
            "split, 4 maps (exact Q)": lambda s, n: of(nm.DIR.parent / "train_split", s, n),
            **{k: (lambda s, n, k=k: of(DIR / k, s, n)) for k in KINDS}}
    for w, size in (("five", "5x5"), ("six", "6x6")):
        maps = [s for s in nm.MAPS if s.startswith(w)]
        for name, get in rows.items():
            per = [[mean(x) for x in zip(*(get(s, n) for s in maps), strict=True)] for n in RUNS]
            z, few, un = (mean(p[k] for p in per) for k in range(3))
            text.append(f"| {size} | {name} | {z:.3f} | {un:.2f} | {few:.3f} | "
                        + " ".join(f"{p[1]:.2f}" for p in per) + " |")
    text += ["", "| training | operator | abstract states | unsafe | mean Q-value error |",
             "|---" * 5 + "|"]
    for kind in KINDS:
        for op in ts.OPS:
            r = [json.loads((DIR / kind / f"{op}_run{n}.json").read_text()) for n in RUNS]
            text.append(f"| {kind} | {op} | " + " | ".join(
                f"{mean(x['before'][k] for x in r):.3g} -> {mean(x['after'][k] for x in r):.3g}"
                for k in ("abstract_states", "unsafe", "mean_dev")) + " |")
    (DIR / "table.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main(argv: list[str]) -> int:
    if argv[0] == "table":
        table()
        return 0
    do, jobs = {
        "learn": (learn, [*FIRST, *ADDED]),
        "split": (one_split, [(op, n, k) for k in KINDS if k != "pick_16"
                             for op in ts.OPS for n in RUNS]),
        "pick": (one_pick, [(op, n) for op in ts.OPS for n in RUNS]),
        "run": (one, [(k, s, n) for k in ("split_16", "split_4", "as_is_16",
                                              "pick_split_16", "pick_16")
                      for s in nm.MAPS for n in RUNS])}[argv[0]]
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "maps.json").write_text(json.dumps(register(), indent=1))
    with mp.get_context("spawn").Pool(int(argv[1]) if len(argv) > 1 else 3) as pool:
        for _ in pool.imap(do, jobs, chunksize=1):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
