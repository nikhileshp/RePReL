"""Taxi maps that no rule was chosen on: how the picks of the five proposal runs do there.

    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_new_maps build [jobs]
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_new_maps run [jobs]
    python -m reprel.rddl.taxi_new_maps table
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_new_maps hard [jobs]   # 8x8 to 20x20

Four 5 x 5 maps with 5 random wall cells and four 6 x 6 maps with 8, two passengers, the depots in
the corners, drawn with one fixed seed. The rules are the keys of ``proposal_picks.picks``. Whole
task with operators, 50,000 steps, five seeds, as ``taxi_overall``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from functools import cache, lru_cache
from statistics import mean

import numpy as np

from . import taxi_cells as tc
from . import taxi_exact as tx
from . import taxi_generalize as tg
from . import taxi_overall as to
from .proposal_picks import RUNS, picks

MAPS = {f"{word}_n{k}": (size, walls) for word, size, walls in (("five", 5, 5), ("six", 6, 8))
        for k in range(4)}
RULES = ("3", "3_error", "3_least", "6", "6_error", "6_least")
DIR = tx.OUT / "runs/whole_task/new_maps"


def layouts(maps: dict[str, tuple[int, int]] = MAPS, seed: int = 24,
            other: tuple[str, ...] = (), places: int = 4) -> dict[str, str]:
    """name -> ASCII map, registered in ``taxi_layouts``; none of them is one of ``other``. Depots:
    the corners and, up to ``places``, random cells."""
    from reprel.domains.taxi_layouts import LAYOUTS, parse_layout

    rng, out = np.random.default_rng(seed), {}
    for name, (n, walls) in maps.items():
        label = {(0, 0): "R", (0, n - 1): "G", (n - 1, 0): "Y", (n - 1, n - 1): "B"}
        inner = [(r, c) for r in range(n) for c in range(n) if (r, c) not in label]
        while True:
            wall = {inner[int(i)] for i in rng.choice(len(inner), walls, replace=False)}
            free = {(r, c) for r in range(n) for c in range(n)} - wall
            todo, reach = [(0, 0)], {(0, 0)}
            while todo:
                r, c = todo.pop()
                for cell in {(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)} & free - reach:
                    reach.add(cell)
                    todo.append(cell)
            text = "\n".join(["w" * (n + 2), *("w" + "".join(
                "w" if (r, c) in wall else label.get((r, c), " ") for c in range(n)) + "w"
                for r in range(n)), "w" * (n + 2)]) + "\n"
            if places > 4:
                rows = [list(x) for x in text.splitlines()]
                rest = sorted(free - set(label))
                for k, i in enumerate(rng.choice(len(rest), places - 4, replace=False)):
                    r, c = rest[int(i)]
                    rows[r + 1][c + 1] = "ACDE"[k]
                text = "\n".join(map("".join, rows)) + "\n"
            if reach == free and text not in out.values() and text not in other:
                break
        out[name], LAYOUTS[name] = text, parse_layout(text)
    return out


layouts()
# the test of ``same_no_feedback``: 6x6 maps that no other study uses
FRESH = {f"six_f{k}": (6, 8) for k in range(12)}
layouts(FRESH, 30, tuple(layouts().values()))
# larger test maps with the same share of wall cells (8 of 36), 12 per size
HARD = {f"{word}_h{k}": (n, round(n * n * 8 / 36)) for word, n in (
    ("eight", 8), ("ten", 10), ("twelve", 12)) for k in range(12)}
layouts(HARD, 31)
# 10x10 with 8 places where passengers wait and want to go (Diuk et al. 2008), and 20x20 with 4
# passengers; each model has a few random choices of the passengers, with the taxi on every cell
PLACES = {f"ten8_h{k}": (10, 22) for k in range(12)}
PEOPLE = {f"twenty_h{k}": (20, 89) for k in range(12)}
layouts(PLACES, 32, places=8)
layouts(PEOPLE, 33)
LARGE = [*HARD, *PLACES, *PEOPLE]
tg.TASKS.update({**dict.fromkeys(PLACES, 20), **dict.fromkeys(PEOPLE, 3)})
tg.TEST_SETS.update({name: (lambda name=name: [name], 4) for name in PEOPLE})
tg.TEST_SETS.update({name: (lambda name=name: [name], 2) for name in (*MAPS, *FRESH, *HARD, *PLACES)})


def candidate_id(rule: str, op: str, run: int) -> tuple[int, int, int]:
    h = picks("taxi")[rule][op][run]
    return run, h["round"], h["index"]


def one(job: tuple) -> None:
    """One pair of candidates (or a method of ``taxi_cells``) on one map."""
    s, method, rule = job
    f = DIR / s / (f"{method}.json" if rule is None else "run{}_{}.json".format(
        int(method[6:]), "_".join("r{1}c{2}".format(*candidate_id(rule, op, int(method[6:])))
                                  for op in ("pickup", "drop"))))
    if f.exists():
        return
    tc.ROUNDS = rule
    run = to.Run(("pickup", "drop"), method, s, _model(s))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"abstract_states": run.size, "zero_shot": run.zero_shot(),
                             "few_shot": [to.fewshot(run, seed) for seed in to.SEEDS]}))
    print(s, f.stem, flush=True)


def _model(s: str):  # noqa: ANN202
    tc.tp.load_rows = _train
    tc.test_rows = _test
    return _test("task", s)[1]["model"]


_train = cache(tc.tp.load_rows)
_test = lru_cache(3)(tg.test_rows)  # one map: task, pickup, drop


def jobs() -> list[tuple]:
    todo = {}
    for s in MAPS:
        for m in ("ours", "dfoci"):
            todo[s, m] = (s, m, None)
        for rule in RULES:
            for n in RUNS:
                ids = tuple(candidate_id(rule, op, n) for op in ("pickup", "drop"))
                todo.setdefault((s, ids), (s, f"haiku_{n}", rule))
    return list(todo.values())


def table() -> None:
    def cell(s: str, stem: str) -> tuple[float, float, dict]:
        d = json.loads((DIR / s / f"{stem}.json").read_text())
        return d["zero_shot"]["success_random"], mean(c[-1] for c in d["few_shot"]), \
            d["abstract_states"]

    text = ["Whole task on eight new maps: zero-shot, then after 50,000 steps. Mean over the maps"
            " of a size, the five proposal runs and five seeds.", "",
            "| rule | states, pickup + drop | 5x5 zero-shot | 5x5 | 6x6 zero-shot | 6x6 |",
            "|---|---|---|---|---|---|"]
    for rule in (*RULES, "ours", "dfoci"):
        stems = [rule] if rule in ("ours", "dfoci") else [
            f"run{n}_" + "_".join("r{1}c{2}".format(*candidate_id(rule, op, n))
                                  for op in ("pickup", "drop")) for n in RUNS]
        got = {w: [cell(s, st) for s in MAPS if s.startswith(w) for st in stems]
               for w in ("five", "six")}
        size = " + ".join(f"{mean(g[2][op] for g in got['five']):.0f}" for op in ("pickup", "drop"))
        text.append(f"| {rule} | {size} | " + " | ".join(
            f"{mean(g[k] for g in got[w]):.3f}" for w in got for k in (0, 1)) + " |")
    text += ["", "After 50,000 steps per proposal run (mean over the maps of a size):", "",
             "| rule | size | run 1 | run 2 | run 3 | run 4 | run 5 |",
             "|---|---|---|---|---|---|---|"]
    for rule in RULES:
        for w in ("five", "six"):
            per = [mean(cell(s, f"run{n}_" + "_".join(
                "r{1}c{2}".format(*candidate_id(rule, op, n)) for op in ("pickup", "drop")))[1]
                for s in MAPS if s.startswith(w)) for n in RUNS]
            size = {"five": "5x5", "six": "6x6"}[w]
            text.append(f"| {rule} | {size} | " + " | ".join(f"{x:.2f}" for x in per) + " |")
    (DIR / "table.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main(argv: list[str]) -> int:
    n = int(argv[1]) if len(argv) > 1 else 4
    if argv[0] == "table":
        table()
        return 0
    if argv[0] == "build":
        DIR.mkdir(parents=True, exist_ok=True)
        (DIR / "maps.json").write_text(json.dumps(layouts(), indent=1))
    if argv[0] in ("fresh", "hard"):
        todo = [s for s in (FRESH if argv[0] == "fresh" else LARGE) if not (tx.OUT / f"models/gen_{s}/summary.json").exists()]
        with mp.get_context("spawn").Pool(n) as pool:
            for _ in pool.imap(tg.build_set, todo, chunksize=1):
                pass
        return 0
    todo = jobs() if argv[0] == "run" else [
        s for s in MAPS if not (tx.OUT / f"models/gen_{s}/summary.json").exists()]
    with mp.get_context("spawn").Pool(n) as pool:
        for _ in pool.imap(tg.build_set if argv[0] == "build" else one, todo, chunksize=1):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
