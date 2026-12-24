"""Why the picks of ``taxi_new_maps`` learn less than Expert-written: merged states with
different optimal values.

    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_value_split <new map> [run ...]

Learns with each pick (rule "6_least") three times: as it is, with every abstract state split by
the exact V* of its members, and with the same labels shuffled among the members, which gives as
many states without the meaning. V* needs the solved map, so this is a diagnosis, not a method.
Success after 50,000 steps, seeds 0 and 1; one JSON line per run.
"""

from __future__ import annotations

import copy
import json
import random
import sys
from collections import defaultdict
from statistics import mean

from . import taxi_cells as tc
from . import taxi_new_maps as nm
from . import taxi_overall as to

OPS = ("pickup", "drop")


def split(run: to.Run, value: dict[int, float], *, shuffle: bool) -> to.Run:
    label = dict(value)
    if shuffle:
        members, rng = defaultdict(list), random.Random(0)
        for i, (op, x, _acts) in run.env.items():
            members[op, x].append(i)
        for states in members.values():
            labels = [value[i] for i in states]
            rng.shuffle(labels)
            label.update(zip(states, labels, strict=True))
    out = copy.copy(run)
    out.env = {i: (op, (x, label[i]), acts) for i, (op, x, acts) in run.env.items()}
    out.init = {op: {((x, v), b): q for v in {label[i] for i in run.env if run.env[i][0] == op}
                     for (x, b), q in run.init[op].items()} for op in OPS}
    return out


def main(argv: list[str]) -> int:
    s, runs = argv[0], [int(n) for n in argv[1:]] or list(range(5))
    model = nm._model(s)
    qs = {k: q for op in OPS for k, q in nm._test(op, s)[1]["q"].items()}
    tc.ROUNDS = "6_least"
    for n in runs:
        run = to.Run(OPS, f"haiku_{n}", s, model)
        value = {i: round(max(qs[run.key[i]].q[i].values()), 4) for i in run.env}
        variants = {"as_is": run, "split": split(run, value, shuffle=False),
                    "shuffled": split(run, value, shuffle=True)}
        print(json.dumps({"map": s, "run": n + 1, **{
            k: round(mean(to.fewshot(r, seed)[-1] for seed in (0, 1)), 3)
            for k, r in variants.items()}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
