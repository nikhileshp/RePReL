# ruff: noqa: E501
"""Job list of the per-step replay main batch (``results/dynabs/online_k<k>/``).

Ours (LLM start 1d, PDDL start 1p): each old run's exact command (the full_state-on runs of
``results/dynabs/fullstate_n`` at N = 10K-50K, the stored 100K runs at N = 100K; taken from the
job files, or from the ``argv=`` line of the run's log when no job file holds it), with only
``--step-replay k --epsilon-schedule global`` added and ``--out`` set to the new folder. The
stored Llama generations are reused (``--starts`` as before; no LLM call).
D-FOCI and full state: ``scripts/dynabs_spread_replay.py --k k`` over the old Ours (LLM start)
run's online steps (Box World D-FOCI: the RePReL rule, the default spec).
pddl_frozen: the PDDL start's command with ``--refine off`` added, at N = 25K and 100K
(``<root>/pddl_frozen/steps_<N>``).

Order (the paper's cells first): (a) every kind at N = 25K; (b) Box World, every N; (c) N = 100K;
(d) N = 10K and 50K; longest first within a group.

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_online_k_jobs.py --k 64
Writes ``results/dynabs/online_k<k>/jobs.txt`` (longest first) and prints the count.
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
from pathlib import Path

from dynabs_fullstate_n import folder

SETTINGS = ("taxi_p2", "taxi_p3", "office", "boxworld")
NS = (10_000, 25_000, 50_000, 100_000)
SEEDS = range(3000, 3010)
ENV = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=scripts nice -n 10 uv run python"
UPDATES = Path("results/dynabs/fullstate_n/analysis/updates.csv")


def _matches(args: str, setting: str, start: str, seed: int) -> bool:
    dom = "taxi" if setting.startswith("taxi") else setting
    ok = f"--domain {dom} " in args and f"--seed {seed} " in args and f"--condition {start} " in args
    return ok and (not setting.startswith("taxi") or f"--passengers {setting[-1]} " in args)


def old_args(setting: str, start: str, n: int, seed: int, lines: list[str]) -> str:
    """The arguments of the old run, without ``--out``."""
    out = str(folder("on", n, setting, start))
    found = {re.sub(r".*dynabs_exp1\.py ", "", line) for line in lines
             if re.search(rf"--out {re.escape(out)}/?(\s|$)", line) and "random_items" not in line}  # fmt: skip
    found = {a for a in found if _matches(a + " ", setting, start, seed)}
    if not found:  # the run's own log
        for log in sorted(glob.glob(f"{out}/logs/dynabs_exp1-*.log")):
            text = Path(log).read_text(errors="replace")
            m = re.search(r"argv=(.*?) commit=", text)
            if m and "status=ok" in text and _matches(m.group(1) + " ", setting, start, seed):
                found.add(m.group(1))
    if len(found) != 1:
        raise LookupError(f"{len(found)} commands for {setting} {start} N={n} seed={seed}")
    return re.sub(r"\s*--out \S+", "", found.pop()).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, required=True)
    args = parser.parse_args()
    root = Path(f"results/dynabs/online_k{args.k}")
    lines = [line.strip() for f in glob.glob("results/**/*jobs*.txt", recursive=True) for line in open(f) if "dynabs_exp1.py" in line]
    steps = {(r["setting"], int(r["N"]), int(r["seed"])): int(r["steps_end"]) for r in csv.DictReader(UPDATES.open())
             if (r["kind"], r["mode"], r["start"]) == ("loop", "on", "1d")}  # fmt: skip
    jobs: list[tuple[int, int, str]] = []
    for s in SETTINGS:
        for n in NS:
            for seed in SEEDS:
                t = steps[(s, n, seed)]
                group = 0 if n == 25_000 else 1 if s == "boxworld" else 2 if n == 100_000 else 3
                flags = f"--step-replay {args.k} --epsilon-schedule global"
                for start in ("1d", "1p"):
                    a = old_args(s, start, n, seed, lines)
                    jobs.append((group, t, f"{ENV} scripts/dynabs_exp1.py {a} {flags} --out {root}/steps_{n}"))
                    if start == "1p" and n in (25_000, 100_000):
                        jobs.append((group, t, f"{ENV} scripts/dynabs_exp1.py {a} {flags} --refine off --out {root}/pddl_frozen/steps_{n}"))
                for ab in ("dfoci", "none"):
                    jobs.append((group, t, f"{ENV} scripts/dynabs_spread_replay.py --setting {s} --abstraction {ab} --n {n} --seed {seed} --k {args.k} --out {root}/spread"))
    jobs.sort(key=lambda j: (j[0], -j[1] * (1.6 if "boxworld" in j[2] else 1.0)))
    root.mkdir(parents=True, exist_ok=True)
    (root / "jobs.txt").write_text("\n".join(j for *_, j in jobs) + "\n")
    print(f"{len(jobs)} jobs -> {root / 'jobs.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
