"""Moves result files from the folders used until Dec 23, 2026 to one folder per domain.

    python -m reprel.scripts.move_results            # print the moves
    python -m reprel.scripts.move_results --apply    # do them

The tracked files are moved already. Run it on a machine that also holds files git ignores
(models, learned Q-values, networks), after pulling. A file whose new place is taken by a file
with other contents is left where it is and printed. results/README.md describes the folders.
"""

from __future__ import annotations

import argparse
import filecmp
import re
import shutil
from pathlib import Path

ROOT = Path("results")
GRIDS = "minigrid|dungeon|craftworld|office|goldminer"
PLANNING = {"clear": "blocksworld", "put_on": "blocksworld", "move_disk": "hanoi",
            "load": "logistics", "deliver": "logistics"}
FEW, ZERO, WHOLE = "runs/few_shot", "runs/zero_shot", "runs/whole_task"

# old folder or file under rddl_taxi / rddl_boxworld (regular expression) -> new folder
TAXI = [
    (r"summary", ""), (r"locality", "../studies/locality/taxi"),
    (r"proposer", "proposals/main"), (r"haiku_candidates", "proposals"),
    (r"(gen_)?(five|four|six|walls)_\w*[23]p", "models"),
    (r"d2l_\w+|baselines|window|coarse_to_fine", "abstractions"),
    (r"overall", WHOLE),
    (r"cells|cells_reset|fewshot\w*(-10k)?(\.\w+)?|grl\w*", FEW),
    (r"candidates_\w+\.\w+|zeroshot_\w+\.json|zero_shot_2x|generalize\w*|qdev\.json"
     r"|failure_analysis\.\w+", ZERO),
]
BOXWORLD = [
    (r"summary", ""), (r"locality", "../studies/locality/boxworld"),
    (r"proposer", "proposals/main"), (r"proposer_rule", "proposals/rule"),
    (r"eight|five|four|new6|ten|three|train|twelve", "models"),
    (r"d2l_\w+|excluded", "abstractions"), (r"overall", WHOLE),
    (r"eval\w*|fewshot\w*(-10k)?(\.\w+)?|grl\w*|larger|reset|rule_runs", FEW),
    (r"candidates_\w+\.\w+|zeroshot_\w+\.json|zero_shot_2x|r10c0_fixed_direction\.json"
     r"|failure_analysis\.\w+", ZERO),
]


def _table(domain: str, rows: list[tuple[str, str]], rest: str) -> str:
    first, _, tail = rest.partition("/")
    for pattern, folder in rows:
        if re.fullmatch(pattern, first):
            renamed = folder.startswith(("../", "proposals/"))
            parts = [folder] + ([] if renamed else [first]) + ([tail] if tail else [])
            path = "/".join(p for p in parts if p)
            return path[3:] if path.startswith("../") else f"{domain}/{path}"
    raise ValueError(f"no place for {domain}: {rest}")


def _grid(rest: str, sampled: bool) -> str:
    if rest.startswith("haiku/scripts/"):
        return "studies/grid/proposer_scripts/" + rest.removeprefix("haiku/scripts/")
    name = rest.rsplit("/", 1)[-1]
    if name == "table.md":
        return f"studies/grid/table{'' if sampled else '_exact_q'}.md"
    found = re.search(rf"(?:^|_)({GRIDS})(?=[_.])", name)
    if not found:
        raise ValueError(f"no domain in {rest}")
    d = found[1]
    folder = rest.rpartition("/")[0]
    if folder.startswith("haiku/"):
        return f"{d}/proposals/{folder.removeprefix('haiku/')}/{name}"
    if folder == "d2l":
        return f"{d}/abstractions/d2l/{name}"
    if folder == "starts":
        return f"{d}/runs/starts/{name}"
    if folder == "task/starts":
        return f"{d}/{WHOLE}/starts/{name}"
    if folder == "task/nets":
        return f"{d}/{WHOLE}/nets{'' if sampled else '_exact_q'}/{name}"
    if folder == "task":
        return f"{d}/{WHOLE}/{name}" if sampled else f"archive/exact_q/whole_task/{name}"
    if folder == "data":
        return f"{d}/learned_q/data/{name}"
    if folder in ("", "grl"):
        if re.search(r"_s\d+\.json$", name):
            return f"{d}/learned_q/{name}"
        sub = "" if sampled else "exact_q/"
        return f"{d}/{FEW}/{sub}{folder + '/' if folder else ''}{name}"
    raise ValueError(f"no place for {rest}")


def _planning(rest: str) -> str:
    if m := re.match(r"haiku/control/c(\d+)/(.+)", rest):
        d = "blocksworld" if int(m[1]) < 5 else "hanoi"
        return f"{d}/proposals/control/c{m[1]}/{m[2]}"
    if rest.startswith(("haiku/scripts/", "haiku/table.")):
        return "studies/planning/" + rest
    if rest.startswith(("practice/", "grl/")):
        return "archive/exact_q/planning/" + rest
    folder, _, name = rest.rpartition("/")
    if name == "table.md":
        return f"studies/planning/{folder or 'zero_shot'}_table.md"
    if folder.startswith("haiku/"):
        found = re.search(rf"_({'|'.join(PLANNING)})(?:_a\d+)?\.\w+$", name)
        if not found:
            raise ValueError(f"no operator in {rest}")
        return f"{PLANNING[found[1]]}/proposals/{folder.removeprefix('haiku/')}/{name}"
    found = re.match(r"(?:check_)?(blocksworld|hanoi|logistics)_", name)
    places = {"": ZERO, "d2l": "abstractions/d2l", "few_shot": FEW, "grl_starts": f"{FEW}/grl",
              "sampled": "learned_q"}
    if not found or folder not in places:
        raise ValueError(f"no place for {rest}")
    return f"{found[1]}/{places[folder]}/{name}"


def new_path(old: str) -> str | None:
    """The new place of a file, both relative to results/; None if its folder is not an old one."""
    first, _, rest = old.partition("/")
    if first == "rddl_taxi":
        return _table("taxi", TAXI, rest)
    if first == "rddl_boxworld":
        return _table("boxworld", BOXWORLD, rest)
    if first in ("rddl_grid", "rddl_grid_sampled"):
        return _grid(rest, first == "rddl_grid_sampled")
    if first == "rddl_planning":
        return _planning(rest)
    if first in ("selection", "loop_ablation", "sampled_q"):
        return f"studies/{old}"
    if first == "largo" and rest.startswith("miconic/"):
        return f"miconic/{WHOLE}/" + rest.removeprefix("miconic/")
    archive = {"forge": "forge_dec14", "largo": "largo", "dynabs": "dynabs", "grid": "grid_python"}
    return f"archive/{archive[first]}/{rest}" if first in archive else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    moves, skipped = {}, []
    for f in sorted(p for p in ROOT.rglob("*") if p.is_file()):
        old = f.relative_to(ROOT).as_posix()
        try:
            new = new_path(old)
        except ValueError as e:
            skipped.append(f"{old}: {e}")
            continue
        if new:
            moves[f] = ROOT / new
    if len(set(moves.values())) != len(moves):
        raise SystemExit("two files would get the same place")
    done = 0
    for f, g in moves.items():
        if g.exists() and not filecmp.cmp(f, g, shallow=False):
            skipped.append(f"{f}: {g} exists with other contents")
        elif not a.apply:
            print(f"{f} -> {g}")
        elif g.exists():
            skipped.append(f"{f}: same file as {g}, not removed")
        else:
            g.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(f, g)
            done += 1
    print(*skipped, sep="\n")
    print(f"{done if a.apply else len(moves)} files {'moved' if a.apply else 'to move'}, "
          f"{len(skipped)} left where they are")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
