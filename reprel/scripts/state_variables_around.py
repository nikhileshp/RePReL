"""The state variables and action features behind "around" in ``plot_distances``, as Markdown.

    GRID_SAMPLED=1 BOXWORLD_NEW=1 python -m reprel.scripts.state_variables_around OUTPUT_FILE
"""

import sys
from pathlib import Path

from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_validate as sv
from reprel.rddl import same_validate_d2l as vd
from reprel.scripts import plot_distances as pd
from reprel.scripts.plot_final import DOMAINS, HELD, RUNS


def ours(dom: str, op: str) -> list[tuple[int, dict]]:
    nf.VERSION = "through" if dom == "taxi" else "around"  # nothing is in the way in Taxi
    _, ids, names = pd.loop_free(dom, "around")
    out = []
    for n, name in enumerate(names):
        if name in ids:
            pick = dict(zip(nf.OPS[dom], ids[name].split(":")[1].split(","), strict=True))
            out.append((n, next(h["cand"] for h in nf.history("feedback", dom, op, n)
                                if sv.cid(h) == pick[op])))
    return out


def d2l(dom: str, op: str, label: str) -> list[tuple[int, str, list[str]]]:
    """(run, name of the pick, its features)."""
    m, home = pd.GREEDY[label]
    if dom == "boxworld":
        res = sv.read(home / f"fresh_{dom}.json")
        if not res:
            return []
        name = next(iter(res)).split("|")[0].split(",")[vd.ops(dom).index(op)]
        folder = HELD / ("d2l_around" if m == "d2l" else "d2l_greedy_slack2_tol/around")
        saved = sv.read(folder / f"{dom}_{op}.json")
        if name == "greedy8":  # kept with the pool
            saved = {name: sv.read(Path(f"results/studies/same_facts/around/d2l/{dom}_{op}_k8.json"
                                        ))["greedy"]}
        return [(0, name, saved[name.removesuffix("+q")]["features"])]
    picks = sv.read(RUNS / "around" / f"picks_{dom}.json")
    return [(n, p[op], sv.read(RUNS / "around/select" / f"{dom}_{op}_run{n}.json")[m][p[op]][
        "features"]) for n in range(5) if (p := picks.get(f"{m}_run{n}"))]


def main() -> None:
    text = ["# State variables of the abstractions with distances around obstacles", "",
            "Ours: the candidate of each LLM run, picked on the validation maps among those "
            "without a loop from the states where training plans begin the operator. D2L: its "
            'selected features ("+q": with the fallback to the highest mean Q-value). D2L in '
            'Taxi is the same for both distances, see the table for "through".', ""]
    code: list[str] = []
    for dom, (title, _) in DOMAINS.items():
        text += [f"## {title}", ""]
        for op in vd.ops(dom):
            text += [f"### `{op}`", ""]
            for n, cand in ours(dom, op):
                phi, psi = (", ".join(f"`{f['name']}`" for f in cand[k]) for k in ("phi", "psi"))
                text.append(f"- Ours, run {n + 1}: {phi}; for actions {psi}")
                code += [f"## {title}, `{op}`, run {n + 1}", "", *(
                    f"```python\n# {f['name']}\n{f['code']}\n```\n"
                    for f in (*cand["phi"], *cand["psi"]))]
            for label in pd.GREEDY if dom != "taxi" else ():
                text += [f"- {label}, run {n + 1} ({name}): " + ", ".join(f"`{f}`" for f in fs)
                         for n, name, fs in d2l(dom, op, label)]
            text.append("")
    Path(sys.argv[1]).write_text("\n".join([*text, "# Code of Ours", "", *code]))


if __name__ == "__main__":
    main()
