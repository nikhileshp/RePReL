"""The state variables and action features behind ``plot_final``, as Markdown.

    GRID_SAMPLED=1 BOXWORLD_NEW=1 python -m reprel.scripts.state_variables OUTPUT_FILE
"""

import sys
from pathlib import Path

from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_validate as sv
from reprel.rddl import same_validate_d2l as vd
from reprel.scripts.plot_final import DOMAINS, METHODS, RUNS


def main() -> None:
    text = ["# State variables of the abstractions in the final zero-shot figure", "",
            "Distances go through obstacles. Ours: the candidate that each LLM run ends with, "
            "picked on the validation maps. D2L: its selected features.", ""]
    code: list[str] = []
    for dom, (title, _) in DOMAINS.items():
        text += [f"## {title}", ""]
        ids = METHODS["Ours"][2](dom)[1]
        for i, op in enumerate(vd.ops(dom)):
            text += [f"### `{op}`", ""]
            for n in range(5):
                if f"feedback_{n}" not in ids:
                    continue
                cid = ids[f"feedback_{n}"].split(":")[1].split(",")[i]
                cand = next(h["cand"] for h in nf.history("feedback", dom, op, n)
                            if sv.cid(h) == cid)
                names = [", ".join(f"`{f['name']}`" for f in cand[k]) for k in ("phi", "psi")]
                text.append(f"- Ours, run {n + 1}: {names[0]}; for actions {names[1]}")
                code += [f"## {title}, `{op}`, run {n + 1}", "", *(
                    f"```python\n# {f['name']}\n{f['code']}\n```\n"
                    for f in (*cand["phi"], *cand["psi"]))]
            for label in list(METHODS)[1:]:
                res, got, _ = METHODS[label][2](dom)
                if not res:
                    continue
                name = got["pick"].split(",")[i]
                if label == "D2L (greedy)":
                    fs = vd.candidates(dom)[op][name]["features"]
                else:
                    folder = ("d2l_greedy_slack2_tol" if "greedy" in label else "d2l_slack2"
                              if dom == "office" else "d2l_slack2_k7")
                    fs = sv.read(sv.HOME / folder / "through" / f"{dom}_{op}.json")[
                        name.removesuffix("+q")]["features"]
                text.append(f"- {label} ({name}): " + ", ".join(f"`{f}`" for f in fs))
                for r in [x for x in got if x != "pick"]:
                    m, n = r.split("_run")
                    name = sv.read(RUNS / f"picks_{dom}.json")[r][op]
                    fs = sv.read(RUNS / "select" / f"{dom}_{op}_run{n}.json")[m][name]["features"]
                    text.append(f"- {label}, new run {n} ({name}): "
                                + ", ".join(f"`{f}`" for f in fs))
            text.append("")
    Path(sys.argv[1]).write_text("\n".join([*text, "# Code of Ours", "", *code]))


if __name__ == "__main__":
    main()
