# ruff: noqa: E501
"""LaTeX (TikZ) figures of the DBN at every iteration, with phi(s) below, for the fullstate_n runs.

One standalone figure per setting, start, N and full_state mode
(``results/dynabs/fullstate_n/figs/dbn/<mode>/<setting>/<start>_N<N>.{tex,pdf}``) and one PDF
per setting and mode collecting its 12 figures (3 starts x 4 N), one per page
(``<mode>/<setting>.pdf``). Each figure: one row per operator; left to right, the run's DBN at
every stage (initial, candidate switch, each iteration, final), drawn in two-slice form (time t
left, t+1 right; R and beta at the right), in-scope edges black, out-of-scope edges light grey,
edges added since the previous stage green, removed ones dashed red; under each DBN, phi(s):
the variables the learner keeps (``DBN.kept``), new ones bold, dropped ones struck out.

Representative seed of each (setting, start, N, mode): the lowest seed whose final phi (all
operators) is the most common over the 10 seeds; the figure says how many seeds share it.
Data: the DBN viewer's ``site/data.json`` (built from the stored records by
``results/dynabs/start_cost/dbn_graphs/make_graphs.py``; phi(s) checked there against the stored
final phi).

Usage:
    uv run python scripts/dynabs_fullstate_n_tikz.py
"""

from __future__ import annotations

import collections
import json
import subprocess
from pathlib import Path
from typing import Any

DATA = Path("results/dynabs/start_cost/dbn_graphs/site/data.json")
OUT = Path("results/dynabs/fullstate_n/figs/dbn")
SETTINGS = ("taxi_p2", "taxi_p3", "office", "office_random", "boxworld")
STARTS = ("1g+action", "1d", "1p")
NAMES = {"1g+action": "Empty + action", "1d": "Ours (LLM start)", "1p": "PDDL start"}
LABEL = {"taxi_p2": "Taxi, 2 passengers", "taxi_p3": "Taxi, 3 passengers", "office": "Office World",
         "office_random": "Office World, random items", "boxworld": "Box World"}
NS = (10_000, 25_000, 50_000, 100_000)
TGT = {"reward": "R", "terminated": r"\beta"}


def tex(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_").replace("#", r"\#").replace("&", r"\&") + "}"


def rows_of(stages: list[dict[str, Any]]) -> list[str]:
    names = set()
    for s in stages:
        for c, ps in s["parents"].items():
            names.add(c)
            names.update(ps)
    return sorted(n for n in names if n not in ("action", "reward", "terminated"))


def panel(stage: dict[str, Any], prev: dict[str, Any] | None, rows: list[str], x0: float, idx: str) -> list[str]:
    """One stage: nodes at t (x0) and t+1 (x0+X), action, R, beta; edges; phi(s) below."""
    X, H, out = 3.1, 0.42, []
    y = {n: -i * H for i, n in enumerate(rows)}
    bottom = -len(rows) * H
    scope = set(stage["scope"])
    phi = set(stage["phi_s"])
    out.append(rf"\node[h, anchor=south] at ({x0 + X / 2:.2f},0.35) {{{stage['label']}}};")
    for n in rows:
        style = "v" if n in phi else "off"
        out.append(rf"\node[{style}] ({idx}l{rows.index(n)}) at ({x0:.2f},{y[n]:.2f}) {{{tex(n)}}};")
        if n in stage["parents"]:
            style = "v" if n in scope else "off"
            out.append(rf"\node[{style}] ({idx}r{rows.index(n)}) at ({x0 + X:.2f},{y[n]:.2f}) {{{tex(n)}$'$}};")
    out.append(rf"\node[a] ({idx}a) at ({x0 + X / 2:.2f},{bottom - 0.15:.2f}) {{$a$}};")
    out.append(rf"\node[d, fill=orange!25, draw=orange!80!black] ({idx}R) at ({x0 + X + 1.55:.2f},{-0.5 * H:.2f}) {{$R$}};")
    out.append(rf"\node[d, fill=blue!15, draw=blue!60!black] ({idx}B) at ({x0 + X + 1.55:.2f},{-1.9 * H:.2f}) {{$\beta$}};")

    def node(n: str, side: str) -> str | None:
        if n == "action":
            return f"{idx}a"
        if n in TGT:
            return f"{idx}{'R' if n == 'reward' else 'B'}"
        if n not in rows or (side == "r" and n not in stage["parents"]):
            return None
        return f"{idx}{side}{rows.index(n)}"

    added = {(c, p) for k in ("added", "entered", "sw_in") for c, p in stage["diff"].get(k, [])}
    for c, ps in stage["parents"].items():
        for p in ps:
            a, b = node(p, "l"), node(c, "r")
            if a is None or b is None:
                continue
            style = "eadd" if (c, p) in added else ("e" if c in scope else "eoos")
            out.append(rf"\draw[{style}] ({a}) -- ({b});")
    for k in ("removed", "left", "sw_out"):
        for c, p in stage["diff"].get(k, []):
            a, b = node(p, "l"), node(c, "r")
            if a is not None and b is not None:
                out.append(rf"\draw[egone] ({a}) -- ({b});")
    was = set(prev["phi_s"]) if prev else None
    items = [(r"\textbf{" + tex(v) + "}") if was is not None and v not in was else tex(v) for v in stage["phi_s"]]
    if was is not None:
        items += [r"\sout{" + tex(v) + "}" for v in sorted(was - phi)]
    text = ", ".join(items) if items else r"$\emptyset$"
    out.append(rf"\node[phi, anchor=north west, text width={X + 2.2:.2f}cm] at ({x0 - 1.2:.2f},{bottom - 0.6:.2f}) "
               rf"{{$\phi(s)$ = \{{{text}\}}}};")
    return out


def figure(r: dict[str, Any], same: int) -> str:
    head = [r"\documentclass[border=4pt]{standalone}", r"\usepackage{tikz}", r"\usepackage[normalem]{ulem}",
            r"\usetikzlibrary{arrows.meta,shapes.geometric}", r"\begin{document}", r"\begin{tikzpicture}[",
            r"  v/.style={draw, rounded corners=2pt, minimum height=0.34cm, inner sep=1.5pt, font=\tiny, fill=yellow!12},",
            r"  off/.style={draw=black!30, dashed, rounded corners=2pt, minimum height=0.34cm, inner sep=1.5pt, font=\tiny, text=black!45},",
            r"  a/.style={draw, circle, inner sep=1pt, minimum size=0.4cm, font=\scriptsize},",
            r"  d/.style={draw, diamond, aspect=1, inner sep=0.5pt, minimum size=0.5cm, font=\scriptsize},",
            r"  e/.style={-{Stealth[length=3pt]}, line width=0.45pt},",
            r"  eoos/.style={e, black!20}, eadd/.style={e, green!50!black, line width=0.9pt},",
            r"  egone/.style={e, red!70!black, dashed, line width=0.7pt},",
            r"  h/.style={font=\footnotesize\bfseries}, phi/.style={font=\tiny, align=left, inner sep=1pt},",
            r"  t/.style={font=\small}]"]
    body = [rf"\node[t, anchor=west] at (-1.2,1.3) {{\textbf{{{LABEL[r['setting']]}}} --- {NAMES[r['cond']]}, "
            rf"$N$ = {r['n'] // 1000}K steps per iteration, full\_state {r['fs']}, seed {r['seed']} "
            rf"(final $\phi$ shared by {same}/10 seeds), {r['rounds']} iteration{'s' if r['rounds'] > 1 else ''}}};",
            r"\node[t, anchor=west, font=\scriptsize, text=black!60] at (-1.2,0.95) {in scope: black, kept variable: filled; "
            r"out of scope: grey; green: added since the previous stage; dashed red: removed; "
            r"$\phi(s)$ below each DBN, \textbf{bold}: new, \sout{struck}: dropped};"]
    y0 = 0.0
    for k, (op, stages) in enumerate(r["ops"].items()):
        rows = rows_of(stages)
        body.append(rf"\begin{{scope}}[yshift={y0:.2f}cm]")
        body.append(rf"\node[h, anchor=east, rotate=90] at (-2.0,{-len(rows) * 0.21:.2f}) {{{tex(op)}}};")
        for j, st in enumerate(stages):
            body += panel(st, stages[j - 1] if j else None, rows, j * 7.4, f"o{k}s{j}")
        body.append(r"\end{scope}")
        y0 -= len(rows) * 0.42 + 3.2
    return "\n".join(head + body + [r"\end{tikzpicture}", r"\end{document}", ""])


def main() -> int:
    runs = [r for r in json.loads(DATA.read_text())["runs"] if r["exp"] == "fsn"]
    made = []
    for mode in ("on", "off"):
        for s in SETTINGS:
            folder = OUT / mode / s
            folder.mkdir(parents=True, exist_ok=True)
            pages = []
            for c in STARTS:
                for n in NS:
                    cell = sorted((r for r in runs if (r["fs"], r["setting"], r["cond"], r["n"]) == (mode, s, c, n)),
                                  key=lambda r: r["seed"])  # fmt: skip
                    phi = lambda r: tuple((op, tuple(st[-1]["phi_s"])) for op, st in r["ops"].items())  # noqa: E731
                    common, k = collections.Counter(map(phi, cell)).most_common(1)[0]
                    rep = next(r for r in cell if phi(r) == common)
                    name = f"{c.replace('+', '_')}_N{n // 1000}K"
                    (folder / f"{name}.tex").write_text(figure(rep, k))
                    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                                   cwd=folder, check=True, capture_output=True)  # fmt: skip
                    for ext in ("aux", "log"):
                        (folder / f"{name}.{ext}").unlink(missing_ok=True)
                    pages.append(name)
                    made.append(folder / f"{name}.pdf")
            book = [r"\documentclass{article}", r"\usepackage[margin=0.4in,landscape,a3paper]{geometry}",
                    r"\usepackage{graphicx}", r"\pagestyle{empty}", r"\begin{document}"]
            book += [rf"\begin{{center}}\includegraphics[width=\linewidth,height=0.95\textheight,keepaspectratio]{{{s}/{p}.pdf}}\end{{center}}\newpage"
                     for p in pages]  # fmt: skip
            (OUT / mode / f"{s}.tex").write_text("\n".join(book + [r"\end{document}", ""]))
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{s}.tex"],
                           cwd=OUT / mode, check=True, capture_output=True)  # fmt: skip
            for ext in ("aux", "log"):
                (OUT / mode / f"{s}.{ext}").unlink(missing_ok=True)
    print(f"{len(made)} figures -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
