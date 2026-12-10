# ruff: noqa: E501
"""Final DBNs of the full_state on/off runs across iteration sizes N (read only, stored runs).

For every setting, start and N (10K-100K) of ``scripts/dynabs_fullstate_n.py`` (the 100K
``on`` cells are the stored Table 2 runs), per mode, median [min-max] over the 10 seeds:

- refinement effort: iterations; in-scope edges added, removed and changed by candidate
  switches, summed over iterations (``iterations.csv`` of ``dynabs_fullstate_n_updates.py``);
  stop reason;
- final DBN: in-scope edges (no action edges; ``dynabs_fullstate_compare.scope_edges``, summed
  over operators); final phi per operator (most common, with its seed count);
- correctness: against the answer key (Taxi: ``keys/taxi_p1.json``, the same lifted parents as
  2p and 3p; Office and random Office: ``keys/office.json``), every edge of the final DBN
  except action edges: key edges missing, and edges the key does not need; D-FOCI recall
  (``dynabs_dfoci_recall``: by name, with R_o and beta; recovered / D-FOCI edges over both
  operators);
- agreement across N: per seed and start, is the final phi at 10K, 25K and 50K the one at
  100K (per operator); where not, the variables that differ and whether that run reached 0.9;
- agreement across starts: per N and seed, is the final phi the same for the three starts;
- link to success (Taxi, Empty + action and LLM starts, N = 10K): per seed, reached 0.9 or
  not, key edges missing, open ties of the chosen candidate at the last iteration (both
  operators), stop reason.

Usage (after ``dynabs_fullstate_n_updates.py``):
    PYTHONPATH=scripts uv run python scripts/dynabs_fullstate_n_dbn.py

Writes ``results/dynabs/fullstate_n/analysis/dbn_by_n.md`` and ``dbn_by_n_missing.{png,pdf}``.
"""

from __future__ import annotations

import collections
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dynabs_dfoci_recall import OPS, canon, dfoci_edges, score  # noqa: E402
from dynabs_fullstate_compare import scope_edges  # noqa: E402
from dynabs_fullstate_n import NAMES, NS, OUT, SETTINGS, STARTS, file_name, folder  # noqa: E402

KEYS = {"taxi": "taxi_p1", "office": "office"}
DOMAIN = {"taxi_p2": "taxi", "taxi_p3": "taxi", "office": "office", "office_random": "office", "boxworld": "boxworld"}
LABEL = {"taxi_p2": "Taxi 2p", "taxi_p3": "Taxi 3p", "office": "Office", "office_random": "Office, random items",
         "boxworld": "Box World"}
STOP = {"round_limit": "iteration_limit"}  # the record's value, named as in the text
COLOUR = {"1g+action": "#257de0", "1d": "#f47230", "1p": "#00b894"}


def key_edges(domain: str, op: str) -> set[tuple[str, str]] | None:
    if domain not in KEYS:
        return None
    parents = json.loads(Path(f"results/dynabs/exp1/keys/{KEYS[domain]}.json").read_text())["operators"][op]["true_parents"]
    out = set()
    for target, ps in parents.items():
        name = {"reward": "reward", "done": "terminated"}.get(target, target.removeprefix("next:"))
        out |= {(p, name) for p in ps if p != "action"}
    return out


def one(mode: str, n: int, setting: str, start: str, seed: int) -> dict[str, Any] | None:
    path = folder(mode, n, setting, start) / "runs" / file_name(setting, start, seed)
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    domain = DOMAIN[setting]
    out: dict[str, Any] = {"mode": mode, "N": n, "setting": setting, "start": start, "seed": seed,
                           "stop": STOP.get(r.get("stop"), r.get("stop")), "phi": {}, "edges_in_scope": 0, "key_missing": None,
                           "key_not_needed": None, "dfoci_found": 0, "dfoci_total": 0, "open_ties": 0}  # fmt: skip
    km = kn = 0
    last = r["rounds"][-1]
    for op, fin in r["final"].items():
        parents = fin["dbn"]["parents"]
        out["phi"][op] = tuple(sorted(fin["kept"]))
        out["edges_in_scope"] += len(scope_edges(parents))
        key = key_edges(domain, op)
        if key is not None:
            mine = {(p, t) for t, ps in parents.items() for p in ps if p != "action"}
            km += len(key - mine)
            kn += len(mine - key)
        ref = set(dfoci_edges(domain, op))
        s = score(ref, {(canon(p), canon(t)) for t, ps in parents.items() for p in ps}, OPS[domain][op][0], with_rb=True)
        out["dfoci_found"] += s["n_recovered"]
        out["dfoci_total"] += s["n_dfoci"]
        best = {c["index"]: c for c in last["candidates"][op]}[last["best"][op]]
        out["open_ties"] += len(best.get("open_ties", []))
    if KEYS.get(domain):
        out["key_missing"], out["key_not_needed"] = km, kn
    out["dfoci_recall"] = out["dfoci_found"] / out["dfoci_total"]
    return out


def med(vals: list[float], digits: int = 0) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    f = lambda v: f"{v:.{digits}f}"  # noqa: E731
    return f"{f(statistics.median(vals))} [{f(min(vals))}–{f(max(vals))}]"


def main() -> int:
    runs = [x for m in ("on", "off") for n in NS for s in SETTINGS for c in STARTS for seed in range(3000, 3010)
            if (x := one(m, n, s, c, seed)) is not None]
    upd = {(r["mode"], int(r["N"]), r["setting"], r["start"], int(r["seed"])): r
           for r in csv.DictReader(open(OUT / "updates.csv")) if r["kind"] == "loop"}  # fmt: skip
    its: dict[tuple, list[dict]] = collections.defaultdict(list)
    for x in csv.DictReader(open(OUT / "iterations.csv")):
        its[(x["mode"], int(x["N"]), x["setting"], x["start"], int(x["seed"]))].append(x)
    for r in runs:
        k = (r["mode"], r["N"], r["setting"], r["start"], r["seed"])
        u = upd[k]
        r["iterations"] = int(u["iterations"])
        r["reached"] = u["steps_09"] != ""
        r["steps_09"] = float(u["steps_09"]) if u["steps_09"] else None
        for f in ("added", "removed", "switch"):
            r[f] = sum(int(x[f]) for x in its[k])
    by = {(r["mode"], r["N"], r["setting"], r["start"], r["seed"]): r for r in runs}
    L = ["# Final DBNs across iteration sizes N, full_state on and off", "",
         "Script: `scripts/dynabs_fullstate_n_dbn.py` (its docstring defines every count). Median [min–max] over 10 seeds. "
         "One iteration = one batch of N environment steps followed by one refinement. The 100K `on` cells are the stored "
         "Table 2 runs. Answer key: Taxi and Office only; every edge of the final DBN except action edges.", ""]
    for mode in ("on", "off"):
        L += tables(mode, runs, by)
    (OUT / "dbn_by_n.md").write_text("\n".join(L) + "\n")
    figure([r for r in runs if r["mode"] == "on"])
    print(f"{len(runs)} runs -> {OUT / 'dbn_by_n.md'}")
    return 0


def tables(mode: str, runs: list[dict], by: dict) -> list[str]:
    rs_m = [r for r in runs if r["mode"] == mode]
    L = [f"## full_state {mode}", "", f"### Refinement effort, final DBN and correctness (full_state {mode})", "",
         "| setting | start | N | iterations | added | removed | changed by switch | stop | in-scope edges | key missing | key not needed | D-FOCI recall |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    cell = lambda s, c, n: [r for r in rs_m if (r["setting"], r["start"], r["N"]) == (s, c, n)]  # noqa: E731
    for s in SETTINGS:
        for c in STARTS:
            for n in NS:
                rs = cell(s, c, n)
                stops = collections.Counter(r["stop"] for r in rs)
                L.append(f"| {LABEL[s]} | {NAMES[c]} | {n // 1000}K | {med([r['iterations'] for r in rs])} | {med([r['added'] for r in rs])} | "
                         f"{med([r['removed'] for r in rs])} | {med([r['switch'] for r in rs])} | {', '.join(f'{k} {v}' for k, v in stops.most_common())} | "
                         f"{med([r['edges_in_scope'] for r in rs])} | {med([r['key_missing'] for r in rs])} | {med([r['key_not_needed'] for r in rs])} | "
                         f"{med([r['dfoci_recall'] for r in rs], 2)} |")
    L += ["", f"### Final φ per operator, most common over the 10 seeds (full_state {mode})", "",
          "| setting | start | N | operator | most common final φ | seeds | distinct φ |", "|---|---|---|---|---|---|---|"]
    for s in SETTINGS:
        ops = list(cell(s, STARTS[0], NS[0])[0]["phi"])
        for c in STARTS:
            for n in NS:
                for op in ops:
                    cnt = collections.Counter(r["phi"][op] for r in cell(s, c, n))
                    phi, k = cnt.most_common(1)[0]
                    L.append(f"| {LABEL[s]} | {NAMES[c]} | {n // 1000}K | {op} | {{{', '.join(phi)}}} | {k}/10 | {len(cnt)} |")
    L += ["", f"### Agreement across N: final φ at N equal to the one at 100K, same seed and start (full_state {mode})", "",
          "| setting | start | operator | 10K | 25K | 50K |", "|---|---|---|---|---|---|"]
    diffs = []
    for s in SETTINGS:
        ops = list(cell(s, STARTS[0], NS[0])[0]["phi"])
        for c in STARTS:
            for op in ops:
                cols = []
                for n in NS[:-1]:
                    same = 0
                    for seed in range(3000, 3010):
                        a, b = by[(mode, n, s, c, seed)], by[(mode, 100_000, s, c, seed)]
                        if a["phi"][op] == b["phi"][op]:
                            same += 1
                        else:
                            only_n = sorted(set(a["phi"][op]) - set(b["phi"][op]))
                            only_100 = sorted(set(b["phi"][op]) - set(a["phi"][op]))
                            diffs.append(f"| {LABEL[s]} | {NAMES[c]} | {op} | {seed} | {n // 1000}K | {', '.join(only_n) or '—'} | "
                                         f"{', '.join(only_100) or '—'} | {'yes' if a['reached'] else 'no'} | {'yes' if b['reached'] else 'no'} |")
                    cols.append(f"{same}/10")
                L.append(f"| {LABEL[s]} | {NAMES[c]} | {op} | {' | '.join(cols)} |")
    L += ["", f"Seeds whose final φ at N differs from 100K (full_state {mode}): variables only at N, only at 100K, and whether each run reached 0.9.", "",
          "| setting | start | operator | seed | N | only at N | only at 100K | reached 0.9 at N | reached 0.9 at 100K |",
          "|---|---|---|---|---|---|---|---|---|", *diffs]
    L += ["", f"### Agreement across starts: seeds where the three starts end with the same final φ (full_state {mode})", "",
          "| setting | operator | 10K | 25K | 50K | 100K |", "|---|---|---|---|---|---|"]
    for s in SETTINGS:
        for op in list(cell(s, STARTS[0], NS[0])[0]["phi"]):
            cols = [f"{sum(len({by[(mode, n, s, c, seed)]['phi'][op] for c in STARTS}) == 1 for seed in range(3000, 3010))}/10" for n in NS]
            L.append(f"| {LABEL[s]} | {op} | {' | '.join(cols)} |")
    L += ["", f"### Link to success: Taxi, N = 10K, Empty + action and LLM starts (full_state {mode})", "",
          "Open ties: ties left open by the chosen candidate at the last iteration (both operators).", "",
          "| setting | start | reached 0.9 | seeds | key missing | open ties at the last iteration | iterations | stop |",
          "|---|---|---|---|---|---|---|---|"]
    for s in ("taxi_p2", "taxi_p3"):
        for c in ("1g+action", "1d"):
            rs = cell(s, c, 10_000)
            for reached in (True, False):
                g = [r for r in rs if r["reached"] == reached]
                if not g:
                    L.append(f"| {LABEL[s]} | {NAMES[c]} | {'yes' if reached else 'no'} | — | | | | |")
                    continue
                stops = collections.Counter(r["stop"] for r in g)
                L.append(f"| {LABEL[s]} | {NAMES[c]} | {'yes' if reached else 'no'} | {', '.join(str(r['seed']) for r in g)} | "
                         f"{med([r['key_missing'] for r in g])} | {med([r['open_ties'] for r in g])} | {med([r['iterations'] for r in g])} | "
                         f"{', '.join(f'{k} {v}' for k, v in stops.most_common())} |")
    L += ["", "Per seed:", "", "| setting | start | seed | reached 0.9 | key missing | open ties | iterations | stop |", "|---|---|---|---|---|---|---|---|"]
    for s in ("taxi_p2", "taxi_p3"):
        for c in ("1g+action", "1d"):
            for r in sorted(cell(s, c, 10_000), key=lambda r: (not r["reached"], r["seed"])):
                L.append(f"| {LABEL[s]} | {NAMES[c]} | {r['seed']} | {'yes' if r['reached'] else 'no'} | {r['key_missing']} | {r['open_ties']} | {r['iterations']} | {r['stop']} |")
    return L + [""]


def figure(runs: list[dict]) -> None:
    """Rows: settings; columns: N; per panel, answer-key missing edges per start (dots: seeds, bar: median)."""
    fig, axes = plt.subplots(len(SETTINGS), len(NS), figsize=(11, 11), sharey=True, sharex=True)
    top = max(r["key_missing"] for r in runs if r["key_missing"] is not None)
    for i, s in enumerate(SETTINGS):
        for j, n in enumerate(NS):
            ax = axes[i][j]
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#ececef", linewidth=0.8)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(f"N = {n // 1000}K steps per iteration", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{LABEL[s]}\nkey edges missing", fontsize=9)
            if DOMAIN[s] not in KEYS:
                ax.text(1, top / 2, "no answer key", ha="center", va="center", color="#6e6e73", fontsize=9)
                continue
            for k, c in enumerate(STARTS):
                vals = [r["key_missing"] for r in runs if (r["setting"], r["N"], r["start"]) == (s, n, c)]
                m = statistics.median(vals)
                ax.bar(k, m, width=0.6, color=COLOUR[c], alpha=0.25, edgecolor=COLOUR[c], linewidth=1)
                counts = collections.Counter(vals)
                seen: collections.Counter = collections.Counter()
                for v in vals:  # spread equal values side by side
                    off = (seen[v] - (counts[v] - 1) / 2) * 0.06
                    seen[v] += 1
                    ax.plot(k + off, v, "o", ms=4, color=COLOUR[c], markeredgecolor="white", markeredgewidth=0.6)
    for ax in axes[-1]:
        ax.set_xticks(range(len(STARTS)), [NAMES[c] for c in STARTS], fontsize=8, rotation=20)
    axes[0][0].set_ylim(-0.5, top + 1)
    fig.suptitle("Answer-key edges missing from the final DBN (full_state on): dots = seeds, bar = median", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"dbn_by_n_missing.{ext}", dpi=160)


if __name__ == "__main__":
    raise SystemExit(main())
