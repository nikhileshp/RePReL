"""Every DBN of every stored run, stage by stage, as one self-contained HTML viewer.

Run from the repository root: ``uv run python results/dynabs/start_cost/dbn_graphs/make_graphs.py``.
Writes ``index.html`` next to this file (open it in a browser; no network needed).

Stages of one operator in one run (same split as ``../edgecount.py``):
  Initial                 round 0 ``trained_on`` (the start DBN)
  Iteration r: switch     candidates[r-1][best].before, only when best differs from the DBN
                          trained on (LLM candidates; ours and add-only)
  Iteration r             candidates[r-1][best].after (refinement of round r-1)
  Final                   record["final"] (equals the last iteration; checked)
Edges are drawn parent (time t, left) -> child (time t+1, right) and coloured relative to the
previous stage: added by refinement, appeared by switch, entered scope, unchanged in scope, out
of scope; removed, disappeared by switch and left-scope edges are drawn as dashed ghosts.
"""

from __future__ import annotations

import functools
import glob
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("edgecount", HERE.parent / "edgecount.py")
assert _spec and _spec.loader
ec = importlib.util.module_from_spec(_spec)
sys.modules["edgecount"] = ec
_spec.loader.exec_module(ec)

TARGETS = ("reward", "terminated")
RANDOM_OFFICE = ROOT / "results/dynabs/office_random"


def scope_children(parents: dict[str, list[str]]) -> list[str]:
    return sorted({c for _, c, _ in ec.in_scope("x", parents)} | set(TARGETS))


def diff(a: dict[str, list[str]] | None, b: dict[str, list[str]], kind: str) -> dict[str, Any]:
    """Classified in-scope changes a -> b, as lists of [child, parent]."""
    out: dict[str, list[list[str]]] = {k: [] for k in
                                       ("added", "entered", "removed", "left", "sw_in", "sw_out")}
    if a is None:
        return out
    ia, ib = ec.in_scope("x", a), ec.in_scope("x", b)
    ea, eb = ec.all_edges("x", a), ec.all_edges("x", b)
    for _, c, p in sorted(ib - ia):
        new = "added" if kind != "switch" else "sw_in"
        out["entered" if ("x", c, p) in ea else new].append([c, p])
    for _, c, p in sorted(ia - ib):
        gone = "removed" if kind != "switch" else "sw_out"
        out["left" if ("x", c, p) in eb else gone].append([c, p])
    # Out-of-scope edges that changed in the graph (shown, not counted in the table).
    out["oos_new"] = [[c, p] for _, c, p in sorted((eb - ea) - ib)]
    out["oos_gone"] = [[c, p] for _, c, p in sorted((ea - eb) - ia)]
    return out


def stages(record: dict[str, Any], op: str) -> list[dict[str, Any]]:
    rounds = record["rounds"]
    seq: list[tuple[str, str, dict[str, list[str]], int | None]] = [
        ("Initial", "start", rounds[0]["trained_on"][op]["parents"], None)]
    for i, rd in enumerate(rounds):
        if not rd.get("candidates", {}).get(op):  # --refine off: trained once, never refined
            continue
        cands = {c["index"]: c for c in rd["candidates"][op]}
        b = rd["best"][op]
        best = cands[b]
        if best["before"] != rd["trained_on"][op]:
            seq.append((f"Iteration {i + 1}: switch to candidate {b}", "switch",
                        best["before"]["parents"], b))
        seq.append((f"Iteration {i + 1}", "refine", best["after"]["parents"], b))
    final = record["final"][op]["dbn"]["parents"]
    same = final == seq[-1][2]
    seq.append(("Final" + ("" if same else " (DIFFERS from last iteration)"), "final", final, None))
    out = []
    prev: dict[str, list[str]] | None = None
    for label, kind, parents, cand in seq:
        out.append({"label": label, "kind": kind, "cand": cand,
                    "parents": {c: sorted(ps) for c, ps in parents.items()},
                    "scope": scope_children(parents),
                    "diff": diff(prev, parents, kind)})
        prev = parents
    return out


EXP1 = ROOT / "results/dynabs/exp1"
MAIN = "main"
# Experiments with other steps per round (N): (id, label, folder, conditions).
OTHER_N: list[tuple[str, str, Path, tuple[str, ...]]] = []
for _n in (2000, 5000, 10000, 25000, 100000):
    OTHER_N.append((f"sweep-{_n}", f"N sweep, N={_n:,} (fresh learner, stop at first quiet round)",
                    EXP1 / f"sweep/steps_{_n}", ("1g", "1b")))
for _n in (10000, 25000):
    for _id, _what, _sub, _conds in (
        ("patience3", "fresh learner, patience 3", "patience3", ("1g", "1b")),
        ("1c", "LLM tie-break (1c)", "1c", ("1c",)),
        ("rewardparent", "reward-parent prompt", "rewardparent", ("1b",)),
        ("round0-largest", "round 0: largest kept set", "round0_largest", ("1b",)),
    ):
        OTHER_N.append((f"{_id}-{_n}", f"N={_n:,}: {_what}",
                        EXP1 / f"followups/{_sub}/steps_{_n}", _conds))


CONFLICTS = ROOT / "results/dynabs/fullstate_replay/conflicts"


def attach_conflicts(f: str, r: dict[str, Any], ops: dict[str, list[dict[str, Any]]]) -> None:
    """Conflicts left at each stage (scripts/dynabs_fullstate_conflicts.py), if computed."""
    if r.get("replay"):
        path = CONFLICTS / r["mode"] / r["folder"] / f"{r['run']}.json"
    else:
        folder = Path(f).resolve().parent.parent.relative_to(ROOT / "results/dynabs")
        path = CONFLICTS / "on" / folder / f"{Path(f).stem}.json"
    if not path.exists():
        return
    found = json.load(open(path))["stages"]
    for op, st in ops.items():
        conf = found.get(op, [])
        if len(conf) != len(st):  # stages do not line up: show nothing rather than wrong numbers
            continue
        for x, c in zip(st, conf, strict=True):
            x["conf"] = {"g": c["groups"], "pair": c["pair"], "scope": c["scope"]}


@functools.cache
def node_sets(domain: str, passengers: int, condition: str) -> dict[str, Any]:
    from dynabs_exp1 import problem_of

    return problem_of(domain, passengers, condition).node_sets()


def phi_of(nodes: Any, parents: dict[str, list[str]]) -> list[str]:
    """phi(s) of a stage: the variables the learner keeps under this DBN (``DBN.kept``, the
    closure from reward and termination, as ``reprel/dynabs/unroll.py``); the DBN is built on
    the whole node set, else the restricted one (as ``dynabs_epsilon_replay.rebuild``)."""
    from reprel.abstraction.dbn import make_dbn
    from reprel.dynabs.model import restrict

    found = {t: ps for t, ps in parents.items() if ps}
    for over in (nodes, restrict(nodes)):
        try:
            return sorted(make_dbn(over, found).kept())
        except (KeyError, ValueError):
            continue
    raise ValueError("cannot build the stage's DBN")


def run_entry(f: str, exp: str, setting: str, cond: str) -> dict[str, Any]:
    """One run: its stages per operator (each with phi(s)) and its edge counts."""
    r = json.load(open(f))
    counts = ec.one(f, [])
    nodes = node_sets(r["domain"], r.get("passengers") or 1, r["condition"])
    ops = {}
    for op in r["final"]:
        st = stages(r, op)
        for x in st:
            x["phi"] = counts["phi"][op] if x["kind"] == "final" else None
            x["phi_s"] = phi_of(nodes[op], x["parents"])
        if "kept" in r["final"][op]:
            assert set(st[-1]["phi_s"]) == set(r["final"][op]["kept"]), (f, op)
        ops[op] = st
    attach_conflicts(f, r, ops)
    return {"exp": exp, "setting": setting, "cond": cond, "seed": r["seed"],
            "n": r["settings"]["steps_per_round"], "rounds": len(r["rounds"]),
            "file": str(Path(f).relative_to(ROOT)),
            "counts": {k: counts[k] for k in ec.COLS}, "ops": ops}


def main() -> int:
    runs = []
    for s in ec.SETTINGS:
        for c in ("1g", "1g+action", "1d", "1b", "1p"):
            for f in sorted(glob.glob(str(ec.SOURCES[c] / f"runs/{c}_{s}_*.json"))):
                runs.append(run_entry(f, MAIN, s, c))
    # Office with random item locations (results/dynabs/office_random): empty, empty with
    # action edges, ours.
    for c in ("1g", "1g+action", "1d"):
        for f in sorted(glob.glob(str(RANDOM_OFFICE / f"runs/{c}_office_*.json"))):
            assert json.load(open(f))["domain_config"]["random_items"], f
            runs.append(run_entry(f, MAIN, "office_random", c))
    exps = {MAIN: "Table 2 protocol: N=100,000, offline warm start"}
    for exp, label, folder, conds in OTHER_N:
        exps[exp] = label
        for s in ("taxi_p2", "taxi_p3", "grabber"):
            for c in conds:
                for f in sorted(glob.glob(str(folder / f"runs/{c}_{s}_*.json"))):
                    runs.append(run_entry(f, exp, s, c))
    # Replays with full_state off on the stored logs of the current-protocol runs
    # (scripts/dynabs_fullstate_replay.py): DBNs only, no training.
    replay = ROOT / "results/dynabs/fullstate_replay/off"
    if replay.is_dir():
        exps["fullstate-off"] = ("REPLAY, full_state off: refinement re-run on the stored logs of "
                                 "the Table 2 protocol runs (no training)")
        for f in sorted(glob.glob(str(replay / "**/*.json"), recursive=True)):
            r = json.load(open(f))
            random = (r.get("domain_config") or {}).get("random_items")
            s = "office_random" if random else (f"taxi_p{r['passengers']}" if r["domain"] == "taxi"
                                                else r["domain"])
            runs.append(run_entry(f, "fullstate-off", s, r["condition"]))
    # The full_state on/off comparison at N = 10K-100K (scripts/dynabs_fullstate_n.py); the
    # 100K "on" cells are the stored Table 2 runs, listed again here under their N and mode.
    sys.path.insert(0, str(ROOT / "scripts"))
    from dynabs_fullstate_n import NS, SETTINGS, STARTS, file_name, folder

    exps["fsn"] = "full_state on vs off, and per-step replay k = 64, N = 10K-100K"
    for mode in ("on", "off"):
        for n in NS:
            for s in SETTINGS:
                for c in STARTS:
                    for seed in range(3000, 3010):
                        f = ROOT / folder(mode, n, s, c) / "runs" / file_name(s, c, seed)
                        if f.exists():
                            runs.append({**run_entry(str(f), "fsn", s, c), "fs": mode})
    # Per-step replay, k = 64 (plan/2026-12-10-online-replay-k.md), listed under the same N as a
    # third mode: "k64" (Ours, LLM and PDDL starts) and "k64 frozen" (PDDL start, --refine off).
    k64 = ROOT / "results/dynabs/online_k64"
    for n in NS:
        for s in SETTINGS:
            for c in ("1d", "1p"):
                for sub, mode in (("", "k64"), ("pddl_frozen/", "k64 frozen")):
                    if mode == "k64 frozen" and c != "1p":
                        continue
                    for seed in range(3000, 3010):
                        f = k64 / f"{sub}steps_{n}" / "runs" / file_name(s, c, seed)
                        if f.exists():
                            runs.append({**run_entry(str(f), "fsn", s, c), "fs": mode})
    # Final abstraction per run and operator (scripts/dynabs_fullstate_n_final.py): phi,
    # groups, rows per group and conflicts left on the run's own final-training rows.
    stats = ROOT / "results/dynabs/fullstate_n/analysis/final_phi.json"
    if stats.exists():
        by_file: dict[tuple[str, str], dict[str, Any]] = {}
        for e in json.load(open(stats)):
            by_file[(str(Path(e["file"])), e["operator"])] = e
        for r in runs:
            for op in r["ops"]:
                e = by_file.get((r["file"], op))
                if e:
                    r.setdefault("final_stats", {})[op] = {
                        k: e[k] for k in ("phi", "rows", "groups", "rows_per_group", "reward",
                                          "ending", "next", "any", "rows_in_conflict")}
    labels = {**ec.LABELS, "office_random": "Office, random items", "grabber": "Grabber"}
    names = {**ec.NAMES, "1c": "LLM tie-break (1c)"}
    html = (HERE / "template.html").read_text()
    data = json.dumps({"runs": runs, "labels": labels, "names": names, "exps": exps},
                      separators=(",", ":"))
    # Local copy with the data inline (opens from disk); site/ copy loads data.json (for hosting).
    (HERE / "index.html").write_text(html.replace("/*DATA*/null", data))
    (HERE / "site").mkdir(exist_ok=True)
    (HERE / "site" / "index.html").write_text(html)
    (HERE / "site" / "data.json").write_text(data)
    print(f"{len(runs)} runs -> {HERE / 'index.html'} and {HERE / 'site'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
