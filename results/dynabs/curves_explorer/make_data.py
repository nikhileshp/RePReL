# ruff: noqa: E501
"""Data of the curves explorer: every stored loop run's success curve, and the baselines.

Run from the repository root: ``uv run python results/dynabs/curves_explorer/make_data.py``.
Reads stored records only: ``results/dynabs/**/runs/*.json``; the baselines from
``results/dynabs/exp1/replay_control`` (trained as Ours: 100K segments, each warm-started by
10 offline sweeps, plan R8) and, as the optional "no replay" layer,
``results/dynabs/exp1/matched_budget`` (one learner, no replay).
Writes ``site/data.json`` next to this file; the
page ``site/index.html`` is a copy of ``template.html`` and does the averaging in the
browser, with the rule of ``scripts/dynabs_paper_curves.py`` (mean and standard error on a
grid; a run counts once it has its first evaluation and keeps its last value; a point is
drawn where at least half of the runs have one; each line ends at the median of its runs'
last points).

Per loop run: the evaluations of every round in order, each round after the steps and
trajectories of the rounds before it, and the evaluations of each stored final training
(``domain`` schedule and ``fitted`` schedule) after the last round.
"""

from __future__ import annotations

import csv
import glob
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DYNABS = ROOT / "results/dynabs"
MATCHED = DYNABS / "exp1/matched_budget"  # single learner, no replay
REPLAY = DYNABS / "exp1/replay_control"  # trained as Ours (plan R8)
# Growing-batch training with the segments of Ours (1d, full_state on) at N = 10K-50K (and Box
# World's D-FOCI with agent-at as position at 100K): plan/2026-12-10-replay-control-n.md.
REPLAY_N = DYNABS / "replay_control_n"
# Spread replay: one learner, never rebuilt, replay updates after every online update, at Ours'
# update rate (spread_replay, plan 2026-12-10-boxworld-paper-check.md, Part D) or a fixed k = 64
# (online_k64/spread, plan 2026-12-10-online-replay-k.md).
SPREAD_R = DYNABS / "spread_replay"
ONLINE = DYNABS / "online_k64"
PROMPTS = {"llama3.3-70b": "v1", "llama3.3-70b-rewardparent": "reward-parent", "llama3.3-70b-v2": "v2"}

# Folder (relative to results/dynabs) -> label; folders not listed keep their path.
EXPERIMENTS = {
    "exp1/warm_c": "Table 2 protocol (offline warm start)",
    "pddl_start": "PDDL start (Table 2 protocol)",
    "empty_action": "Empty start + action edges (Table 2 protocol)",
    "office_random": "Office, random items (Table 2 protocol)",
    "exp1": "Exp 1 main runs (fresh learner)",
    "exp1/llm/llama3.3-70b": "Exp 1 LLM runs (fresh learner)",
    "exp1/office": "Exp 1 Office (fresh learner)",
    "exp1/boxworld/coarsest": "Exp 1 Box World, coarsest tie rule (fresh learner)",
    "exp1/boxworld/coarsest_1d": "Exp 1 Box World, coarsest, ours (fresh learner)",
    "fullstate_n/on": "full_state on, N = 10K-50K (Table 2 protocol; 100K: the stored runs)",
    "fullstate_n/off": "full_state off, N = 10K-100K (Table 2 protocol)",
    "online_k64": "Per-step replay k = 64, global exploration schedule",
    "online_k64/pddl_frozen": "PDDL start, refinement off (frozen), per-step replay k = 64",
    "online_pilot/k4/ours": "Pilot: per-step replay k = 4 (Taxi 2p, N = 25K, evaluated every 1K)",
    "online_pilot/k16/ours": "Pilot: per-step replay k = 16 (Taxi 2p, N = 25K, evaluated every 1K)",
    "online_pilot/k64/ours": "Pilot: per-step replay k = 64 (Taxi 2p, N = 25K, evaluated every 1K)",
}
SETTING_LABELS = {"taxi_p1": "Taxi, 1 passenger", "taxi_p2": "Taxi, 2 passengers",
                  "taxi_p3": "Taxi, 3 passengers", "office": "Office World",
                  "office_random": "Office World, random items", "boxworld": "Box World (6x6)",
                  "grabber": "Grabber", "switches": "Switches"}  # fmt: skip
CONDITIONS = {"1d": "Ours / LARGO (1d)", "1b": "Add-only (1b)", "1g": "Empty start (1g)",
              "1g+action": "Empty + action edges", "1p": "PDDL start (1p)",
              "1c": "LLM tie-break (1c)", "1a": "File DBN (1a)",
              "1e": "File DBN minus one edge (1e)",
              "1g+static": "Empty + static (1g+static)"}  # fmt: skip
# Box World's D-FOCI is the RePReL rule (the original code's expert abstraction, agent-at as the
# simulator's sensor reading); the agent-at-as-position variant is no longer shown.
BASELINES = {"none": "No abstraction (full state)", "dfoci": "D-FOCI (expert)",
             "llm": "LLM only (iteration 0 of ours)",
             "none_nr": "No abstraction (full state), no replay",
             "dfoci_nr": "D-FOCI (expert), no replay",
             "llm_nr": "LLM only, no replay",
             "dfoci_sr": "D-FOCI, spread replay (Ours' update rate)",
             "none_sr": "No abstraction (full state), spread replay (Ours' update rate)",
             "dfoci_k64": "D-FOCI, spread replay k = 64",
             "none_k64": "No abstraction (full state), spread replay k = 64"}  # fmt: skip
BASELINES_BY_SETTING = {"boxworld": {"dfoci": "D-FOCI (RePReL)",
                                     "dfoci_nr": "D-FOCI (RePReL), no replay",
                                     "dfoci_sr": "D-FOCI (RePReL), spread replay (Ours' update rate)",
                                     "dfoci_k64": "D-FOCI (RePReL), spread replay k = 64"}}


def points(evaluations: list[dict[str, Any]], steps: float, episodes: float) -> list[list[float]]:
    """[steps, trajectories, success] of each evaluation, after the given offsets."""
    return [[steps + e["steps"], episodes + e["episodes"], e["success"]] for e in evaluations]


def setting_of(record: dict[str, Any], folder: str) -> str:
    """Domain plus passengers; Office with random items is its own setting."""
    name = record["domain"] + (f"_p{record['passengers']}" if record.get("passengers") else "")
    if name == "office" and (record.get("domain_config") or {}).get("random_items"):
        return "office_random"
    return name


def model_of(record: dict[str, Any], folder: str) -> str:
    """The language model behind the run's start ("none" for starts without one)."""
    if record["condition"] in ("1g", "1g+action", "1g+static", "1p"):
        return "none"
    source = record.get("starts_dir") or ""
    if "/llm/" in f"/{folder}/":
        source = folder
    name = source.rstrip("/").split("/")[-1] if source else "file"
    # The prompt version in the name (plan/2026-12-10-online-k64-prompts.md).
    if name == "llama3.3-70b":
        return "llama3.3-70b, LLM start (v1)"
    return name.replace("-rewardparent", ", LLM start (reward-parent)").replace("-v2", ", LLM start (v2)")


def loop_run(path: str) -> dict[str, Any] | None:
    """One loop run's metadata and curves; None for a record without rounds."""
    record = json.loads(Path(path).read_text())
    if "rounds" not in record:
        return None
    folder = str(Path(path).parent.parent.relative_to(DYNABS))
    # One experiment per family of N folders (``.../steps_<N>``); N is its own field.
    folder = re.sub(r"/steps_\d+(_random_office)?$", "", folder)
    settings = record.get("settings", {})
    rounds: list[list[float]] = []
    steps = episodes = 0.0
    for rnd in record["rounds"]:
        rounds += points(rnd["evaluations"], steps, episodes)
        steps += rnd["evaluations"][-1]["steps"]
        episodes += rnd["evaluations"][-1]["episodes"]
    finals: dict[str, list[list[float]]] = {}
    for key in ("final_training_domain_schedule", "final_training"):
        final = record.get(key) or {}
        if isinstance(final.get("evaluations"), list):
            finals.setdefault(final.get("schedule", "domain"), points(final["evaluations"],
                                                                      steps, episodes))
    return {
        "exp": folder, "setting": setting_of(record, folder), "cond": record["condition"],
        "n": settings.get("steps_per_round"), "model": model_of(record, folder),
        "warm": settings.get("warm_start", "none"), "seed": record["seed"],
        "rounds_n": len(record["rounds"]), "rounds": rounds, "finals": finals,
    }  # fmt: skip


def baseline(path: Path, suffix: str = "", n: int = 100_000) -> dict[str, Any]:
    """One baseline run (full state, D-FOCI or LLM only); ``suffix`` "_nr" for no replay; ``n``
    the N of the Ours runs whose segments it follows (100K: the stored 100K segments)."""
    record = json.loads(path.read_text())
    kind, rest = path.stem.split("_", 1)
    setting, seed = rest.rsplit("_", 1)
    if kind == "dfoci" and "agentpos" in str(record.get("spec", "")):
        kind = "dfoci_agentpos"
    if suffix:  # one learner: one Q-update per step
        e9 = next((e["steps"] for e in record["evaluations"] if e["success"] >= 0.9), None)
        c = {"steps_09": e9, "updates_09": e9}
    else:
        c = q_counts(record["segments"])
    return {"kind": kind + suffix, "setting": setting, "seed": int(seed), "n": n,
            "s09": c["steps_09"], "u09": c["updates_09"],
            "curve": points(record["evaluations"], 0.0, 0.0)}  # fmt: skip


def spread(path: Path, suffix: str) -> dict[str, Any]:
    """One spread-replay run (``scripts/dynabs_spread_replay.py``); ``suffix`` "_sr" (Ours' update
    rate) or "_k64". Q-updates to 0.9 from the run's cumulative trace (online, replay)."""
    record = json.loads(path.read_text())
    e9 = next((e["steps"] for e in record["evaluations"] if e["success"] >= 0.9), None)
    u9 = None
    if e9 is not None:
        before = [(o, r) for o, r in record["updates_trace"] if o <= e9]
        o, r = before[-1] if before else (0, 0)
        u9 = o + r + round((e9 - o) * record["rate"])
    return {"kind": record["abstraction"] + suffix, "setting": record["setting"],
            "seed": record["seed"], "n": record["n"], "s09": e9, "u09": u9,
            "curve": points(record["evaluations"], 0.0, 0.0)}  # fmt: skip


def q_counts(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Steps and Q-updates (online plus replay) to the first evaluation with success >= 0.9, as
    ``scripts/dynabs_fullstate_n_updates.py``: before each segment, 10 sweeps over all earlier
    steps; one update per online step."""
    steps = updates = 0
    for seg in segments:
        ws = seg["warm_start"]
        online = ws["recorded_steps_total"] - steps
        replay = ws.get("offline_sweeps", 0) * ws.get("offline_steps", 0)
        for e in seg["evaluations"]:
            if e["success"] >= 0.9:
                return {"steps_09": steps + e["steps"], "updates_09": updates + replay + e["steps"]}
        steps += online
        updates += online + replay
    return {"steps_09": None, "updates_09": None}


FOLLOWUPS = {"patience3": "fresh learner, patience 3",
             "1c": "LLM tie-break, patience 1", "rewardparent": "reward-parent prompt",
             "round0_largest": "iteration 0: largest kept set"}  # fmt: skip


def folder_label(folder: str) -> str:
    """A readable name for the sweep and follow-up folders; others keep their path."""
    if folder == "exp1/sweep":
        return "N sweep (fresh learner, stop at first quiet iteration)"
    for sub, what in FOLLOWUPS.items():
        if folder == f"exp1/followups/{sub}":
            return f"Follow-up: {what}"
    return folder


def fullstate_n() -> list[dict[str, Any]]:
    """The full_state on/off comparison (``scripts/dynabs_fullstate_n.py``): one entry per
    (mode, N, setting, start, seed), the 100K ``on`` cells from the stored Table 2 runs.

    ``pts``: [environment steps, success] of every iteration's evaluations and then the final
    training's (``final_training``, the domain schedule), chained; ``bounds``: the steps at the
    end of each iteration; ``final``: the final training's last success; ``u09``: Q-updates
    (online plus replay) to the first success >= 0.9, from
    ``results/dynabs/fullstate_n/analysis/updates.csv``."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from dynabs_fullstate_n import NS, SETTINGS, STARTS, file_name, folder

    updates = {(r["mode"], int(r["N"]), r["setting"], r["start"], int(r["seed"])):
               (int(r["updates_09"]) if r["updates_09"] else None)
               for r in csv.DictReader((DYNABS / "fullstate_n/analysis/updates.csv").open())
               if r["kind"] == "loop"}  # fmt: skip
    out = online_k64(file_name)
    for mode in ("on", "off"):
        for n in NS:
            for setting in SETTINGS:
                for start in STARTS:
                    for seed in range(3000, 3010):
                        name = file_name(setting, start, seed)
                        path = ROOT / folder(mode, n, setting, start) / "runs" / name
                        if not path.exists():
                            continue
                        record = json.loads(path.read_text())
                        pts, bounds, steps = [], [], 0.0
                        for rnd in record["rounds"]:
                            pts += [[steps + e["steps"], e["success"]] for e in rnd["evaluations"]]
                            steps += rnd["evaluations"][-1]["steps"]
                            bounds.append(steps)
                        final = record["final_training"]["evaluations"]
                        pts += [[steps + e["steps"], e["success"]] for e in final]
                        prompt = Path(record.get("starts_dir") or "").name
                        out.append({"mode": mode, "n": n, "setting": setting, "start": start, "prompt": PROMPTS.get(prompt, ""),
                                    "seed": seed, "pts": pts, "bounds": bounds,
                                    "final": final[-1]["success"],
                                    "u09": updates[(mode, n, setting, start, seed)],
                                    "file": str(path.relative_to(ROOT))})  # fmt: skip
    return out


def online_k64(file_name: Any) -> list[dict[str, Any]]:
    """Ours with per-step replay (k = 64, global schedule) as the by-N view's mode "k64"; the PDDL
    start with refinement off as start "1p_frozen". ``u09``: online plus per-step replay plus
    rebuild updates to the first success >= 0.9 (rebuilds of the learners started by then)."""
    out = []
    for n in (10_000, 25_000, 50_000, 100_000):
        for setting in ("taxi_p2", "taxi_p3", "office", "boxworld"):
            for start, sub in (("1d", ""), ("1p", ""), ("1p_frozen", "pddl_frozen/")):
                for seed in range(3000, 3010):
                    path = ONLINE / f"{sub}steps_{n}" / "runs" / file_name(setting, start[:2], seed)
                    if not path.exists():
                        continue
                    record = json.loads(path.read_text())
                    learners = [*record["rounds"], record["final_training"]]
                    pts, bounds, steps, rebuild, u09 = [], [], 0.0, 0, None
                    for i, lr in enumerate(learners):
                        ws = lr.get("warm_start") or {}
                        rebuild += ws.get("offline_steps", 0) * ws.get("offline_sweeps", 0)
                        for e in lr["evaluations"]:
                            pts.append([steps + e["steps"], e["success"]])
                            if u09 is None and e["success"] >= 0.9:
                                u09 = round((steps + e["steps"]) * 65) + rebuild
                        steps += lr["evaluations"][-1]["steps"]
                        if i < len(learners) - 1:
                            bounds.append(steps)
                    prompt = Path(record.get("starts_dir") or "").name
                    out.append({"mode": "k64", "n": n, "setting": setting, "start": start, "prompt": PROMPTS.get(prompt, ""),
                                "seed": seed, "pts": pts, "bounds": bounds,
                                "final": learners[-1]["evaluations"][-1]["success"], "u09": u09,
                                "file": str(path.relative_to(ROOT))})  # fmt: skip
    return out


def main() -> int:
    runs = []
    for path in sorted(glob.glob(str(DYNABS / "**/runs/*.json"), recursive=True)):
        found = loop_run(path)
        if found is not None:
            runs.append(found)
    baselines = [baseline(p) for p in sorted(REPLAY.glob("*.json"))]
    baselines += [baseline(p, "_nr") for p in sorted(MATCHED.glob("*.json"))]
    for n in (10_000, 25_000, 50_000, 100_000):
        baselines += [baseline(p, "", n) for p in sorted((REPLAY_N / f"steps_{n}").glob("*.json"))]
        baselines += [spread(p, "_sr") for p in sorted((SPREAD_R / f"steps_{n}").glob("*.json"))]
        baselines += [spread(p, "_k64") for p in sorted((ONLINE / "spread" / f"steps_{n}").glob("*.json"))]
    # The agent-at-as-position D-FOCI variant is not shown (user, 2026-12-10).
    baselines = [b for b in baselines if b["kind"] != "dfoci_agentpos"]
    exps = {r["exp"]: EXPERIMENTS.get(r["exp"]) or folder_label(r["exp"]) for r in runs}
    data = {"runs": runs, "baselines": baselines, "exps": exps, "settings": SETTING_LABELS,
            "conds": CONDITIONS, "baseline_names": BASELINES,
            "baseline_names_by_setting": BASELINES_BY_SETTING, "fsn": fullstate_n()}  # fmt: skip
    (HERE / "site").mkdir(exist_ok=True)
    (HERE / "site/data.json").write_text(json.dumps(data, separators=(",", ":")))
    shutil.copy(HERE / "template.html", HERE / "site/index.html")
    print(f"{len(runs)} loop runs, {len(baselines)} baseline runs -> {HERE / 'site'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
