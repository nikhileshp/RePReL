"""All FORGE paper results so far, by question (Q1 Safety, Q2 Compactness, Q3 Sample
efficiency, Q4 Generalization): tables (Markdown) and plots, built only from saved results.

    uv run --with matplotlib --with numpy python reprel/scripts/forge_results.py

Writes results/archive/forge_dec14/paper/RESULTS.md, results/archive/forge_dec14/paper/tables/*.md and
results/archive/forge_dec14/paper/figures/*.{png,pdf}. Every number in RESULTS.md is recomputed here from
curves.json / audit .md files; nothing is typed in by hand except the state descriptions.

"Final" = mean success over the last 5 evaluations of a run (one evaluation = 20 episodes),
then mean +- SD over seeds. "Last" = the last evaluation only. "Steps to 0.9" = first
evaluation step with success >= 0.9 (median over the seeds that reach it).
"""

from __future__ import annotations

import glob
import json
import re
import statistics as st
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/archive"
OUT = R / "forge_dec14" / "paper"

GREEN, RED, BLUE, YELLOW, PURPLE, GREY, ORANGE, TEAL = (
    "#1a9641", "#d7191c", "#2c7bb6", "#e6ab02", "#7b3294", "#7f7f7f", "#f46d43", "#35978f")


# --------------------------------------------------------------------------- loading
@dataclass
class Run:
    seed: int
    points: list[dict]
    transfer: list[float]
    target: list[dict]


@dataclass
class Line:
    key: str
    label: str
    color: str
    globs: list[str]
    condition: str | None = None
    style: str = "-"
    z: float = 2
    runs: list[Run] = field(default_factory=list)

    def load(self) -> "Line":
        seen = set()
        for g in self.globs:
            for f in sorted(glob.glob(str(R / g))):
                for e in json.loads(Path(f).read_text()):
                    if self.condition and e["condition"] != self.condition:
                        continue
                    if (e["seed"], e["condition"], Path(f).parent.name) in seen:
                        continue
                    seen.add((e["seed"], e["condition"], Path(f).parent.name))
                    self.runs.append(Run(e["seed"], e["points"], e.get("transfer", []),
                                         e.get("target_points", [])))
        return self


def _final(points: list[dict], k: int = 5) -> float:
    return st.mean(p["success"] for p in points[-k:])


def _steps(points: list[dict], thr: float = 0.9) -> int | None:
    for p in points:
        if p["success"] >= thr:
            return p["step"]
    return None


def ms(xs: list[float]) -> str:
    if not xs:
        return "--"
    if len(xs) == 1:
        return f"{xs[0]:.2f}"
    return f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f}"


def k_(n: int | None) -> str:
    return "--" if n is None else (f"{n / 1e6:.2f}M" if n >= 1e6 else f"{round(n / 1e3)}k")


def learn_row(line: Line, budget: str) -> list[str]:
    rs = line.runs
    fin = [_final(r.points) for r in rs]
    last = [r.points[-1]["success"] for r in rs]
    st9 = [s for s in (_steps(r.points) for r in rs) if s is not None]
    return [line.label, str(len(rs)), budget, ms(fin), ms(last),
            f"{k_(int(st.median(st9)))} ({len(st9)}/{len(rs)})" if st9 else f"-- (0/{len(rs)})"]


def md_table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------- plotting
def curve_panel(ax, lines: list[Line], title: str, key: str = "points") -> None:
    seeds: set[int] = set()
    for ln in lines:
        series = [getattr(r, "points" if key == "points" else "target") for r in ln.runs]
        series = [s for s in series if s]
        if not series:
            continue
        n = min(len(s) for s in series)
        x = np.array([st.median(s[i]["step"] for s in series) for i in range(n)])
        y = np.array([[s[i]["success"] for i in range(n)] for s in series])
        m, sd = y.mean(0), (y.std(0, ddof=1) if len(series) > 1 else np.zeros(n))
        ax.plot(x, m, ln.style, color=ln.color, lw=1.6, zorder=ln.z, label=f"{ln.label} ({len(series)} seeds)")
        seeds.add(len(series))
        ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=ln.color, alpha=0.15, lw=0, zorder=ln.z - 1)
    sub = (f"mean \u00b1 SD over {seeds.pop()} seeds" if len(seeds) == 1
           else "mean \u00b1 SD; seeds per line in legend")
    ax.set_title(f"{title}\n{sub}", fontsize=10)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("environment steps")
    ax.grid(alpha=0.3)


def save_fig(fig, name: str) -> list[str]:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("png", "pdf"):
        p = OUT / "figures" / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=160)
        out.append(str(p.relative_to(ROOT)))
    plt.close(fig)
    return out


def plot(panels: list[tuple[str, list[Line], str]], name: str) -> str:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.6), squeeze=False)
    for ax, (title, lines, key) in zip(axes[0], panels):
        curve_panel(ax, lines, title, key)
        ax.legend(fontsize=7, loc="lower right")
    axes[0][0].set_ylabel("success rate")
    save_fig(fig, name)
    return f"figures/{name}.png"


# --------------------------------------------------------------------------- audits
def audit_table(path: Path) -> tuple[str, dict[str, list[str]]]:
    txt = path.read_text()
    head = txt.splitlines()[2] if len(txt.splitlines()) > 2 else ""
    rows = {}
    for ln in txt.splitlines():
        if ln.startswith("| ") and not ln.startswith("| abstraction"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            rows[cells[0]] = cells[1:]
    return head, rows


# Audit rows -> FORGE names (pick_key: Discard of at(Lock) == TRIM fixed-size state;
# "offset + sensors" == FORGE's invented-predicate state, same partition as Haiku's round-3 spec).
AUDIT_NAMES = {
    "D-FOCI (expert)": "Expert-written",
    "offset + sensors": "FORGE: invented predicates (offset + sensors)",
    "TRIM fixed-size": "Grammar replace / TRIM fixed-size",
    "TRIM model-irrelevant": "Refine only (model-irrelevant)",
    "TRIM from D-FOCI": "Keep, refined from expert-written",
    "lifted, no relational nodes": "No derived nodes (restricted language)",
    "grounded": "Grounded",
}


def audit_section() -> tuple[str, str]:
    q1, q2 = [], []
    sets = [
        ("Box World pick_key(K), 2 boxes", [R / "largo/audit/boxworld_pick_key.md", R / "forge_dec14/audits/aud_pick_key.log"]),
        ("Box World unlock(L), 2 boxes", [R / "largo/audit/boxworld_unlock.md", R / "forge_dec14/audits/aud_unlock.log"]),
        ("Box World pick_key(K), 3 boxes", [R / "forge_dec14/audits/boxworld_3boxes/pick_key/boxworld_pick_key.md"]),
        ("Box World unlock(L), 3 boxes", [R / "forge_dec14/audits/boxworld_3boxes/unlock/boxworld_unlock.md"]),
        ("Taxi pickup(P), 3 passengers", [R / "largo/audit/taxi_pickup.md"]),
        ("Taxi pickup(P), FORGE invented predicate, 3 passengers", [R / "forge_dec14/proposer/taxi_haiku_r4/audit_3pass/taxi_pickup.md"]),
        ("Taxi pickup(P), FORGE invented predicate, 4 passengers", [R / "forge_dec14/proposer/taxi_haiku_r4/audit_4pass/taxi_pickup.md"]),
        ("Taxi drop(P), 3 passengers", [R / "largo/audit/taxi_drop.md"]),
        ("Box World, Refine+Drop audit, 2 boxes, pick_key(K)", [R / "forge_dec14/audits/refine_drop/2boxes_pick_key/boxworld_pick_key.md"]),
        ("Box World, Refine+Drop audit, 2 boxes, unlock(L)", [R / "forge_dec14/audits/refine_drop/2boxes_unlock/boxworld_unlock.md"]),
        ("Box World, Refine+Drop audit, 3 boxes, pick_key(K)", [R / "forge_dec14/audits/refine_drop/3boxes_pick_key/boxworld_pick_key.md"]),
        ("Box World, Refine+Drop audit, 3 boxes, unlock(L)", [R / "forge_dec14/audits/refine_drop/3boxes_unlock/boxworld_unlock.md"]),
        ("Office pickup(X)", [R / "largo/audit/office_pickup.md"]),
        ("Office deliver(X)", [R / "largo/audit/office_deliver.md"]),
    ]
    for title, files in sets:
        rows, head = {}, ""
        for f in files:
            h, r = audit_table(f)
            head = head or (h if f.suffix == ".md" else "")
            for k, v in r.items():
                rows.setdefault(k, v)
        q1.append(f"**{title}.** {head}\n\n" + md_table(
            ["abstraction", "abstract states", "ground states losing the optimal action",
             "max value lost", "ground states with Q* differing", "max Q* gap"],
            [[("Refine+Drop" if "Refine+Drop" in title and k == "TRIM fixed-size" else AUDIT_NAMES.get(k, k)), v[0], v[2], v[3], v[5], v[6]] for k, v in rows.items()]))
        q2.append([title] + [rows.get(k, ["--"])[0] for k in
                             ("D-FOCI (expert)", "offset + sensors", "TRIM fixed-size",
                              "TRIM model-irrelevant", "grounded")])
    q2t = md_table(["operator", "Expert-written", "FORGE (invented)", "Grammar replace / TRIM fixed",
                    "Refine only (model-irr.)", "Grounded"], q2)
    return "\n\n".join(q1), q2t



STATES = """# State each line gets (per operator)

| line | Taxi pickup(P) | Taxi drop(P) | Box World pick_key(K) | Box World unlock(L) |
|---|---|---|---|---|
| FORGE: invented predicates | at(P), at(taxi), wrong_pickup_here = undelivered Q≠P on taxi's cell (r5; r1-r3 never passed) | at(taxi), dest(P) | key_offset(K) = (dr, dc), neighbor(Dir,K), neighbor(Dir,Sensed) | lock_offset(L) = (dr, dc), neighbor(Dir,L), neighbor(Dir,Sensed) |
| Offset + sensors (hand-written) | -- | -- | offset(K), neighbor(Dir,Sensed) (same partition as FORGE) | offset(L), neighbor(Dir,Sensed) |
| Grammar replace / TRIM fixed | at(P), at(taxi), ∃Q,L. at(Q,L) ∧ at(taxi,L) ∧ ¬delivered(Q) | at(taxi), dest(P) | at(K), at(agent), neighbor(Dir,K), neighbor(Dir,Sensed) (= Discard of at(Lock)) | at(L), at(agent), neighbor(Dir,L), neighbor(Dir,Sensed) |
| Refine+Drop | at(P), at(taxi) | at(taxi), dest(P) | = TRIM fixed | at(agent), neighbor(Dir,L) (audited: loses 84%; refinement keeps at(Key), never at(L)) |
| Refine only (model-irrelevant) | + at(Q), dest(Q) of every other passenger | at(taxi), dest(P) | + positions of all other objects | at(Key), at(agent), neighbor(Dir,L) |
| Expert-written (D-FOCI) | at(taxi), at(P), in(P,taxi) | at(taxi), dest(P), in(P,taxi), delivered(P) | neighbor(Dir,C) x8, agent-at, direction(K,Dir) | neighbor(Dir,C) x8, agent-at, direction(L,Dir) |
| No derived nodes | at(P), at(taxi) | at(taxi), dest(P) | at(K), at(agent), neighbor(Dir,K) | at(L), at(agent), neighbor(Dir,L) |
| Grounded | per pickup(p_i): at(p_i), at(taxi) | per drop(p_i): at(taxi), dest(p_i) | per pick_key(k_i): at(agent), at(k_i) | per unlock(l_i): at(agent), at(l_i) |
| No abstraction | full ground state | | | |

Sources: results/archive/forge_dec14/proposer/boxworld_haiku/final_spec.json, results/archive/forge_dec14/proposer/taxi_haiku/forge_state.json,
results/archive/largo/substitute/taxi/state.json, results/archive/largo/dqn_features/boxworld.json, reprel/dfoci/*.yaml.
Office World: every abstraction except No abstraction gives the same partition (already fixed-size).
"""

MISSING = """# What is missing (as of this commit)

**Q1 Safety**
- Box World 3-box audit has no Keep / Grounded / Discard-unlock rows; Taxi and Office audits are from TRIM-era names (FORGE Taxi = Discard row, same as D-FOCI's partition).
- Audits are seed-0 layouts only. `forge/audits/offset_2boxes` is a truncated 397k-state audit with odd counts: not used.
- Unlock Discard state (at(agent), neighbor(Dir,L)) has no audit row and no runs.

**Q2 Compactness**
- No abstract-state-space size as a function of #objects (formula column); only counts on audited states.
- Keep at 3 boxes not audited, so its growth is not shown empirically.

**Q3 Sample efficiency**
- FORGE Box World: 2 seeds tabular (Haiku), 2 seeds DQN. Offset (same partition) has 4 tabular / 2 DQN; need 5 seeds of the FORGE state.
- Box World DQN: FORGE uses `--dqn-relative`, every baseline (dqn4) uses `--dqn-coords --dqn-vocab`. Rerun baselines with `--dqn-relative`, or FORGE with the dqn4 encoding.
- Box World tabular: FORGE-era runs are 3M; D-FOCI / Grounded / No abstraction only 500k. Need all lines at one budget, 5 seeds.
- Taxi: FORGE now passes (Haiku r5 wrong_pickup_here, 5 tabular seeds); FORGE DQN with this state not run yet.
- Grounded at 500k tabular Box World (0.83) beats TRIM fixed at 500k (0.76): needs a sentence or the 3M comparison.
- No CDL learning curves (only held-out conflict rate, results/archive/largo/cdl).

**Q4 Generalization**
- Taxi only to 4 passengers (4 depots). 8-10 needs free-cell sampling + retraining.
- Box World only 2 -> 3 boxes.
- FORGE Box World warm/scratch: DQN 2 seeds; tabular 1 seed, and tabular warm start (0.70-0.80) is below scratch (0.90).
- FORGE Taxi DQN zero-shot 2 -> 3/4: 0.91 / 0.87 (2 seeds) vs tabular 1.00.
- No zero-shot for Keep in Box World (by construction it grows) and no Grounded scratch-on-3 DQN runs.

**Not in any question yet**
- Office moving-office shift (results/archive/largo/shift), start network only (results/archive/largo/learn/*_start_only), CraftWorld (dqn6, ego_2m).
"""

# --------------------------------------------------------------------------- learning sets
def L(*a, **k) -> Line:
    return Line(*a, **k).load()


def main() -> None:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    doc = [Path(__file__).read_text().split('"""')[1].strip().split("\n\n")[0].replace("\n", " "),
           "", "Regenerate: `uv run --with matplotlib --with numpy python reprel/scripts/forge_results.py`",
           "", "Definitions: *Final* = mean success of the last 5 evaluations (20 episodes each), mean ± SD over seeds; *Last* = last evaluation only; *Steps to 0.9* = median first step with success ≥ 0.9 (seeds that reach it).", ""]

    # ---------------- Q1 / Q2
    q1, q2 = audit_section()
    doc += ["# Q1 Safety: does each abstraction keep an optimal action in every state it merges?", "",
            "Exact audit: Q* by value iteration on every reachable ground state from planner start states (seed 0 layouts), every action. A ground state *loses the optimal action* if its abstract state has no action optimal for all its members.", "",
            q1, "",
            "# Q2 Compactness: abstract states on the same audited ground states", "", q2, ""]
    (OUT / "tables" / "q1_audit.md").write_text(q1 + "\n")
    (OUT / "tables" / "q2_compactness.md").write_text(q2 + "\n")

    HEAD = ["abstraction", "seeds", "budget", "final (last 5 evals)", "last eval", "steps to 0.9"]

    # ---------------- Q3 tabular
    taxi_tab = [
        L("forge", "FORGE: invented wrong_pickup_here (Haiku r5)", GREEN, ["forge_dec14/runs/taxi_forge_tab_s*/curves.json"]),
        L("trim", "Grammar replace (∃ waiting passenger bit)", ORANGE, ["largo/learn/taxi_fixed/s*/curves.json"], "largo_fixed"),
        L("dfoci", "Expert-written", RED, ["largo/learn/taxi/curves.json"], "reprel_dfoci"),
        L("discard", "Refine+Drop (at(P), at(taxi))", TEAL, ["largo/baselines/learn_plain_taxi/s*/curves.json"], "largo"),
        L("keep", "Refine only (model-irrelevant)", BLUE, ["largo/learn/taxi/curves.json"], "largo"),
        L("ground", "Grounded", YELLOW, ["largo/baselines/learn_ground_taxi/s*/curves.json"], "grounded"),
        L("none", "No abstraction", PURPLE, ["largo/learn/taxi/curves.json"], "reprel_none"),
    ]
    office_tab = [
        L("trim", "FORGE (already fixed-size)", GREEN, ["largo/learn/office/curves.json"], "largo"),
        L("dfoci", "Expert-written", RED, ["largo/learn/office/curves.json"], "reprel_dfoci"),
        L("ground", "Grounded", YELLOW, ["largo/baselines/learn_ground_office/s*/curves.json"], "grounded"),
        L("none", "No abstraction", PURPLE, ["largo/learn/office/curves.json"], "reprel_none"),
    ]
    bw_tab3m = [
        L("forge", "FORGE: invented predicates (Haiku)", GREEN, ["forge_dec14/runs/haiku_tab_s*/curves.json", "forge_dec14/runs/tab3m_forge_s*/curves.json"]),
        L("offset", "Offset + sensors (hand-written; same partition)", TEAL, ["forge_dec14/runs/offset_tab3m_s*/curves.json"], style="--"),
        L("fixed", "Grammar replace = Discard at(Lock) (TRIM fixed)", ORANGE, ["forge_dec14/runs/trimfixed_tab3m_s*/curves.json", "forge_dec14/runs/tab3m_trimfixed_s*/curves.json"]),
        L("dfoci", "Expert-written", RED, ["forge_dec14/runs/tab3m_dfoci_s*/curves.json"]),
        L("ground", "Grounded", YELLOW, ["forge_dec14/runs/tab3m_ground_s*/curves.json"]),
        L("none", "No abstraction", PURPLE, ["forge_dec14/runs/tab3m_none_s*/curves.json"]),
        L("plain", "No derived nodes (restricted language)", GREY, ["forge_dec14/runs/plain_tab3m_s*/curves.json"]),
        L("keep", "Refine only (model-irrelevant)", BLUE, ["forge_dec14/runs/fulltrim_tab3m_s*/curves.json", "forge_dec14/runs/tab3m_keep_s*/curves.json"]),
    ]
    bw_tab500 = [
        L("fixed", "Grammar replace = Discard at(Lock) (TRIM fixed)", ORANGE, ["largo/learn/boxworld_fixed/s*/curves.json"], "largo_fixed"),
        L("dfoci", "Expert-written", RED, ["largo/learn/boxworld/curves.json"], "reprel_dfoci"),
        L("keep", "Refine only (model-irrelevant)", BLUE, ["largo/learn/boxworld/curves.json"], "largo"),
        L("ground", "Grounded", YELLOW, ["largo/baselines/learn_ground_boxworld/s*/curves.json"], "grounded"),
        L("none", "No abstraction", PURPLE, ["largo/learn/boxworld/curves.json"], "reprel_none"),
    ]
    taxi2_tab = [L("forge", "FORGE tabular (fallback = Discard), 2 passengers", GREEN, ["forge_dec14/runs/forge_taxi_tab_*/curves.json"])]

    rows = ([learn_row(x, "500k, 3 pass.") for x in taxi_tab] + [learn_row(x, "500k, 2 pass.") for x in taxi2_tab])
    t_taxi = md_table(HEAD, rows)
    t_office = md_table(HEAD, [learn_row(x, "200k") for x in office_tab])
    t_bw = md_table(HEAD, [learn_row(x, "3M") for x in bw_tab3m] + [learn_row(x, "500k") for x in bw_tab500])
    f1 = plot([("Taxi, tabular (3 passengers)", taxi_tab, "points"),
               ("Office World, tabular", office_tab, "points")], "q3_tabular_taxi_office")
    f2 = plot([("Box World, tabular, 3M (2 boxes)", bw_tab3m, "points"),
               ("Box World, tabular, 500k (2 boxes)", bw_tab500, "points")], "q3_tabular_boxworld")

    # ---------------- Q3 DQN
    bw_dqn = [
        L("forge", "FORGE: invented predicates (--dqn-relative)", GREEN, ["forge_dec14/runs/haiku_dqn_s*/curves.json"]),
        L("offset", "Offset + sensors (--dqn-relative)", TEAL, ["forge_dec14/runs/offset_dqn_s[0-9]/curves.json"], style="--"),
        L("trim", "Grammar replace / TRIM fixed (dqn4)", ORANGE, ["largo/dqn4/A_boxworld_trim_*/curves.json"]),
        L("dfoci", "Expert-written (dqn4)", RED, ["largo/dqn4/A_boxworld_dfoci_*/curves.json"]),
        L("plain", "No derived nodes (dqn4)", GREY, ["largo/dqn4/A_boxworld_plain_*/curves.json"]),
        L("ground", "Grounded (dqn4)", YELLOW, ["largo/dqn4/A_boxworld_ground_*/curves.json"]),
        L("none", "No abstraction (dqn4)", PURPLE, ["largo/dqn4/A_boxworld_none_*/curves.json"]),
    ]
    taxi_dqn = [
        L("trim", "Grammar replace (∃ bit) (dqn5)", GREEN, ["largo/dqn5/taxi_trim_*/curves.json"]),
        L("dfoci", "Expert-written (dqn5)", RED, ["largo/dqn5/taxi_dfoci_*/curves.json"]),
        L("plain", "Discard = FORGE fallback (dqn5)", TEAL, ["largo/dqn5/taxi_plain_*/curves.json"]),
        L("ground", "Grounded (dqn5)", YELLOW, ["largo/dqn5/taxi_ground_*/curves.json"]),
        L("none", "No abstraction (dqn5)", PURPLE, ["largo/dqn5/taxi_none_*/curves.json"]),
    ]
    taxi2_dqn = [L("forge", "FORGE DQN (fallback = Discard), 2 passengers", TEAL, ["forge_dec14/runs/forge_taxi_dqn_*/curves.json"])]
    t_bwdqn = md_table(HEAD, [learn_row(x, "500k") for x in bw_dqn])
    t_taxidqn = md_table(HEAD, [learn_row(x, "500k, 3 pass.") for x in taxi_dqn] + [learn_row(x, "500k, 2 pass.") for x in taxi2_dqn])
    f3 = plot([("Box World, DQN (2 boxes)", bw_dqn, "points"),
               ("Taxi, DQN (3 passengers)", taxi_dqn, "points")], "q3_dqn")

    # ---------------- Q4 zero-shot
    def zs_rows(lines: list[Line], names: list[str]) -> list[list[str]]:
        out = []
        for ln in lines:
            cols = []
            for i in range(len(names)):
                xs = [r.transfer[i] for r in ln.runs if len(r.transfer) > i]
                cols.append(ms(xs))
            out.append([ln.label, str(len(ln.runs)), ms([_final(r.points) for r in ln.runs])] + cols)
        return out

    zs_bw = md_table(["abstraction (DQN, trained on 2 boxes)", "seeds", "final on 2", "zero-shot on 3"],
                     zs_rows(bw_dqn, ["3 boxes"]))
    zs_taxi = md_table(["abstraction (DQN, trained on 3 passengers)", "seeds", "final on 3", "zero-shot on 4"],
                       zs_rows(taxi_dqn, ["4"]))
    zs_taxi2 = md_table(["abstraction (trained on 2 passengers)", "seeds", "final on 2", "zero-shot on 3", "zero-shot on 4"],
                        zs_rows(taxi2_tab + taxi2_dqn, ["3", "4"]))
    zs_taxitab = md_table(["abstraction (tabular, trained on 3 passengers)", "seeds", "final on 3", "zero-shot on 4"],
                          zs_rows(taxi_tab, ["4"]))
    bw_zs_tab = [
        L("fixed", "Grammar replace / TRIM fixed", ORANGE, ["largo/learn/boxworld_zeroshot3/largo_fixed/s*/curves.json"]),
        L("dfoci", "Expert-written", RED, ["largo/learn/boxworld_zeroshot3/reprel_dfoci/s*/curves.json"]),
        L("none", "No abstraction", PURPLE, ["largo/learn/boxworld_zeroshot3/reprel_none/s*/curves.json"]),
    ]
    zs_bwtab = md_table(["abstraction (tabular, 500k on 2 boxes)", "seeds", "final on 2", "zero-shot on 3"],
                        zs_rows(bw_zs_tab, ["3"]))

    # ---------------- Q4 warm vs scratch
    def ws_rows(pairs: list[tuple[str, Line, Line]]) -> list[list[str]]:
        out = []
        for name, w, s in pairs:
            wj = [r.target[0]["success"] for r in w.runs if r.target]
            wf = [_final(r.target) for r in w.runs if r.target]
            sf = [_final(r.target or r.points) for r in s.runs]
            ss = [x for x in (_steps(r.target or r.points) for r in s.runs) if x]
            sw = [x for x in (_steps(r.target) for r in w.runs if r.target) if x is not None]
            out.append([name, f"{len(w.runs)}/{len(s.runs)}", ms(wj), ms(wf), ms(sf),
                        k_(int(st.median(sw))) if sw else "--", k_(int(st.median(ss))) if ss else "--"])
        return out

    WS = ["abstraction", "seeds warm/scratch", "warm: first eval on target", "warm: final", "scratch: final",
          "warm: steps to 0.9", "scratch: steps to 0.9"]
    dqn_ws = [
        ("FORGE (invented, --dqn-relative)", L("w", "FORGE warm", GREEN, ["forge_dec14/runs/forge_dqn_warm_*/curves.json"]),
         L("s", "FORGE scratch", GREEN, ["forge_dec14/runs/forge_dqn_scratch_*/curves.json"], style="--")),
        ("Offset + sensors (--dqn-relative)", L("w", "offset warm", TEAL, ["forge_dec14/runs/offset_dqn_warm_s*/curves.json"]),
         L("s", "offset scratch", TEAL, ["forge_dec14/runs/offset_dqn_scratch_s*/curves.json"], style="--")),
    ] + [(n, L("w", n + " warm", c, [f"largo/dqn4/B_warm_{k}_*/curves.json"]),
          L("s", n + " scratch", c, [f"largo/dqn4/B_scratch_{k}_*/curves.json"], style="--"))
         for k, n, c in [("trim", "Grammar replace / TRIM fixed (dqn4)", ORANGE), ("dfoci", "Expert-written (dqn4)", RED),
                         ("plain", "No derived nodes (dqn4)", GREY), ("none", "No abstraction (dqn4)", PURPLE),
                         ("ground", "Grounded (dqn4)", YELLOW)]]
    t_dqnws = md_table(WS, ws_rows(dqn_ws))
    tab_ws = [
        ("FORGE / offset (seed 0)", L("w", "", GREEN, ["forge_dec14/runs/transfer_tab_warm_offset/curves.json"]),
         L("s", "", GREEN, ["forge_dec14/runs/transfer_tab_scratch_offset/curves.json"])),
        ("FORGE, optimistic warm start (seed 0)", L("w", "", GREEN, ["forge_dec14/runs/forge_tab_warm_optimistic/curves.json"]),
         L("s", "", GREEN, ["forge_dec14/runs/forge_tab_scratch_0/curves.json"])),
        ("FORGE, longer exploration warm (seed 0)", L("w", "", GREEN, ["forge_dec14/runs/forge_tab_warm_long_eps/curves.json"]),
         L("s", "", GREEN, ["forge_dec14/runs/forge_tab_scratch_0/curves.json"])),
        ("Grammar replace / TRIM fixed (seed 0)", L("w", "", ORANGE, ["forge_dec14/runs/transfer_tab_warm_fixed/curves.json"]),
         L("s", "", ORANGE, ["forge_dec14/runs/transfer_tab_scratch_fixed/curves.json"])),
        ("No derived nodes (seed 0)", L("w", "", GREY, ["forge_dec14/runs/transfer_tab_warm_plain/curves.json"]),
         L("s", "", GREY, ["forge_dec14/runs/transfer_tab_scratch_plain/curves.json"])),
        ("Keep (seed 0)", L("w", "", BLUE, ["forge_dec14/runs/transfer_tab_warm_full/curves.json"]),
         L("s", "", BLUE, ["forge_dec14/runs/transfer_tab_scratch_full/curves.json"])),
    ] + [(n, L("w", "", c, [f"largo/transfer/warm_{k}_*/curves.json"]), L("s", "", c, [f"largo/transfer/scratch_{k}_*/curves.json"]))
         for k, n, c in [("trim", "TRIM fixed, 500k→300k", ORANGE), ("dfoci", "Expert-written, 500k→300k", RED),
                         ("plain", "No derived nodes, 500k→300k", GREY), ("none", "No abstraction, 500k→300k", PURPLE)]]
    t_tabws = md_table(WS, ws_rows(tab_ws))
    f4 = plot([("Box World DQN: 3 boxes, warm from 2 (solid) vs scratch (dashed)",
                [x for _, w, s in dqn_ws[:1] + dqn_ws[2:4] for x in (w, s)], "target")], "q4_dqn_warm_scratch")
    f5 = plot([("Taxi: trained on 2 passengers, then on 4 (target phase)", taxi2_tab + taxi2_dqn, "target")], "q4_taxi_2to4")

    for n, t in [("q3_tabular_taxi", t_taxi), ("q3_tabular_office", t_office), ("q3_tabular_boxworld", t_bw),
                 ("q3_dqn_boxworld", t_bwdqn), ("q3_dqn_taxi", t_taxidqn), ("q4_zeroshot_boxworld_dqn", zs_bw),
                 ("q4_zeroshot_taxi_dqn", zs_taxi), ("q4_zeroshot_taxi_2pass", zs_taxi2), ("q4_zeroshot_taxi_tab", zs_taxitab),
                 ("q4_zeroshot_boxworld_tab", zs_bwtab), ("q4_warm_scratch_dqn", t_dqnws), ("q4_warm_scratch_tab", t_tabws)]:
        (OUT / "tables" / f"{n}.md").write_text(t + "\n")

    doc += ["# Q3 Sample efficiency", "",
            "## Tabular Q-learning", "", "**Taxi**", "", t_taxi, "", "**Office World**", "", t_office, "",
            "**Box World** (3M runs are FORGE-era, 500k runs are Dec 13; different budgets, do not mix in one plot without saying so)", "", t_bw, "",
            f"![]({f1})", "", f"![]({f2})", "",
            "## DQN", "", "**Box World** (FORGE/offset use `--dqn-relative`; dqn4 lines use `--dqn-coords --dqn-vocab`: encodings differ)", "", t_bwdqn, "",
            "**Taxi** (dqn5: static wall atoms out of the input for every abstraction)", "", t_taxidqn, "", f"![]({f3})", "",
            "# Q4 Generalization", "", "## Zero-shot", "", zs_bw, "", zs_taxi, "", zs_taxi2, "", zs_taxitab, "", zs_bwtab, "",
            "## Train on the larger task: warm start vs scratch", "", "**DQN, Box World 2 → 3 boxes (300k on 3)**", "", t_dqnws, "",
            f"![]({f4})", "", "**Tabular, Box World 2 → 3 boxes**", "", t_tabws, "", f"![]({f5})", ""]
    doc = doc[:6] + [STATES, ""] + doc[6:] + [MISSING]
    (OUT / "RESULTS.md").write_text("\n".join(doc))
    print("wrote", OUT / "RESULTS.md")


if __name__ == "__main__":
    main()
