"""Current-implementation figure (Dec 14): FORGE with the deviation-threshold selection rule
against the baselines, tabular, Taxi (3 passengers, 500k) and Box World (2 boxes, 3M).
Writes results/forge/paper/figures/q3_current.{png,pdf} and prints a results table.
  uv run python reprel/scripts/forge_current.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import forge_results as fr
from forge_results import L, GREEN, RED, BLUE, YELLOW, PURPLE, TEAL

taxi = [
    L("forge", "FORGE", GREEN, ["forge/runs/taxi_forge_tab_s*/curves.json"]),
    L("dfoci", "Expert-written", RED, ["largo/learn/taxi/curves.json"], "reprel_dfoci"),
    L("discard", "Refine+Drop", TEAL, ["largo/baselines/learn_plain_taxi/s*/curves.json"], "largo"),
    L("keep", "Refine only", BLUE, ["largo/learn/taxi/curves.json"], "largo"),
    L("ground", "Grounded", YELLOW, ["largo/baselines/learn_ground_taxi/s*/curves.json"], "grounded"),
    L("none", "No abstraction", PURPLE, ["largo/learn/taxi/curves.json"], "reprel_none"),
]
bw = [
    L("forge", "FORGE", GREEN, ["forge/runs/tab3m_forgedev_s*/curves.json"]),
    L("forge_eps", "FORGE, previous rule (pick_key = Refine+Drop)", GREEN, ["forge/runs/tab3m_forgebfB_s*/curves.json"], style="--"),
    L("dfoci", "Expert-written", RED, ["forge/runs/tab3m_dfoci_s*/curves.json"]),
    L("keep", "Refine only", BLUE, ["forge/runs/tab3m_keep_s*/curves.json", "forge/runs/fulltrim_tab3m_s*/curves.json"]),
    L("ground", "Grounded", YELLOW, ["forge/runs/tab3m_ground_s*/curves.json"]),
    L("none", "No abstraction", PURPLE, ["forge/runs/tab3m_none_s*/curves.json"]),
]
taxi = [x for x in taxi if x.runs]; bw = [x for x in bw if x.runs]
print(fr.plot([("Taxi, tabular, 3 passengers", taxi, "points"),
               ("Box World, tabular, 2 boxes", bw, "points")], "q3_current"))
print(fr.md_table(["abstraction", "seeds", "budget", "final (last 5 evals)", "last eval", "steps to 0.9"],
                  [fr.learn_row(x, "500k") for x in taxi] + [fr.learn_row(x, "3M") for x in bw]))
