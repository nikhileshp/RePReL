"""Which runs are current and which are old: writes ``results/STATUS.md`` and an ``OLD.md`` into
every old folder. Labels only; no result is changed, moved or deleted.

    python -m reprel.scripts.mark_old
"""

from pathlib import Path

RES = Path("results")
S, F = "studies/", "studies/same_facts/"
SEVEN = ("taxi", "boxworld", "minigrid", "dungeon", "craftworld", "goldminer", "office")
FACTS = ("The methods had other facts (coordinates and a window around the agent; no "
         "distances) and other prompts.")
MAPS = ("Tested on the first set of larger maps (few maps per size). The final test uses new maps, 32 per size in the "
        "grid domains, with one pick rule and one measure.")
FRESH = "`studies/no_feedback/FINAL_TEST.md`"

CURRENT = (
    ("MAIN TABLE: first 4 candidates, no feedback, LESR-style feedback, ours, the LLM writes the policy",
     "`studies/main/TABLE.md`, plan in `studies/main/PLAN.md`",
     "all seven domains, distance `around` (main) next to `through`; candidates that loop from where training plans begin are "
     "removed first, the rule before December 31 is the second table; final"),
    ("Pick rule and measure for every method", "`studies/no_feedback/FINAL_TEST.md`", "fixed December 30"),
    ("Ours, answers of the LLM", "`studies/same_facts/proposals_v2/` (Dungeon World: `proposals_v3/`), folders `around` (main) "
     "and `through`",
     "all seven domains"),
    ("Ours, picks", "`studies/main/`; by the rule before December 31, `through`: `studies/learning_rate/picks/`",
     "all seven domains"),
    ("Ours with 100k to 3M steps, one or three stages", "`studies/sample_efficiency/TEST_TABLE.md`",
     "Gold Miner, CraftWorld; final"),
    ("D2L, and greedy D2L with slack, on the new maps", "`fresh_<domain>.json` in `studies/validation/d2l/`, `d2l_greedy_slack2_tol/through/` and, solver with slack, `d2l_slack2_k7/through/` (Office: `d2l_slack2/through/`)",
     "all seven domains; distance `through`; the longer solver runs on Gold Miner mine and the new Office (`d2l_slack2_k7_long/TABLE.md`) found nothing better"),
    ("First 4 candidates, 12 without and 12 with feedback", "`studies/no_feedback/TABLE.md`", "all seven domains; final"),
    ("Feedback about loops", "`around` (main): `studies/no_loops/TABLE_AROUND.md`; `through`: `studies/no_loops/TABLE.md`",
     "all seven domains; final; in `around` each loop comes with the state that misleads the agent, except in Taxi"),
    ("Feedback that also shows the cause of a loop", "`studies/loop_cause/RESULT.md`", "Dungeon World; final, does not help"),
    ("Rounds 4 to 6", "`studies/no_feedback/ROUNDS.md`", "all seven domains; final, three rounds are enough"),
    ("Only candidates without loops; loops counted from every state, or where training plans begin",
     "`studies/no_loops/STRICT.md`, `PLAN_STARTS.md`", "distance `through`, all seven domains; final"),
    ("Edit the best abstraction", "`studies/edit_best/`", "Box World's unlock, `through`; final, no gain shown by its rule"),
    ("Edit the best abstraction, distance `around`", "`studies/edit_around/TABLE.md`",
     "Gold Miner reach and mine, MiniGrid reach, Dungeon World get_key_in_door; final, worse than our feedback"),
    ("A rule of the domain changes", "`studies/changed_rules/RESULT.md`; `around`: `studies/changed_rules/test_around/`",
     "Dungeon World, MiniGrid, Gold Miner; final"),
    ("GRL by the authors' code, no learning on the final maps, distance `around`",
     "`studies/grl_authors/zero/around/` on branch `claude/project-thread-87dwf6` (bf30faa2; Office in `zero/through`, files with "
     "`_k6_g10`), choice in `CHOICE_around.md`; table in the project files, `grl_authors/grl-zero-shot-around.md`",
     "six domains; Taxi running"),
    ("GRL by the authors' code, no learning on the final maps, distance `through`",
     "`studies/grl_authors/ZERO.md` on branch `claude/project-thread-87dwf6` (22206253)",
     "seven domains, 5 seeds; Taxi without its last 24 maps (ten8, twenty)"),
    ("GRL by the authors' code, learning up to 1M steps on the final maps, distance `around`",
     "`studies/grl_authors/FEW_around.md` on branch `claude/project-thread-pp906q` (b82fc1ef); raw runs in `few/` on "
     "`claude/project-thread-87dwf6` (e52c83d1)",
     "five grid domains, 4 groups of maps per size; missing: Taxi, Box World, and the distance `through`"),
    ("The LLM writes the policy", "`studies/llm_policy/TABLE.md`", "all seven domains; final"),
    ("Adapted LESR", "`studies/lesr/TABLE.md`", "all seven domains; final"),
    ("Original LESR", "`studies/lesr/`", "Gold Miner and CraftWorld, first run only so far; running"),
    ("Safety against reward and the goal-reaching test, 955 candidates",
     "`studies/no_loops/test/feedback/`, `studies/no_feedback/measures/`, `studies/validation/goal_reaching/`",
     "current, except that their Office rows are old"),
    ("Rules and maps of the new Office, harder Taxi maps", "`studies/harder_tests/PLAN.md`, `studies/taxi_fuel/PLAN.md`",
     "current"),
    ("Sampled Q-values", "`<domain>/learned_q/`", "current; in Office only those made after December 30, 23:12 UTC"),
)

# reason, what replaces it, folders
OLD = {
    "Office by the old rules": (
        "Until December 30, 23:12 UTC the agent could walk over plants at no cost, and training and tests used one map.",
        "New rules and maps: `studies/harder_tests/PLAN.md`.",
        ("studies/office_old_rules", "office/abstractions", "office/proposals", "office/runs")),
    "Other facts and prompts (before December 28)": (
        FACTS, "`studies/same_facts/proposals_v2` and `proposals_v3`.",
        tuple(f"{d}/{k}" for d in SEVEN if d != "office" for k in ("abstractions", "proposals", "runs", "summary"))
        + ("dungeon/feedback_test",) + tuple(S + x for x in (
            "selection", "loop_ablation", "locality", "sampled_q", "fallback", "grid", "larger_maps", "refine_prune",
            "training_success", "distances", "logic"))),
    "First prompt of the runs with the same facts": (
        "The prompt had an error: 334 of 1,680 candidates crashed.", "`studies/same_facts/proposals_v2`.",
        (F + "proposals", F + "through/score", F + "around/score")),
    "Dungeon World without the door": (
        "The door's cell was missing from the neighbor facts, so every distance to the door was infinite.",
        "`studies/same_facts/proposals_v3`.",
        (F + "proposals_v2/dungeon", F + "through/d2l_no_door", F + "around/d2l_no_door", F + "through/score_no_door",
         F + "around/score_no_door")),
    "Tests on the first larger maps": (
        MAPS + " This also holds for the first Taxi maps (up to 6x6) and for all runs with distances around obstacles.",
        FRESH + ".",
        (F + "through/score_proposals_v2", F + "around/score_proposals_v2", F + "through/score_proposals_v3",
         F + "around/score_proposals_v3", F + "through/score_final", F + "around/score_final", S + "validation/test",
         S + "validation/goldminer_40", S + "validation/longer", S + "validation/split", S + "validation/loops")),
    "First test of feedback about loops": (
        "Loops were only added to the feedback on optimal actions, in two domains.", "`studies/no_loops`.",
        (S + "loop_feedback",)),
    "Planning domains": (
        "Blocksworld, Hanoi, Logistics and Miconic are not part of the current experiments. " + FACTS,
        "Nothing yet.",
        ("blocksworld", "hanoi", "logistics", "miconic", S + "planning")),
    "Earlier methods": ("Work that the current experiments replaced.", "This page.", ("archive",)),
}
FILES = (  # single files, or runs on other branches
    ("GRL, every other number", "`*/runs/*/grl*`, the GRL rows of `studies/same_facts/RESULT*.md`, and "
     "`studies/grl_authors/` on branches `claude/project-thread-pp906q` and `-87dwf6` before the new choice of settings",
     "First our own version of GRL, then the authors' code with a cost of 250 for a failure and one fixed feature size. It is "
     "retrained with the authors' handling of failures, and settings picked on the validation maps."),
    ("GRL's learning curves of 100,000 steps on the final maps, one group per size", "`few_100k` and its figure (January 1), branches "
     "`claude/project-thread-pp906q` and `-87dwf6`", "Replaced by the curves of 1M steps with 4 groups per size, `FEW_around.md`."),
    ("D2L with slack from the solver, sizes up to 8", "`studies/validation/d2l_slack2/`",
     "The solver finished only 4 of 16 operators in 10 minutes. Replaced by the rerun with sizes up to 7 "
     "and 2 hours (`d2l_slack2_k7`), except in the new Office."),
    ("D2L's tests on the first larger maps", "`test_<domain>.json` in `studies/validation/d2l*/`",
     "First larger maps. D2L's features and picks in these folders are current; its new scores are in `fresh_<domain>.json`."),
    ("Tables of the runs with the same facts", "`studies/same_facts/RESULT.md`, `RESULT_first_prompt.md`, `RESULT_door_missing.md`",
     "First larger maps, another pick rule, old Office, old GRL."),
    ("First table of the pick on validation maps", "`studies/validation/RESULT.md`", "First larger maps, old Office; the picks counted success within twice the fewest steps."),
    ("Learning curves of 50,000 steps on larger maps", "`*/runs/few_shot/`, `studies/validation/test/*_warm.json`, "
     "branch `claude/project-thread-qjx8lw`", "Another learning rate and the first larger maps. Curves of 1M steps on the final maps follow."),
    ("Recorded episodes of the replay page", "project files, `policy_replay/current`",
     "First larger maps, curves of 50,000 steps. To be recorded again when the final tests are in."),
    ("Learning curves of 1M steps on the first larger maps", "branch `same-facts-runs`, `studies/learning_rate/long_llm/`",
     "WRONG after 50,000 steps: the code forgot the test starts, so success was measured from other states. Up to 50,000 steps "
     "they are right. Nick chose on December 31 to run the curves on the final test maps."),
    ("Scores within twice the fewest steps", "in the score files, keys that end in \"twice\"", "Kept as a second measure, never the main one."),
)
BANNER = "> **OLD, do not use these numbers.** Why, and what replaces them: `results/STATUS.md`.\n\n"
TABLES = (F + "RESULT.md", F + "RESULT_first_prompt.md", F + "RESULT_door_missing.md", S + "validation/RESULT.md")


def main() -> None:
    for t in TABLES:
        text = (RES / t).read_text()
        if not text.startswith(BANNER):
            (RES / t).write_text(BANNER + text)
    for name, (why, new, folders) in OLD.items():
        for d in folders:
            if (RES / d).is_dir():
                (RES / d / "OLD.md").write_text(
                    f"# OLD: {name}\n\nDo not use these numbers in the paper or in a plot.\n\n- **Why:** {why}\n"
                    f"- **Replaced by:** {new}\n- **Full list:** `results/STATUS.md`\n")
    text = ["# Which runs are current, and which are old", "",
            "Asked for by Nick on December 30, 2026: \"Mark all the old runs as old\". Every old folder also has a file `OLD.md`. "
            "Nothing was changed or deleted. Written by `python -m reprel.scripts.mark_old`; paths are below `results/`.", "",
            "## Current", "", "| What | Where | Status |", "|---|---|---|",
            *(f"| {' | '.join(r)} |" for r in CURRENT), "", "## Old", "", "| Runs | Why old | Replaced by | Folders |", "|---|---|---|---|"]
    for name, (why, new, folders) in OLD.items():
        there = [d for d in folders if (RES / d).is_dir()]
        text.append(f"| **{name}** | {why} | {new} | {', '.join(f'`{d}/`' for d in there)} |")
    text += ["", "## Old, but not a folder of their own", "", "| Runs | Where | Why |", "|---|---|---|",
             *(f"| {' | '.join(r)} |" for r in FILES), ""]
    (RES / "STATUS.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
