# Prompt text of Experiment 1

Copies of the prompt files one folder up, for the LLM conditions of Experiment 1
(`scripts/dynabs_exp1_generate.py`, and the tie-break of condition 1c).

Only the `Rewards:` line of each `<domain>_rules.txt` differs. The files one folder up
describe the environment's rewards; the learner of Experiment 1 and the rows it logs use
the intrinsic subtask reward: a fixed cost per step, plus the operator's bonus on the step
that completes it or the same amount as a penalty on the step that fails it. The operator
and predicate files are unchanged copies.

So the LLM prompts of Experiment 1 differ from those of the earlier experiments.
