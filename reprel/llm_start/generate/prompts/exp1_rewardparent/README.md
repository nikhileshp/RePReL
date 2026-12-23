# Prompt variant "rewardparent" (Experiment 1, sweep follow-up 2b)

Copies of `../exp1/taxi_*.txt`. The rules and predicate files are unchanged (the runs
check the rules' hash). Each operator file has one more line, at its end:

    - Requirement: in your answer, the reward and the termination of this operator must
      each have at least one parent that is a state variable (the action alone is not enough).

Used by `scripts/dynabs_exp1_generate.py --prompt-dir reprel/llm_start/generate/prompts/exp1_rewardparent`.

`office_*` and `boxworld_*` (added 2026-12-07): rules and predicates are copies of
`../exp1/`, operator files are `../exp1/` copies with the same requirement line at the end.
