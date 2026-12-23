# Prompt version exp1_v2 (2026-12-10): how reward and terminated are encoded

Copies of `../exp1/`. The rules and predicate files are byte-identical copies (same sha256).
Each operator file is the `../exp1/` file with the same three lines added at its end; these
replace the "Requirement" line of `../exp1_rewardparent/`, so one folder serves every
environment. The added text is identical for every operator and environment: it names no
variable or edge and contains no D-FOCI, answer-key or PDDL content.

    - Termination: the Next node terminated is true when this step ends the operator, ...
    - Parents of reward and terminated: like every Next node, reward and terminated can
      only have Now nodes as parents. ...
    - The operator's own effect is false for the whole time the operator runs, so on its own
      it cannot tell the step that completes the operator from any other step; ... A variable
      that does not change while the operator runs can still be a parent, ...

Why: the prompt audit (`results/archive/dynabs/prompt_audit/stage1.md`) found that the earlier
prompts never define `terminated` or say that reward and terminated, having only Now
parents, need the Now variables that decide completion or failure. Without the
requirement line the LLM gave the action alone; with it, the operator's own effect.

Third line revised on 2026-12-10, before any generation: the first wording
said variables constant during a run are not useful, which would rule out static parents.

Old folders `../exp1/` and `../exp1_rewardparent/` are unchanged.
