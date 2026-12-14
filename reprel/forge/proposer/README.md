# Proposer: fixed-size substitute variables as code

- `propose.py`: generic prompt template (the PROMPT string) + commands
  `prompt` (fill the template for any domain/operator from its current fixed-size state,
  with example values read from the repo's exploration data), `ask` (call Claude; needs
  ANTHROPIC_API_KEY), `check` (run the returned code on n and n+1 objects, count values and
  abstract states, write a spec), `learn` / `audit` (largo_learn / largo_audit with the spec
  as --features). Run from the RePReL repo root (largo-cmi). Usage at the top of the file.
- `describe_<domain>.json`: one-line meaning per variable, the only domain text the prompt gets.
- `example_prompt_boxworld_pick_key.txt`: the filled prompt.
- `example_answer_offset.json`: hand-written answer (Nick's offset) used to test the pipeline.
  Audit with it reproduces offset + sensors exactly (pick_key, 2 boxes: 1,124 abstract
  states, 0 lost optimal actions).
- Not in the repo (nothing committed). Proposer code runs with restricted builtins, still
  read an answer before `check`.
