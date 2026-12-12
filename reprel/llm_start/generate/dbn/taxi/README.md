DBNs for the Taxi operators, in the node names the code generates (see
`reprel/llm_start/generate/prompts/taxi_<operator>_prompt.txt`).

- `pickup.json`: the first LLM response (`reprel/llm_start/generate/responses/sample_response.txt`), converted
  from the old node spelling. It was written for an earlier prompt that described a slightly
  different Taxi (drop anywhere, other rewards).
- `drop.json`: written by hand as a placeholder with the same content as the D-FOCI statements
  for `drop(P)`. No LLM has been asked for this operator yet.

Both are to be replaced by answers to the generated prompts once an LLM endpoint is set.
