# Probe calls (2026-12-06): not samples of any generation

One call per model and setting on the Taxi `pickup` prompt, made before Experiment 1's
local-model runs to choose max tokens, context length and timeout. These calls are **not**
starting DBNs and are never read by the experiment: generations and runs read only
`<out>/starts/` and `<out>/transcripts/generate_*` of a model's own folder
(`results/dynabs/exp1/llm/<model>/`), and this folder is outside all of them.

How they were made: `probe_models.py` (copied here as run, from `~/.local/ollama/probe/`)
sends the prompt that `scripts/dynabs_exp1_generate.py` would send for `pickup`, with
temperature 0.7 and the max tokens shown, to Ollama v0.40.21 on `127.0.0.2:11434`
(ROCm, Strix Halo), with a long client timeout so the true time is seen. `guard.sh` ran
throughout (kills the model runner if free memory < 10 GB or load >= 60).

| model | max tokens | server context | seconds | output tokens | finish | answer |
|---|---|---|---|---|---|---|
| `qwen3:30b` | 2,000 | 8,192 | 29 | 2,000 | length | none (all thinking) |
| `llama3.3:70b` | 2,000 | 8,192 | 149 | 683 | stop | 14 edges, strict reader: readable |
| `qwen3:30b` | 8,192 | 16,384 | 133 | 8,192 | length | none (all thinking) |
| `qwen3:30b` | 16,384 | 24,576 | 226 | 13,002 | stop | `x -> y` lines: strict reader: unreadable (lenient parser: 0 edges) |
| `gpt-oss:120b` | 16,384 | 24,576 | 88 | 2,849 | stop | 9 edges, strict reader: readable |

- `results.jsonl`: one line per probe, in order (the `parse` field is from the lenient
  `parse_edges`, before the strict reader existed; the strict results are in the table).
- `<model>.json`: the full reply of the **last** probe of each model only; earlier replies
  of the same model were overwritten.
- A first probe run before these was lost: loading `llama3.3:70b` with Ollama's default
  128k context ran memory out and the watchdog rebooted the computer (14:19); its output
  was in `/tmp`.
