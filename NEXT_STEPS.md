# What to do next: Experiment 1 with a local model (conditions 1b, 1c, 1d)

Branch `feature/data-driven-check`. Written 2026-12-06; updated the same day for local models on
this computer (Ollama, three models, one output folder each; steps 2 to 6).
The full description of the experiment, the words used and the results so far are in
`results/dynabs/exp1/README.md`; the tables are in `results/dynabs/exp1/tables.md`.

## Where things stand

| Condition | Start | Runs stored | State |
|---|---|---|---|
| 1a | the file's DBN | 50 | finished |
| 1e | the file's DBN with one needed edge taken away | 105 | finished |
| Reference rows | hand-written D-FOCI abstraction, full state | 60 | finished |
| 1b | LLM, 3 DBNs; several-suspects mismatches wait | 0 | not started |
| 1c | as 1b; the LLM picks among the suspects | 0 | not started |
| 1d | as 1b; removal of unsupported edges on | 0 | not started |

No LLM call has been made so far. Only the prompt texts are written out, under
`results/dynabs/exp1/starts/<domain>/prompts/`.

## What is not in git

- `results/dynabs/exp1/raw/` (484 MB, the stored rows of the 50 runs of 1a) is ignored by
  git. Only the "visited" column of 1a needs it. Without it the analysis writes "rows not
  stored" in that column for 1a; every other number is unchanged. To keep the column, copy
  the folder to the same path on the other computer before step 6 (for example with
  `rsync -a`).
- `CLAUDE.md` and `.claude/` are ignored by git on purpose.
- The local side branch `wip/exp1-llm` holds nothing that is not on this branch.

## Step 1. Set up

```bash
git clone <repository URL> && cd <folder>
git checkout feature/data-driven-check
uv sync --extra dev
uv run pytest            # should pass
uv run ruff check .
uv run mypy reprel tests
```

## Step 2. Start the local model server (this computer: Ollama on Strix Halo)

Ollama is installed without root in `~/.local/ollama` (v0.40.21, ROCm) with three models:
`llama3.3:70b` (42 GB), `qwen3:30b` (Qwen3-30B-A3B *Thinking*, 18 GB) and `gpt-oss:120b`
(65 GB). It listens on `127.0.0.2`, because Antigravity takes every `127.0.0.1` port that
comes up. The GPU uses system memory, so two safeguards come first:

```bash
# 1. The guard: kills the model runner if free memory < 10 GB or load >= 60, long before
#    the watchdog reboots the computer (it reboots at load 200; it did so once here, when
#    Ollama sized llama3.3's context at 128k and memory ran out).
~/.local/ollama/probe/guard.sh &            # log: ~/.local/ollama/probe/guard.log

# 2. The server: 24k context (prompt ~0.9k + up to 16k answer tokens), one model and one
#    request at a time. The context length is recorded with every generation
#    (--context-length below must match OLLAMA_CONTEXT_LENGTH here).
OLLAMA_HOST=127.0.0.2:11434 OLLAMA_CONTEXT_LENGTH=24576 OLLAMA_MAX_LOADED_MODELS=1 \
OLLAMA_NUM_PARALLEL=1 OLLAMA_GPU_OVERHEAD=25769803776 OLLAMA_KEEP_ALIVE=10m \
  ~/.local/ollama/bin/ollama serve >> ~/.local/ollama/log/serve.log 2>&1 &
```

The `ollama` command line needs `OLLAMA_HOST=127.0.0.2:11434` too. For `gpt-oss:120b`
close Chrome and stop the CVAT/nuclio containers first (it needs ~67 GB; see
`results/dynabs/exp1/STOPPED_SERVICES.md` for the list and the command to start them
again). The other two models fit beside them.

## Step 3. The settings of each model (measured 2026-12-06, Taxi `pickup` prompt)

One output folder per model, so that each model's generations, transcripts and runs stay
apart. The prompt is the same for every model; the settings below are recorded in each
`generation.json` (`endpoint`: max tokens, timeout, temperature; `server`: context length;
`reader`: strict-v1; `max_retries`: 2).

| model | out folder | `--max-tokens` | `--timeout` (s) | probe: seconds, tokens, answer |
|---|---|---|---|---|
| `llama3.3:70b` | `results/dynabs/exp1/llm/llama3.3-70b` | 2000 | 600 | 149 s, 683 tokens (no reasoning), 14 edges, readable |
| `qwen3:30b` | `results/dynabs/exp1/llm/qwen3-30b` | 16384 | 900 | 226 s, 13,002 tokens (~12.7k reasoning), **wrong format** (`x -> y`): unreadable, will be retried |
| `gpt-oss:120b` | `results/dynabs/exp1/llm/gpt-oss-120b` | 16384 | 600 | 88 s, 2,849 tokens (~2.4k reasoning), 9 edges, readable |

Qwen3 with 2,000 or 8,192 max tokens spent all of them thinking and gave no answer. Token
splits from Ollama are `estimated_by_chars` (it reports only the total). Write the
predictions for 1b to 1d, and for format compliance per model, before step 4.

Read the prompts and endpoint settings without calling anything:

```bash
for d in taxi switches grabber; do
  PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $d --show \
      --base-url http://127.0.0.2:11434/v1 --model llama3.3:70b \
      --out results/dynabs/exp1/llm/llama3.3-70b
done
```

## Step 4. Sample the starting DBNs (3 generations x 3 domains, per model)

One command per model; run one model at a time.

```bash
URL=http://127.0.0.2:11434/v1

# llama3.3:70b
for d in taxi switches grabber; do for g in 0 1 2; do
  PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $d --generation $g \
      --base-url $URL --model llama3.3:70b --context-length 24576 \
      --max-tokens 2000 --timeout 600 --out results/dynabs/exp1/llm/llama3.3-70b
done; done

# qwen3:30b
for d in taxi switches grabber; do for g in 0 1 2; do
  PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $d --generation $g \
      --base-url $URL --model qwen3:30b --context-length 24576 \
      --max-tokens 16384 --timeout 900 --out results/dynabs/exp1/llm/qwen3-30b
done; done

# gpt-oss:120b (Chrome closed, CVAT/nuclio stopped)
for d in taxi switches grabber; do for g in 0 1 2; do
  PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $d --generation $g \
      --base-url $URL --model gpt-oss:120b --context-length 24576 \
      --max-tokens 16384 --timeout 600 --out results/dynabs/exp1/llm/gpt-oss-120b
done; done
```

- Each operator is asked until 3 different DBNs came back or 6 calls were made, at
  temperature 0.7.
- Answers are read strictly (`reprel/dynabs/answer.py`): only the final answer (reasoning
  removed), every line of the EDGES section must be `Now x -> Next y` over known nodes, and
  there must be an edge. An unreadable answer is retried at most twice with a note quoting
  the bad lines; then the call fails and does not count towards the 3 DBNs. Format
  compliance is a result: `generation.json` records per operator the unreadable answers,
  retries, failures and, per answer, seconds and tokens (reasoning and answer apart).
- Output per model folder: `starts/<domain>/g<g>/<operator>/candidate_<i>.json`,
  `starts/<domain>/g<g>/generation.json`, and the calls under
  `transcripts/generate_<domain>_g<g>/` (with `call.json` and `reasoning.txt` per call).
- Exit code 1 means an operator got no readable DBN: a result to report, not an error to
  hide.
- A generation is written once; running the same command again replays the stored calls.
  Different settings for a stored generation are refused.
- If every HTTP attempt of a call fails (for example three timeouts), the command stops;
  run it again and it replays what is stored and goes on from that call.

### Step 4b. Claude Haiku 5.5 (not run yet; write its predictions before the first call)

The script picks the Anthropic SDK by the model name (`reprel/dynabs/claude.py`). What
differs from the local models, and is recorded in `generation.json` (`server`):

- no temperature is sent (Haiku 5.5 rejects a non-default one), so repeated calls differ
  by the API's default sampling; 1c's pick is made the same way, not at temperature 0;
- no seed is sent (the API takes none): calls cannot be repeated exactly, but the stored
  transcripts replay a run;
- thinking is adaptive at effort `medium`, returned as a summary (`reasoning.txt`); the
  API gives no split of thinking and answer tokens (`token_split: not given`).

```bash
uv sync --extra dev --extra claude
set -a; . ../.env; set +a   # ANTHROPIC_API_KEY, in a file outside the repository (or: ant auth login)
for d in taxi switches grabber; do for g in 0 1 2; do
  PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $d --generation $g \
      --model claude-haiku-5-5 --max-tokens 16000 --timeout 600 \
      --out results/dynabs/exp1/llm/claude-haiku-5-5
done; done
```

About 50 calls of ~1k input and 1-4k output tokens: well under $1 at $0.10 / $0.50 per
million tokens.

## Step 5. Run 1b, 1c and 1d (50 runs each, per model)

The job lists are `results/dynabs/exp1/jobs_1b.txt`, `jobs_1c.txt` and `jobs_1d.txt`: the
same settings and seeds as 1a (Switches, Grabber, Taxi with 1, 2 and 3 passengers; seeds
3000 to 3009). A run with seed s starts from generation s mod 3. Give each model's folder:

```bash
c=1b    # then 1c, then 1d
OUT=results/dynabs/exp1/llm/llama3.3-70b    # or qwen3-30b, gpt-oss-120b
P=4     # 1 for condition 1c (see below)
mkdir -p $OUT/stdout
systemd-inhibit --what=sleep:idle:handle-lid-switch --mode=block \
  env PYTHONHASHSEED=0 OUT=$OUT xargs -a results/dynabs/exp1/jobs_$c.txt -L 1 -P $P sh -c \
  'uv run python scripts/dynabs_exp1.py "$@" --out "$OUT" \
     > "$OUT/stdout/$(echo "$*" | tr " -" "__").out" 2>&1 \
     || echo "$*" >> "$OUT/failed_'$c'.txt"' _
```

- Condition 1c asks the model during the runs (the tie-break), with the model's endpoint
  from `generation.json`, and Ollama answers one request at a time: run 1c with `P=1`, or
  four runs would queue behind each other and time out. The server must be running.
- `-P 4` is the number of runs at the same time; lower it if memory runs short (the
  model, if loaded, takes 20 to 67 GB of the same memory).
- A run whose record exists is refused (it lands in `failed_<c>.txt`), so a stopped batch
  can be started again with the same command. Do not pass `--overwrite` unless a record
  is known to be bad.
- Keep every log and record, also of failed and stopped runs. Write stopped jobs and the
  reason into `results/dynabs/stage0/STOPPED_JOBS.md`.
- Taxi evaluates every 5,000 steps in 1b to 1d (20,000 in 1a and 1e), so "steps to
  success" is finer there.

## Step 6. Simulator check for the new kept variables, then the tables (per model)

```bash
OUT=results/dynabs/exp1/llm/llama3.3-70b    # or qwen3-30b, gpt-oss-120b
PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_key.py --domain switches --out $OUT
PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_key.py --domain grabber --out $OUT
for p in 1 2 3; do
  PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_key.py --domain taxi --passengers $p --out $OUT
done
PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_analyse.py --out $OUT
```

- Taxi with 3 passengers took 18 minutes and 2.8 GB. Run one setting per process.
- The simulator check sets states in the simulator. It is never used in a decision of the
  loop; it only says afterwards what the right answer was.
- The analysis reads only `<out>/runs`: a model's tables hold its LLM conditions, not the
  1a and 1e rows of `results/dynabs/exp1`. Comparing them across folders is not built yet.
- The generation table reports tokens and seconds per call as its main numbers; the
  reasoning/answer split follows with its label.

## Step 7. Report (Gate 1), commit, push

- Update section 3 and section 4 of `results/dynabs/exp1/README.md`: the tables, two or
  three plain sentences and one concrete example after each table, and every prediction,
  passed or failed. Predictions 3 and 4 are the ones 1b to 1d decide.
- Commit the runs, the starting DBNs, the transcripts, the logs, the tables and the
  summary; push the feature branch. Do not merge.
- Experiment 2 starts only after the Gate 1 report is read and answered.

## Not verified

- No full generation (step 4) or run (step 5) has been made with any of the three models;
  only one call per model on the Taxi `pickup` prompt (the probe, in
  `~/.local/ollama/probe/`).
- Whether Qwen3 follows the format after the retry note.
- The batch command of step 5 with `--out` per model was not run; the earlier form was
  tested with `echo` in place of the run.
- How much memory and time the 1b to 1d runs need beside a loaded model.
- Why Switches has zero success in 1a.
