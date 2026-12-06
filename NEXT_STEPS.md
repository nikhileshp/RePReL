# What to do next: Experiment 1 with a local model (conditions 1b, 1c, 1d)

Branch `feature/data-driven-check`. Written 2026-12-06 for continuing on another computer.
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

## Step 2. Start the local model server

The scripts call `<base URL>/chat/completions` (the OpenAI-compatible form). With Ollama
the base URL is `http://localhost:11434/v1`, and no key is needed: leave `--api-key-env`
out. For a server that needs a key, put the key in an environment variable and pass the
variable's name with `--api-key-env`; the key itself is never stored.

`Generate/run_llm_dbn.py` on the branch `dynamic_abstraction` lists base URLs of other
backends. Do not use that script for these runs: it stores no transcript, so the runs
could not be replayed.

## Step 3. Read the endpoint, the model and the prompts before the first call

This writes the prompts and the endpoint settings and calls nothing:

```bash
for d in taxi switches grabber; do
  PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $d --show \
      --base-url http://localhost:11434/v1 --model MODEL
done
```

Read `results/dynabs/exp1/starts/<domain>/prompts/*.txt` and `endpoint.json`.

## Step 4. Sample the starting DBNs (3 generations for each of 3 domains)

```bash
for d in taxi switches grabber; do
  for g in 0 1 2; do
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $d \
        --generation $g --base-url http://localhost:11434/v1 --model MODEL
  done
done
```

- Each operator is asked until 3 different DBNs came back or 6 calls were made. The
  temperature is 0.7 (it must be above 0, or the generations would be the same sample).
- Output: `starts/<domain>/g<g>/<operator>/candidate_<i>.json`, `starts/<domain>/g<g>/generation.json`
  and the calls under `transcripts/generate_<domain>_g<g>/`.
- Exit code 1 means an operator got no readable DBN. That is a result to report, not an
  error to hide; no run can start from that generation.
- A generation is written once. Running the same command again replays the stored calls
  and calls nothing. A different model or prompt for the same generation is refused: use
  another `--out` folder for another model.
- One model for all nine generations of one output folder. Condition 1c reads the
  endpoint from `generation.json`, so the server must be running during the 1c runs too.

## Step 5. Run 1b, 1c and 1d (50 runs each)

The job lists are `results/dynabs/exp1/jobs_1b.txt`, `jobs_1c.txt` and `jobs_1d.txt`: the
same settings and seeds as 1a (Switches, Grabber, Taxi with 1, 2 and 3 passengers; seeds
3000 to 3009). A run with seed s starts from generation s mod 3.

One batch per condition, with sleep blocked and one run per process:

```bash
c=1b    # then 1c, then 1d
systemd-inhibit --what=sleep:idle:handle-lid-switch --mode=block \
  env PYTHONHASHSEED=0 xargs -a results/dynabs/exp1/jobs_$c.txt -L 1 -P 4 sh -c \
  'uv run python scripts/dynabs_exp1.py "$@" \
     > "results/dynabs/exp1/stdout/$(echo "$*" | tr " -" "__").out" 2>&1 \
     || echo "$*" >> "results/dynabs/exp1/failed_'$c'.txt"' _
```

- `-P 4` is the number of runs at the same time; lower it if memory runs short.
- A run whose record exists is refused (it lands in `failed_<c>.txt`), so a stopped batch
  can be started again with the same command. Do not pass `--overwrite` unless a record
  is known to be bad.
- Records go to `results/dynabs/exp1/runs/`, run logs to `logs/`, rows to `raw/`.
- Keep every log and record, also of failed and stopped runs. Write stopped jobs and the
  reason into `results/dynabs/stage0/STOPPED_JOBS.md`.
- Taxi evaluates every 5,000 steps in 1b to 1d (20,000 in 1a and 1e), so "steps to
  success" is finer there.

## Step 6. Simulator check for the new kept variables, then the tables

The LLM runs can end with sets of kept variables that the stored simulator check does not
hold yet. Run the check again (it reads the stored runs), then the analysis:

```bash
PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_key.py --domain switches
PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_key.py --domain grabber
for p in 1 2 3; do
  PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_key.py --domain taxi --passengers $p
done
PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_analyse.py
```

- Taxi with 3 passengers took 18 minutes and 2.8 GB here. Run one setting per process.
- The simulator check sets states in the simulator. It is never used in a decision of the
  loop; it only says afterwards what the right answer was.
- The analysis rewrites `summary.json` and `tables.md`.

## Step 7. Report (Gate 1), commit, push

- Update section 3 and section 4 of `results/dynabs/exp1/README.md`: the tables, two or
  three plain sentences and one concrete example after each table, and every prediction,
  passed or failed. Predictions 3 and 4 are the ones 1b to 1d decide.
- Commit the runs, the starting DBNs, the transcripts, the logs, the tables and the
  summary; push the feature branch. Do not merge.
- Experiment 2 starts only after the Gate 1 report is read and answered.

## Not verified

- No run of steps 3 to 6 was made against a local model. The batch command of step 5 was
  tested with `echo` in place of the run (file names and failure list), not with real runs.
- A call may wait at most 120 seconds and the answer may hold at most 2,000 tokens
  (`--max-tokens`). A slow local model can time out, and a model that writes its thinking
  into the answer can run out of tokens before the DBN; both would show as unreadable
  answers in `generation.json`. The 120 seconds are a default of `EndpointConfig` in
  `reprel/verification/reviser.py` and have no command-line option.
- How much memory and time the 1b to 1d runs need on the other computer.
- Why Switches has zero success in 1a.
