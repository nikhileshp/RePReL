# PLAN: Experiment 1, LLM conditions (rewritten prompts, three generations, missing measures)

Output of the `architect` subagent, 2026-12-06. Read-only plan; paths are relative to the
repository root. To be implemented in a separate git worktree while condition 1e runs, and
brought into the working tree only after 1e has ended.

## a. Experiment-1 prompt copies

**Files.** New folder `Generate/prompts/exp1/`. Nothing in `Generate/prompts/` itself changes.
One file per prompt file the loader reads:
- Taxi: `taxi_rules.txt`, `taxi_pickup.txt`, `taxi_drop.txt`, `taxi_predicates.txt`
- Switches: `switches_rules.txt`, `switches_turn_on.txt`, `switches_predicates.txt`
- Grabber: `grabber_rules.txt`, `grabber_get.txt`, `grabber_put.txt`, `grabber_predicates.txt`

**Rules files.** In each `<domain>_rules.txt` only the `Rewards:` line changes:
- Taxi: "Rewards: every step costs 0.1. The environment gives no other reward; each operator
  adds its own bonus or penalty, given with the operator."
- Toys: the same, with 1 in place of 0.1.

The operator files say "the reward of each step as given above, plus a fixed bonus ... or the
same amount as a penalty". After the rules change, "as given above" means the step cost only,
which is correct. Operator and predicate files are byte-identical copies. They are copied
because `Problem.prompts()` reads all three kinds from one folder and a missing
`_predicates.txt` silently becomes "" (`reprel/dynabs/problem.py`).

Open wording choice: whether to name the bonus amount. Default: leave it unnamed.

**Selection** (`scripts/dynabs_problems.py` only):
- `EXP1_PROMPT_DIR = Path("Generate/prompts/exp1")`.
- `llm_problem(problem) -> Problem`: `dataclasses.replace(problem, prompt_dir=EXP1_PROMPT_DIR)`.
- `make_problem` keeps its default, so 1a/1e, the key script, the reference script and
  earlier experiments are untouched (`prompt_dir` is read by `prompts()` only).

**Callers of `llm_problem`:** `dynabs_exp1_generate.py` (`show`, `generate`) and
`dynabs_exp1.py` (`tie_breaker_of`), so the 1c tie-break prompt has the same reward text.

## b. Three generations: layout and code

**Layout**, `g` in {0, 1, 2}:
- `<out>/starts/<domain>/g<g>/<operator>/candidate_<i>.json`
- `<out>/starts/<domain>/g<g>/generation.json`
- `<out>/transcripts/generate_<domain>_g<g>/<operator>/call_NNN/` (a folder per generation
  is what makes the generations independent; a shared one would replay g0's answers)
- `<out>/starts/<domain>/prompts/` for `--show` (the prompt is the same for every g)

**`scripts/dynabs_exp1_generate.py`:**
- `--generation {0,1,2}`, required unless `--show`.
- `generate(domain, out, endpoint, max_calls, generation, inner=None)`; tests pass a
  `RecordedReviser` as `inner`.
- Before writing an operator's candidates, remove existing `candidate_*.json` of that folder
  (stale files would be read later). NOTE: a delete; single files, not recursive.
- New fields of `generation.json`: `generation`, `prompt_dir`, `python_hash_seed`,
  `prompt_sha256` (operator -> hash of the rendered prompt), `rules_sha256`.
- An operator with `distinct == 0`: still write `generation.json`, `note(...)`, exit code 1.
- `PYTHONHASHSEED=0` in the usage line.

**`scripts/dynabs_exp1.py`:**
- `GENERATIONS = 3`, `generation_of(seed) = seed % GENERATIONS`.
- `llm_starting(problem, out, generation)` reads `starts/<name>/g<g>/<op>/`; the error names
  the generation and what to run.
- `tie_breaker_of(..., generation)` reads `g<g>/generation.json`, takes the rules from
  `llm_problem(problem)`, and raises if their hash differs from `rules_sha256`.
- Run record gains (None for 1a/1e): `generation`, `starting` (op -> the loaded candidates),
  `starting_candidates` (op -> count), `generation_sha256`, `prompt_dir`.

## c. Measures to add to `scripts/dynabs_exp1_analyse.py`

`R` = run record, `K` = key entry of the operator, `kt` = `key_target`.

1. **Tie-break picks (1c): correct / wrong / unconfirmed.** `R.candidates[op][i].picks`;
   correct = `chosen in K.true_parents[kt(target)]`; also "no true parent among the
   candidates". Round of a pick from `changes` with basis `tie_llm`. Calls and unreadable
   answers from `R.tie_breaker`. Best candidate and all candidates reported separately.
2. **Open tie constraints at the end.** `R.rounds[-1].candidates[op][best].open_ties`; count,
   and whether each contains a true parent.
3. **Rounds until no open tie (1b vs 1c).** First round whose best candidate has no open tie,
   per operator and for all; None if never. Flag: ties are recomputed on each round's own
   log, so one can vanish because the log changed.
4. **Harmful removals (1d).** `edge_marks` for every candidate; also "removed then re-added".
5. **Rank of each candidate per round.** `rank`, `ranked`, `trained_on`, `best` (all stored);
   one string per candidate, plus how often `best` changed.
6. **Share of the key's groups seen in the shared log.**
   `ledger.groups_seen / K.kept_sets[kept].groups`, `kept` reordered by `K.variables`.
   Name it "(abstract state, action) groups". Checks: (i) `groups_seen` is the group count
   of the last target compared; confirm it equals the in-scope count. (ii) the key's count
   may include out-of-scope entries; a share above 1 would show it. (iii) rerun the key
   after the LLM runs so the new kept sets are in it.
7. **Duplicates and unreadable answers per generation.** From `g*/generation.json`; also
   distinct DBNs across the three generations.
8. **Top-two ranking holds (1b).** `R.top_two_retrained.ranking[op]`; holds / does not hold /
   not applicable (one candidate); runs with no candidates in the last round counted apart.

## d. Risks

- `TranscriptReviser` replays by call number and refuses a changed prompt: finish the prompt
  copies before the first real call; a later edit means new transcript folders.
- A 1c run's transcript folder has no generation in its name: write `start.json`
  (`generation_sha256`) on first use and raise if it differs later.
- `dynabs_exp1.py` overwrites `runs/<name>.json` silently: add `--overwrite`, refuse
  otherwise. Never delete transcripts.
- A generation can have fewer than 3 distinct DBNs: tables show the candidate count per run.
- All calls of an operator unreadable: no fall-back to the file DBN; report it as a result.
- Temperature must be above 0 or the generations are identical; record and check it.
- Seeds per condition are not a multiple of 3 (10 seeds: g0 has 4, g1 and g2 have 3).
- The key is read from the environment variable only; nothing echoes the environment.
- Tests that import scripts need `scripts/` on the path (pytest `pythonpath`).

## e. Tests (no network), `tests/test_dynabs_exp1_llm.py`

1. Prompt copies: all files present; operator and predicate files equal the originals; rules
   differ on the `Rewards:` line only; originals unchanged; `make_problem` default unchanged.
2. `generate` with `RecordedReviser`: separate folders for g0 and g1; the new fields; a rerun
   replays everything; a stale candidate file is removed; all-unreadable gives exit code 1.
3. `generation_of(3000..3005) == [0,1,2,0,1,2]`; `llm_starting` reads only `g<g>`.
4. `tie_breaker_of`: rules from `exp1`, temperature 0, raises on a hash mismatch.
5. Analysis functions on hand-made records and keys.
6. Existing pytest, ruff and mypy still pass; a 1a record gains only keys set to None.

## Files touched

- New: `Generate/prompts/exp1/*` (11 files), `tests/test_dynabs_exp1_llm.py`
- Edited: `scripts/dynabs_problems.py`, `scripts/dynabs_exp1_generate.py`,
  `scripts/dynabs_exp1.py`, `scripts/dynabs_exp1_analyse.py`, `pyproject.toml` (pytest path)
- Unchanged: verifier, node generator, `abstraction/dbn.py`, executor, planner, `reprel/dynabs/*`

---

# PLAN 2: Experiment 1 analysis revisions before Gate 1

Output of the `architect` subagent, 2026-12-06 (second call). Implemented in the same
worktree; the stored runs are not changed.

## 1. Reach becomes "detectable conflict"; the old number becomes "visited"
- Source: `rounds[-1].candidates[op][best].ledger.groups[].key` (`ledger_of` writes it from
  `ledger.joint_supported(1)`). `compare.group_pairs` gives one record for every
  (abstract state, action) with two joint outcomes, whatever its status; support is at least
  1, so none is dropped. The names match the key's `violating_groups`.
- No raw rows are needed, so 1e (run with `--no-rows`) gets a reach too.
- `operator_measures`: `detected = wanted & {g["key"] for g in ledger["groups"]}`;
  `reach = len(detected) / len(wanted)`; the old fields become `violating_groups_visited` /
  `visited` (from `groups_in_log`; None without rows).
- Trap: the ledger compares reward, ending and the kept variables it can compare; report
  `ledger.not_compared` beside the reach.

## 2. 1e: how the removed edge was exposed in round 0
- The stored ledger and edge report are those after the repair (`loop.feed` evaluates
  again on the final DBN), so the first decision's report is not in the 105 stored runs.
- Offline rule, `drop_exposure(record)`:
  - proven: a change `add`/`replace` of the dropped (parent, target) in round 0 with basis
    proven, edge_check_missing or tie_data (under support 1 every proven pair is added at
    once);
  - tie only: not added in round 0, and round 0 stores an open tie or a `missing` entry of
    status tie that names the parent for that target;
  - never: neither.
- Uncertain (tie only vs never) when round 0 has another change into the same target or
  one that enlarges the kept set: an earlier tie may have been dissolved.
- Addition for later runs (worktree only): `FeedResult`/`CandidateRecord` keep the first
  decision's edge report; `round_of` writes it; `state_of` writes `state.ties`.
- Rerun only runs flagged uncertain.

## 3. Taxi 3 passengers, pickup: partial answer key
- `keys/taxi_p3.json` with `"partial": true`; per operator `true_parents: null`,
  `file_edges_needed: null`, and the kept sets that are known.
- Analysis: `key["operators"].get(op)`; `has_answer_key` = yes / partial / no; with no
  true parents the edge, pick and removal marks are None; group measures still apply when
  the run's kept set is in the partial key, else "partial key: other kept set".
- (Decision here: the partial key is taken from the stored key of the earlier experiment,
  `results/data_driven/e1/truth/truth.json`, not computed again.)

## 4. Evaluate every 5,000 steps in 1b-1d (and Experiment 2)
- `dynabs_problems.py`: `DENSE_EVAL_EVERY` (Taxi 5,000; toys keep 2,000) and
  `dense_eval(problem)` (`dataclasses.replace`). `one_run` applies it for the LLM
  conditions only; the record gains `eval_every`.
- Confirmed: evaluation uses its own generator, does not learn, logs no rows and adds no
  table keys, so training is the same stream. What changes: the number of evaluations and
  the evaluation returns at a given step.

## 5. Answer-key table
- `key_table(keys, runs)`: per setting and operator the row "every node variable" and one
  row per final kept set of the runs (groups, violating groups, share of ground states).

## 6. Note under the 1a table
- Steps to success has the resolution of the evaluation interval: 20,000 for Taxi in
  1a/1e, 5,000 in 1b-1d, 2,000 for the toy domains.

## Tests (`tests/test_dynabs_exp1_analyse.py`, hand-made dicts)
- reach / visited; `drop_exposure` per class and the uncertain flag; partial key;
  `key_table`; `dense_eval`; `feed` keeps the first edge report.

---

# PLAN 3: figures B to I of Experiment 1, from stored records only

Output of the `architect` subagent, 2026-12-06 (third call), shortened. Paths are relative
to `results/dynabs/exp1/`.

## Facts that shape what can be shown
- All 50 runs of 1a stop with "no_change". No 1a Taxi run changes an edge: the start DBN
  equals the final one. Edges change only in Grabber (`get`, `put`) and Switches (`turn_on`).
- For 1a Taxi, `final_training` equals the matching `reference/dfoci_*` run.
- Violating pairs exist only for Grabber `get` (16), Taxi 2 `pickup` (12), Taxi 3 `pickup`
  (12). Visited is 1 for all, so "never visited" is 0 everywhere.
- 1e: 75 of 105 runs restore the edge in round 0; the other 30 (6 edges) are "never
  exposed". No run is "exposed but not restored".
- The stored ledger of a round is the one after its repair.

## Per figure
- **B** start vs final DBN: start `rounds[0].candidates[op][0].before.parents`, final
  `final[op].dbn.parents`, basis in `candidates[op][best].changes[]`, removed edge
  `dropped_edge`. Two-slice graph; unchanged edges grey, added edges coloured by basis, the
  1e edge dashed. Draw Grabber, Switches and 1e runs; Taxi 1a would show equal panels.
- **C** stacked bars of detected / visited only / never visited from `summary.json`
  (`answer_key.violating_groups*`), medians with min-max over seeds. Three bars only.
- **D** detected / violating against steps from `raw/` with
  `coded_check.cell_conflicts(view, kept, op)["conflicts"][key]["first"]`; a pair is
  detected at t if `first <= t`. Check the last point against the stored count. Cache the
  curves as JSON for computers without `raw/`.
- **E** not a per-cell heatmap (a pair has a taxi cell and a passenger cell): a matrix
  taxi depot x passenger depot; Grabber the same over its positions.
- **F** success against steps from `reference/` and `final_training.evaluations`, mean and
  min-max band; the loop's Taxi curve equals hand-written D-FOCI.
- **G** `table_sizes` (abstract states the learner's table holds) against `final_return`.
- **H** 21 x 5 grid from `measures()` -> `restoration`; third category kept with 0 runs.
- **I** `ledger.groups[].pairs` per detected pair, summed over seeds; after-repair ledger.

## Layout
- `scripts/dynabs_plots.py`: command line, figure A, captions, dispatch.
- `scripts/dynabs_plots_data.py`: readers returning plain data, importing the measures of
  `dynabs_exp1_analyse`.
- `scripts/dynabs_plots_figs.py`: `figure_b` ... `figure_i`, each returning its caption.
- Test: a small fixture in `tmp_path`, `--figure all`, PNG and PDF and a caption each.

## What the stored data cannot support as requested
E as a per-cell heatmap; C's "never visited" share (always 0); B for Taxi 1a (nothing
changes); F as a separate loop curve for Taxi; G as a full table size; H's "not restored"
as an outcome distinct from "never exposed".
