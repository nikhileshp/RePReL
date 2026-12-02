# E0c: the E0b Grabber checks under the new rule for `others:on_agent_cell`

Sections 1 to 6 were written and committed **before** the rerun under the new rule and are not
edited afterwards. Results are added in section 7; changes after seeing data go in section 8.

## 1. Question

E1 changes a fixed choice: summary column (2), `others:on_agent_cell`, becomes "at least one
other *in the required state* is on the agent's cell" (before: at least one other is on the
agent's cell, whatever its state). The reason is in `../e1/` (with three passengers no set in
the old columns passes the exact check for Taxi `pickup`). E0 and E0b ran with the old rule.
Do the E0b results on Grabber still hold under the new rule?

## 2. What is already known (found before this file was written)

- **The two rules are not equal on the E0 logs** (`../e1/column_check.md`, git hash `6acefa7`):
  129,950 of 884,906 compared values differ. `get`, distinct items: 0 of 238,594. `put`:
  69,675 (distinct) and 58,397 (shared), which is every value at which the old column is true.
  `get`, shared items: 1,878. Switches and Noisy have no such column.
- **`put`.** The state required of X is "held". One item is held at most, so no other item is
  ever in the required state and the new column is false in every row.
- **The 1,878 values in shared `get`.** All are *next* values after the action `grab`, in a
  state where the hand now holds an item and another item still lies on the hand's cell: 988
  where X itself was grabbed (the subtask completes) and 890 where another item was grabbed.
  In such a state nothing is held is false, so no other item is in the required state: the new
  column is false, the old one true. No current value differs. These values therefore enter
  only the summary target `next:others:on_agent_cell`.
- **The raw records of E0b are not reproduced byte for byte on this machine.** `raw/` of E0b
  was not committed. Running `scripts/data_driven_e0b.py` again for the two Grabber domains
  under the old rule gives sha256 `0accdfba...` (distinct) and `8bdaedd9...` (shared), not
  the `00f54535...` and `a53fb482...` recorded in `../e0b/README.md`. Two reruns on this
  machine, with different hash seeds, are identical to each other. The cause of the difference
  from the first machine was not found. Section 7 records whether a full rerun of E0b under the
  old rule gives the committed `../e0b/tables.md`.

## 3. Change and data

One factor is changed: the rule for `others:on_agent_cell` (`Lifter(on_cell="required")`).
Everything else is E0b: the logs (same generator seeds, sizes 100 to 10,000, seeds 0 to 9),
the two rule variants per log (`E0`: mixed profiles set aside; `E0b`: nothing set aside), the
candidates (true parents, each true parent removed, each varying non-parent added), the test
generator seeds, 1000 permutations, 5 draws. Domains: `grabber_distinct` and
`grabber_shared`, operators `get` and `put`, failure off and on.

The answer key is derived again under the new rule with `scripts/data_driven_truth.py
--on-cell required` (brute force over all states; it sets state and is used as the key only).
Written to `truth/`.

**Reference.** "E0b" below means the records of a rerun of E0b under the old rule on this
machine (same script, `--on-cell any`), because the first machine's records are not here.

## 4. Predictions

A *verdict* of a check is: the kept columns, the masked columns, the targets, the rule used
per target, every exact blame (target, kind, columns, support, number of groups), the number
of unexplained profiles per target, the columns added by the loop per target, the coverage per
masked column and target, and the status per masked column. P-values are not part of it.

**R1 (`get`, distinct).** Every verdict is identical to E0b: the same set of checks (failure,
n, seed, candidate, column), and for each check the same verdict under both rule variants.
The answer key (parents, group parents, constant columns) is identical too. *Fails* on one
difference.

**R2 (`put`, distinct and shared).** `others:on_agent_cell` is constant in scope. In the
answer key it is listed as constant. In every check it has coverage 0 for every target and the
status `untested`, under both rule variants, and it is in no blame (alone, joint or by the
loop). *Fails* on one exception.

**R3 (`get`, shared, true parents, `E0b` rule).** At n = 10,000 every run (10 seeds, failure
off and on) has unexplained conflicts on reward and on done, and at no n is a column blamed for
reward or done, by the exact rule or by the loop. *Fails* if one run at n = 10,000 has no
unexplained conflict on reward or none on done, or on one blame.

If any prediction fails: stop and report; E1 does not start.

## 5. Reported without a prediction

- How many verdicts of `put` and of shared `get` differ from E0b, and in which part.
- Whether the records of distinct `get` are equal to E0b in every field, p-values included.
- Whether `others:on_agent_cell` is still run as an added candidate anywhere.

## 6. Not part of E0c

Switches and Noisy (no such column). Any change to a threshold of E0 or E0b. Taxi.

---

## 7. Results (added after the run; sections 1 to 6 above are unchanged)

**Reference run (old rule).** `uv run python scripts/data_driven_e0b.py --out <scratch>
--workers 11 --seeds 10 --noisy-seeds 200 --hours 2.0` at git hash `1cce62f`, all four
domains, 1,150 logs, wall time 299 s. Its `tables.md`, made by
`scripts/summarise_data_driven_e0b.py`, is equal to the committed `../e0b/tables.md` in every
line below the run header, so every table and verdict of E0b is reproduced on this machine.
Its raw files are not equal to the first machine's (sha256 of all four differ from
`../e0b/README.md`); which fields differ could not be checked, because the first machine's
records are not here. The reference records were kept outside the repository.

**Run under the new rule.** `uv run python scripts/data_driven_truth.py --out
results/data_driven/e0c/truth --on-cell required --only grabber_distinct grabber_shared`, then
`uv run python scripts/data_driven_e0b.py --out results/data_driven/e0c --old-truth
results/data_driven/e0c/truth/truth.json --workers 11 --seeds 10 --only grabber_distinct
grabber_shared --on-cell required`; git hash `1cce62f`; 100 logs; wall time 68.5 s. Verdicts
and tables: `tables.md` (`scripts/compare_data_driven_e0c.py --reference <scratch>`). Raw
records (`raw/`, ignored in git), sha256:

    27a740dd0ebd77e905ea9bf9011e0ca9390708ffffddd3875b23509ef453290b  raw/grabber_distinct.json
    e7943325907b8aa3d85468377132c76027cb516c27f5091f2d0645282aafe926  raw/grabber_shared.json

| Prediction | Result | Number |
|---|---|---|
| R1 | held | 600 checks of distinct `get`: 0 on one side only, 0 with another verdict, 0 answer-key fields differ. The 600 records are equal in every field, p-values included |
| R2 | held | `put`, 200 checks x 2 variants per domain: the column is masked, `untested` and has coverage 0 in 400 of 400 (distinct) and 400 of 400 (shared); in no blame; never run as an added candidate; constant in the answer key |
| R3 | held | shared `get`, true parents: unexplained conflicts on reward and on done in 10 of 10 runs at n = 1,000, 3,000 and 10,000, failure off and on (9 of 10 at n = 100 and 300); 0 exact blames and 0 loop blames on reward or done |

### Reported without a prediction

- **`put`.** 100 of the 300 old checks per domain no longer exist: they were the checks with
  `others:on_agent_cell` added as a varying non-parent, and the column is now constant in
  scope. Of the other 200, 170 (distinct) and 176 (shared) have another verdict: the coverage
  and the status of the column (in all of them) and the blames (48 and 52 checks).
- **Shared `get`.** 497 of 600 checks have another verdict. The answer key changes in one
  place: `at(X,Pos)` is no longer a parent of `next:others:on_agent_cell`. The number of
  unexplained profiles differs in 480 checks, the blames in 362 (`E0` rule) and 90 (`E0b`
  rule), the columns added by the loop in 334. R3 was the only prediction for this setting;
  the other E0b statements about shared `get` were not judged again.
- **Distinct `get`.** Nothing differs.

### Not checked

- Which targets carry the changed verdicts of shared `get` and of `put` (own targets or
  summary targets).
- The E0b predictions Q1 to Q4 as a whole under the new rule. Only R1 to R3 were judged. For
  distinct `get` they follow from R1 (identical records).
- Why the first machine's raw files differ from this machine's.

## 8. Changes to thresholds or measures after seeing data

None.

## 9. The differing verdicts by target (added on review; existing records only, nothing run)

`scripts/classify_data_driven_e0c.py --reference <old-rule rerun>`; table: `by_target.md`.
Expected before looking: shared `get`, none on own targets; `put`, only the change of
`others:on_agent_cell` from varying to constant.

| setting | checks that differ on an own target | on a summary target |
|---|---|---|
| distinct `get` | 0 | 0 |
| distinct `put` | 170 | 0 |
| shared `get` | **1** | 496 |
| shared `put` | 176 | 0 |

- **`put`: as expected.** Every own-target difference is of one of two kinds. (a) The coverage
  of `others:on_agent_cell` itself goes to 0 (828 and 856 target entries). (b) Exact blames
  that become equal once `others:on_agent_cell` is taken out of the old blames (192 and 208):
  an old joint blame that included the column is now a joint blame without it, or a blame of
  the one column left. Support and group counts were not compared for kind (b), because pairs
  that differed only in the dropped column no longer count.
- **Shared `get`: one check is not as expected.** Failure on, n = 100, seed 7, candidate
  "`others:on_agent_cell` removed", `E0b` rule, targets reward and done. Under the old rule
  the loop added `others:on_agent_cell` for done and nothing for reward; under the new rule
  it added it for reward and nothing for done. The data of the two targets are the same under
  both rules in what the record shows: 208 rows, 2 trajectories, 1 unexplained profile each,
  the same strength for every column (0.02265 for `others:on_agent_cell`). What differs is
  the permutation draws: the five p-values of the column are 0.048 to 0.058 (reward) and
  0.037 to 0.059 (done) under the old rule, 0.043 to 0.056 and 0.044 to 0.062 under the new
  one, so the median falls on the other side of 0.05. The test generator is shared by all
  checks of a log, and an earlier check drew a different number of values under the new rule.
  This is a 100-step log, below the 1,000 steps from which a decision is taken (E0b decision
  5). **Stopped here for review, as instructed.**
- All other differences of shared `get` (496 checks) are on the summary target
  `next:others:on_agent_cell`.

## 10. This machine (for the note on raw checksums in section 7)

Python 3.12.13 (uv 0.11.2), numpy 2.5.3 (SIMD extensions found: X86_V3, X86_V4, AVX512_ICL),
pandas 3.0.6, pyarrow 25.0.1, pyyaml 6.0.3; Linux 6.19.0 x86_64, glibc 2.41; AMD Ryzen AI
Max+ 395, 32 logical cores. The versions of the first machine are not recorded in the
repository. On this machine the E0b tables are reproduced and the raw checksums are not.

## 11. Decision on the one exception of section 9 (given on review)

It is treated as a borderline permutation draw on a 100-step log, not as a change of an
own-target verdict by the new column rule. E1 proceeds. From E1 on the test generator is
seeded per check, from (log, candidate, target), and a column whose five p-values fall on
both sides of 0.05 is labelled "borderline" and does not trigger an addition in the loop
(`../e1/README.md`, section 11a). E0, E0b and E0c ran with one generator per log.

## 12. A deleted log (recorded on review)

The first attempt to run E0c stopped at once with "No such file or directory": the folder
`truth/` did not exist yet when the answer-key script's output was redirected into it. It
wrote no record. I then removed the folder `results/data_driven/e0c/logs` with
`rm -rf` before the second attempt, so the run log of that failed attempt is gone. I also
removed the log of a first run of `scripts/classify_data_driven_e0c.py` (`rm -f`) before
running it again with a tidier table; its counts were the same. Neither file was tracked.
Both should have been kept. From now on every log is kept, also of failed or repeated
attempts, and renamed with a suffix where needed.
