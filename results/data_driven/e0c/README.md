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
