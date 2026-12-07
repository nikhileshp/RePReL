# Superseded: action-lifting bug (Switches)

Every Switches record of this folder written before 2026-12-06 22:00, moved here unchanged
(not deleted). In those runs the learner used the domain's actions (`flip_s1`) while its
key and the log renamed the operator's switch to its role, so `turn_on(s1)`,
`turn_on(s2)` and `turn_on(s3)` shared one Q-table entry that needs a different action in
each: success 0 and return -50 in every run. The full-state reference rows (`reference/`)
did not have the shared key but are rerun under the same learner settings (lifted
actions, 200 evaluation episodes) to compare like with like.

They are superseded by the reruns in the parent folder; see `results/dynabs/exp1/README.md`,
section 1.0. The simulator-check key (`keys/switches.json`) is kept with them because it
was computed from these runs' kept sets.
