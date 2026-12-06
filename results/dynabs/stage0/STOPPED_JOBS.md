# Stopped jobs of Stage 0

Every job that was stopped before it finished, and why. Their logs and partial output are kept.

| when (2026-12-05) | job | why it was stopped | what is kept | what replaced it |
|---|---|---|---|---|
| 18:10 | `scripts/data_driven_e1b_rows.py --out results/dynabs/stage0 --workers 6 ...` (seeds 1000 to 1009, 2 and 3 passengers) | Six workers of about 1.3 GB each filled the memory and the swap of this machine (15 GB) before any log was written. | `results/dynabs/stage0/collect_attempt1_stopped.stdout`, `results/dynabs/stage0/logs/data_driven_e1b_rows-20261205-180203-651359.log` | The same command with 3 workers. |
| 18:49 | `scripts/data_driven_e1b_rows.py --out results/dynabs/stage0 --workers 3 ...` | Its workers grew from task to task, to about 1.9 GB each after three tasks; under 0.6 GB of memory was left. It had written the nine 3-passenger gate logs of seeds 1000 to 1008 and would have gone on to logs the gate does not use. No `step0.json` was written. | `results/dynabs/stage0/raw/b_3_true_1000..1008`, `results/dynabs/stage0/collect.stdout`, `results/dynabs/stage0/logs/data_driven_e1b_rows-20261205-181043-747881.log` | Seed 1009 with 3 passengers in a fresh process with `PYTHONHASHSEED=0`, in `results/dynabs/stage0_p3_1009` (finished). The 2-passenger logs come from `results/dynabs/stage0_p2`. |
| 19:00 | `scripts/dynabs_dest_key.py --passengers 3` (answer key of `dest(P,Location)`, 3 passengers) | It reached 4.4 GB with 0.36 GB of memory left while the collections were running. Not restarted: the stored 3-passenger answer key already gives the 12 violating groups. | `results/dynabs/stage0_hidden/logs/` (its run log) | Nothing. The 2-passenger key is in `results/dynabs/stage0_hidden/answer_key_dest_2.json`. |

Not run with `PYTHONHASHSEED=0`: the two collections started before that rule (`results/dynabs/stage0` and `results/dynabs/stage0_p2`). Their row arrays do not depend on it; only the byte order of the pickled example states does, and copies are compared by content.
