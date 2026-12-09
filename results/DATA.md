# Result files kept on disk but not committed

These files are left out of git on purpose: they are large, or they are raw logs. They exist only on the
machine that produced them (`/home/nick/Projects/reprel`). The hashes identify the exact bytes.

| File | Size | SHA-256 | Last written | What it is |
|---|---|---|---|---|
| `results/data_driven/e2/stored.json` | 45,959,147 B | `b7d83bbcde3fe8aeb9fe6763fffc44c51bafbeb18dbe47f72ea1e148cef981eb` | 2026-12-01 22:34 | E2 stored-row records, written by `uv run python scripts/data_driven_e2.py --what stored --workers 4` at commit `47cca7e`. Summarised in `e2/part_a.md`, `part_b.md` and `verdicts.json`, which are committed. |
| `results/dynabs/exp1/figs/paper_curves/fresh/curves.csv` | 1,420,632 B | `bcaeaf737008751b01937835de9f4d63e861cdbf9e66fdde732fc4e18ffb20de` | 2026-12-08 20:06 | Per-point curve data (`figure,setting,condition,x,value,mean,se,runs`) for the fresh-learner curves, written by `scripts/dynabs_paper_curves.py`. These curves are superseded by `warm_c`. |
| `results/dynabs/exp1/figs/paper_curves/warm_c/curves.csv` | 1,404,418 B | `3593385440235e942e9dbaf39481ab07dadd1c1a4a0ea7fce17a8d82c3ae4756` | 2026-12-08 21:44 | Same format, for the warm-start C loop (`CURVES_LOOP=warm_c`), behind the paper's step and trajectory curves. `figs/paper_curves/curves.csv` (471 KB, committed) is a separate, smaller file. |
| `results/dynabs/exp1/keys/boxworld_stdout.txt` | 882 B | `1acdbb3b77d4880925e2a4bab2d3495b013d2eadb8fa0b0d111696ac8c886e5c` | 2026-12-08 20:43 | Raw stdout of the Box World answer-key run (`scripts/dynabs_exp1_key.py`). It is tracked, and its 25 added lines are left uncommitted because it is a raw log. |

Also not committed: every `logs/`, `raw/` and `runs/` folder of stored trajectories, and the output of the
batch in `results/dynabs/start_jobs.txt` (`pddl_start/`, `office_random/`, `start_stdout.txt`), which was
still running on 2026-12-09.
