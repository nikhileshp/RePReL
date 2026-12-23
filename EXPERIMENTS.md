# Experiments: where the results and logs are, and how to run them

Branch `FORGE`. Everything below runs from the repository root. The current results are listed in
[results/README.md](results/README.md); this file covers the December 14 experiments, now in
`results/archive/`.

## 1. Setup

```bash
uv sync --extra dev                 # add --extra minigrid for MiniGrid
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # else DQN is ~10x slower
```

Every launch script in `scripts_remote/` already sets the thread variables. Long runs
(hours) go on the Linux server, with `nohup` so they survive the shell.

## 2. Where things are

| What | Where | Written by |
|---|---|---|
| Per-run result | `<out>/curves.json` (success and return at each evaluation, per condition and seed; `target_points` after transfer) and `<out>/summary.md` (final success, final return, steps to 0.9) | `largo_learn`, `propose.py learn`, `ego_fixed_run.py` |
| Per-run console log | `logs/<set>_<run>.log`, one per job, named by the launch script (e.g. `logs/tab15_tr3_warm_dev_s0.log`). It holds the stdout of the job: the summary line(s) on success, the traceback on a crash | the `scripts_remote/*.sh` that launched it |
| Batch finished marker | `logs/<set>_driver.log` or `logs/<set>_driver.done` (contains `done`) | last line of each launch script |
| FORGE runs (tabular + DQN, all Dec 14 sets) | `results/archive/forge_dec14/runs/<run>/` (198 runs; prefixes in `results/archive/forge_dec14/README.md`) | `scripts_remote/tab*.sh`, `propose.py learn` |
| FORGE proposer rounds | `results/archive/forge_dec14/proposer/<task>/rN/` (prompt, answer, step-2 refinement, audit) and `batch/` | `reprel/forge/proposer/` |
| Exact safety audits | `results/archive/forge_dec14/audits/`, `results/archive/forge_dec14/craftworld/audit/` | `largo_audit`, `reprel/forge/craftworld_audit.py` |
| Refinement (stage 1) | `results/archive/largo/runs*/`, `results/archive/forge_dec14/refine_boundfirst/`, `results/archive/forge_dec14/craftworld/refine50k/` (`kept.json`, `summary.md`, DBN pictures) | `largo_run`, `largo_ground` |
| Earlier TRIM/LARGO learning sets | `results/archive/largo/{learn,dqn,dqn2..dqn6,transfer,ego_2m,baselines,cdl}/` | `scripts_remote/dqn*_runs.sh`, `baselines.sh`, `cdl_runs.sh`, `transfer_boxworld.sh` |
| All paper tables and plots | `results/archive/forge_dec14/paper/RESULTS.md` + `results/archive/forge_dec14/paper/figures/`, appendix in `results/archive/forge_dec14/paper/appendix/` | `forge_results.py`, `forge_appendix.py` |
| Other figures | see section 5 | |

Log name prefixes in `logs/`:

| prefix | launch script | results in |
|---|---|---|
| `dqn2_` .. `dqn6_` | `dqn2_runs.sh` .. `dqn6_runs.sh` (DQN sets; dqn4 = Box World/Taxi used in the paper, dqn5 = Taxi without walls, dqn6 = CraftWorld) | `results/archive/largo/dqnN/` |
| `tr_`, `transfer_driver` | `transfer_boxworld.sh` | `results/archive/largo/transfer/` |
| `zs3_` | Box World zero-shot to 3 boxes | `results/archive/largo/learn/boxworld_zeroshot3/` |
| `runs3_cw_` | CraftWorld 50k-row refinement (in `dqn6_runs.sh`) | `results/archive/largo/runs3/` |
| `ego2m_` | CraftWorld DQN, 2M steps, agent-centred input | `results/archive/largo/ego_2m/` |
| `forge_cw_*` | `forge_craftworld_{refine,dqn,egofix}.sh` | `results/archive/forge_dec14/craftworld/` |
| `tab7_` .. `tab20_` | `scripts_remote/tabN_*.sh` (header of each script says what it runs) | `results/archive/forge_dec14/runs/` |
| `aud_*`, `retest_*`, `bf_*`, `r6_*` | audits and proposer re-tests (`reprel/forge/proposer/retest_all.sh`, `round.sh`) | `results/archive/forge_dec14/audits/`, `results/archive/forge_dec14/proposer/` |
| `chain*` | chained launches of the sets above | |

If a run directory has no `curves.json`, look at its log: the last lines are the traceback.

## 3. How to run an experiment

### 3a. A whole set, as in the paper

Each script in `scripts_remote/` is one set. Its header says what it runs, the seeds, the
budget and the output folder; `SEEDS`, `JOBS` and `STEPS` override the defaults.

```bash
nohup bash scripts_remote/tab15_transfer3.sh > logs/tab15_driver.log 2>&1 &
JOBS=4 SEEDS="0 1" bash scripts_remote/tab15_transfer3.sh      # fewer seeds / parallel jobs
tail -f logs/tab15_tr3_warm_dev_s0.log                         # one job
cat logs/tab15_driver.done                                     # "done" when the set ends
```

Then commit the results and logs: `git add results/archive/forge_dec14/runs logs && git commit && git push`.

### 3b. One learning run

Learn with an abstraction (tabular or DQN), optional zero-shot evaluation or transfer:

```bash
echo '{}' > /tmp/empty_kept.json
# FORGE state (spec from the proposer), tabular, Box World 2 boxes, 3M steps
uv run python reprel/forge/proposer/propose.py learn -- --domain boxworld --steps 3000000 \
    --seeds 0 --kept /tmp/empty_kept.json \
    --features results/archive/forge_dec14/proposer/boxworld_haiku/final_spec.json \
    --conditions largo_fixed --out results/archive/forge_dec14/runs/my_run
# Expert-written (D-FOCI) / No abstraction: --conditions reprel_dfoci / reprel_none
# Refine only: --kept <largo_run out>/kept.json --pick pddl --conditions largo
# Grounded: --features results/archive/largo/baselines/ground_<domain>/features_pddl.json --conditions grounded
```

Useful `largo_learn` options: `--learner dqn --dqn-coords --dqn-vocab --dqn-dim 2048` (the
dqn4 setting), `--eval-passengers 3` (zero-shot on 3 boxes / passengers), `--boxes 2
--target 3 --target-steps 3000000` (warm-start transfer), `--passengers N` (Taxi).
`propose.py learn -- ...` is `largo_learn` that also accepts a proposer spec as `--features`.

### 3c. FORGE end to end, one domain

```bash
# 1. Stage 1: refine the lifted DBN per operator from planner episodes
uv run python -m reprel.scripts.largo_run --domain boxworld --rows 15000 --seeds 0 \
    --plain --starts pddl --out /tmp/forge/refine            # CraftWorld: --rows 50000 --cap
# 2. Proposer rounds (Haiku or another model; see reprel/forge/proposer/README.md)
python reprel/forge/proposer/batch.py prompt --task bw_pick_key --dir /tmp/forge/prop --round 1
#    write /tmp/forge/prop/r1/answer.json from the model's reply (or `propose.py ask`, needs ANTHROPIC_API_KEY)
python reprel/forge/proposer/batch.py eval   --task bw_pick_key --dir /tmp/forge/prop --round 1
python reprel/forge/proposer/batch.py select --task bw_pick_key --dir /tmp/forge/prop
# 3. Exact safety audit of a state (lost optimal actions, Q* gap)
uv run python reprel/forge/proposer/propose.py audit -- --domain boxworld --operator pick_key \
    --passengers 2 --features <spec.json> --out /tmp/forge/audit
#    CraftWorld (state space too large): reprel/forge/craftworld_audit.py (usage in its header)
# 4. Learn with the selected spec (3b)
```

### 3d. Rebuild the tables and figures from saved results

```bash
uv run --with matplotlib --with numpy python reprel/scripts/forge_results.py   # RESULTS.md + paper/figures
uv run --with matplotlib --with numpy python reprel/scripts/forge_appendix.py  # appendix panels + rows_*.tex
uv run python reprel/scripts/forge_transfer_plot.py        # transfer.png
uv run python reprel/scripts/forge_transfer3_plot.py       # bw_transfer3_variants.png
uv run python reprel/scripts/forge_variants_plot.py        # bw_forge_variants.png
uv run python reprel/scripts/forge_current.py              # q3_current.png
uv run python reprel/scripts/forge_tradeoff_plot.py        # bw_size_eps_tradeoff.png
uv run python reprel/scripts/viz_ego_channels.py --seed 3 --out DIR   # CraftWorld DQN input channels
```

These read only saved runs, so they need no training.

## 4. Play a domain by hand

`uv run python -m reprel.scripts.play <domain>` (see README.md).

## 5. Figures in the repository

| Folder | What |
|---|---|
| `results/archive/forge_dec14/paper/figures/` | Current FORGE paper plots (Q3 sample efficiency, Q4 transfer, Box World variants, size vs deviation trade-off) |
| `results/archive/forge_dec14/paper/appendix/` | Appendix panels and `appendix_preview.pdf` |
| `results/archive/forge_dec14/figures/` | Box World FORGE curves sent on Dec 14 (`bw_forge*`, `bw_transfer*`, `bw_tabular_full`), scripts in `results/archive/forge_dec14/plots/` |
| `results/archive/forge_dec14/figures/fig1/` | Figure 1 drafts: `fig1_forge`, `fig1_v3`, `fig1_twoloops`, `fig2_grounding` |
| `results/archive/forge_dec14/figures/flowchart/` | Method flowchart (`flow`, `flow_v1`) |
| `results/archive/forge_dec14/figures/rethink/` | Dec 14 early-morning Box World plots (tabular all lines, offset, warm start, transfer all, counts) and DBN unrolls |
| `results/archive/forge_dec14/figures/craftworld_ego_channels/` | CraftWorld DQN input channels for `go_to` and `pick` (hashed ego_2m and fixed-size egofix), with notes |
| `results/archive/largo/paper/` | TRIM-era paper figures (Q1 curves, Q2 transfer, Office shift, DQN learning and transfer, tabular vs DQN, method overview, grounding) and `fig1-v2/` |
| `results/archive/largo/learn/*/curves.png`, `results/archive/largo/shift/` | LARGO learning curves per domain |
