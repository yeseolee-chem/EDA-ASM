# analysis/d1x/jobs — SLURM wrappers for D1X

All compute runs on compute nodes (`sbatch`, 48 h walltime); the login node only submits.
The autodE/ORCA work itself is D1's unchanged worker chain in the run tree copy
`$XRUN=/gpfs/tmp_cpu2/yeseo1ee/d1x/run` (`nurion/worker.pbs` → `worker_pool.sh` → `run_task.sh`:
ts → stereo → ref → inputs → sp → label; path edits only, see `results/RUN_TREE_DIFF.patch`).

| file | registered (G, ec0cf4d1) | what it does |
|---|---|---|
| `py.slurm` | yes | run one analysis/d1x script (`ENVN=d1\|reactot`, `SCRIPT`, `ARGS`) |
| `n_enum.slurm`, `s0.slurm`, `xrun_setup.slurm`, `k1.slurm`, `probe.slurm` | yes | Phase N / S0 / run-tree setup / K-1 replay / probes |
| `submit.sh` + `submit.slurm` | yes | `fill`: keep 10 D1 workers + one afterany successor each (MaxSubmit 20); `k2`: K-2 smoke row |
| `monitor.slurm` | yes | **not used** (D-26: monitor.py judged 7-3 on running totals) |
| `status.slurm` | yes | one-shot squeue/sinfo/sacct snapshot |
| `fill_excl.slurm` | no (D-27) | `submit.sh fill` with `--exclude=$EXCL` (default n116, /tmp < TMP_MIN_GB) and `W_RUN` from env |
| `resume_after.slurm` | no (D-28) | waits on a compute node until no `*abl*` job is queued, lifts the abl-pause STOP, runs fill_excl |
| `cycle.slurm` | no (D-29) | unattended refill: queues its own next run (`--begin=now+1hour`), then fill_excl W_RUN=10; stops at 0 rows left or `work/M/CYCLE_STOP` |
| `wallguard.slurm` | no (D-30b) | every 20 s: a `$Q/failed` mark left by a worker's 48 h wall (rows in `TXS`) is moved aside (D-30) so the next worker resumes the row; undoes a premature LABELS_DONE and re-queues the cycle if none is queued |
| `stop_row.slurm` | no (D-30c) | user stop of one running row (`TX`): CYCLE_STOP, cancel guard / waiter / cycle / workers, `$Q/failed/<TX>` = user_stop (class `pipeline`), claim removed, LABELS_DONE |

Worker env/sbatch options are identical in `submit.sh` and `fill_excl.slurm`
(`SLOTS=1 NC=8 WALL_H=48 SPEED=4 QUOTA_KB_FRAC=0.9333 TMP_MIN_GB=20 INTERIM_FIRST=50 INTERIM_EVERY=100`,
PACK = `d1x_verify_only.sh`, 8 cores, 48 GB, 48 h, `--no-requeue`). Every fill first runs `sample.py check`
(pre-registration and sha256 of the registered files) and does nothing while `$Q/STOP` exists.
