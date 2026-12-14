# D1 on UBAI: resuming the 190 cut rows

On 2026-10-13 the Nurion D1 run was moved to UBAI (SLURM, GPFS). The goal is to finish the 190 rows that Nurion's wall clock cut. These are the 224 `unfinished_cut` rows minus 34 D'' rows.

The pipeline and the orchestration code run byte-identical to Nurion. Only the host adapter changed (§2).

Paths:
- `B` = `/gpfs/tmp_cpu2/yeseo1ee/d1`
- `R` = `$B/d1_run`
- `Q` = `$B/d1_scratch/queue`

## 1. How it runs

- **Workers.** At most 10 at once. Each is one SLURM job (`d1w`) with 8 cores and 48 h, and runs Nurion's `worker_pool.sh` with 1 slot.
- **Relay.** One `d1r` job closes each generation.
  - It waits on the workers with `afterany` (singleton) and starts when all of them have ended.
  - It runs Nurion's own `nurion/main_submit.sh cycle --no-submit`. That covers close, re-pack, interim QA, harvest into `d1_scratch/outbox`, quota and code backup.
  - It checks the fingerprint, then runs `cycle_tools.py plan`.
  - It cuts the worker count to `min(rows left, 10, submit room)`.
  - It runs Nurion's `main_submit.sh submit`, which does preflight and then submits.
  - It books the next relay **before** submitting the workers, then moves that booking behind them. A relay that dies at any point is therefore picked up by the next one.
- **Cut rows.** A row cut at 48 h resumes in the next generation from its `ts.tar`/`sp.tar` checkpoint. This is Nurion's generation model.

## 2. What differs from Nurion (environment only)

| Item | Nurion | UBAI |
|---|---|---|
| `nurion/env.sh`, `nurion/worker.pbs` | PBS, modules, `/home01` | SLURM header, UBAI paths. Originals are in `nurion/orig_nurion/`. |
| `config_run.yaml` host block | `/home01`, `/scratch` | `$B/...`. Frozen blocks are unchanged; preflight checks them against the bundle. |
| `config_run.yaml` run block | 4 KNL bands (8/8/6/4 slots); long + SKL pools on | 1 band, 1 slot × 8 cores; long + SKL pools off (every job is 48 h) |
| `preflight.py` | bundle path, `#PBS -r n`, `/home01` ledger prefix | `$B/...`, `#SBATCH --no-requeue`, `$B/home01` |
| Python | module python 3.9.5 + venv | conda-forge python 3.9.5 + venv. The 26 packages have the same versions (`premigration/venv_*.txt`). autodE 1.4.5 is installed editable from the same tree; only its 3 C extensions were rebuilt (gcc 8.5). |
| ORCA | `shared_openmpi418_avx2` | the same build: all 3,030 files have the same sha256 (`premigration/orca_*.sha256`) |
| MPI | own build, OpenMPI 4.1.8f | the same 4.1.8f: same source tarball and configure line (no XPMEM/KNEM/UCX, CMA on), built on UBAI with gcc 8.5 (`ubai/build_ompi.slurm`) at `$B/home01/d1_env/openmpi-4.1.8f`; same btl `self,vader,tcp` and `pml ob1`. The UBAI system OpenMPI 4.1.7a1 (MLNX, XPMEM) is **not** used: ORCA `*_mpi` often dies with SIGBUS in `MPI_Finalize` there (`ubai/mpitest`; ompi#9868, ompi#11463). |
| `qstat`, `qsub`, `lfs` | PBS, Lustre | `ubai/bin/` shims: `squeue`, `sbatch` (always `--time=48:00:00`, `-p cpu1,cpu2`), and quota as described below |
| Node-local tree | PBS per-job tmpfs `/var/tmp/pbs.<id>` | `/tmp/d1w.$USER.<id>` (also tmpfs), made and removed by `worker.pbs` |

**Quota on compute nodes.** UBAI compute nodes cannot read the GPFS quota (`mmlsquota`: "GPFS is down on this node"). The `lfs` shim therefore reports one login reading (`ubai/quota_login.txt`) plus the growth of `$B` since then. Usage outside `$B` does not show up in it. Check `mmlsquota -u $USER` on the login node now and then.

**Tuning** lives in `ubai/relay.conf`, which is not fingerprinted:
- `W_MAX=10`
- `SPEED`: UBAI 8-core speed ÷ Nurion KNL
- `QUOTA_KB_FRAC=0.9333`: no new claims above 280 GiB of the 300 GiB soft quota
- `TMP_MIN_GB`, `MAX_GEN`, `MIN_FREE_GB`

## 3. Known, accepted differences

- **TS template order.** autodE reads the TS template library in `os.listdir` order. GPFS lists it in a different order from Nurion's Lustre, so when several templates match, a row can start from a different template. The extra runs appear as suffixed names in `.autode_calculations`. Finished Nurion outputs are still reused by hash.
- **Parked rows are final here.** On Nurion they went to the 120 h long pool. The final `RELAY_DONE` lists them for a user decision.

## 4. One-time migration (`MODE=bootstrap`)

**Before:** P1 `install.slurm`, P2/P3 `check.slurm`, P4 `s0.slurm` (cpu1), P5 `d0check.slurm` → `d0judge.slurm` (cpu2). All must pass.

```
sbatch --export=ALL,MODE=bootstrap,DRY_RUN=1 $R/ubai/relay.slurm   # preview: park preview, 190 check, fingerprint diff, preflight
sbatch --export=ALL,MODE=bootstrap $R/ubai/relay.slurm             # migrate, then submit generation 2
```

The migration does the following:
1. `quota.txt` → `quota.txt.nurion`
2. ledger `code_backup` → `code_backup_nurion`
3. Closes the 80 orphan long-pool claims with `cycle_tools close --gen 1` and `D1_PARK_MIN_H=1e9`, so no park decision is made. The Nurion line in `gen/1/closed` is kept.
4. Bundles the long-pool worker logs → `outbox/d1_gL_workerlogs.tar`
5. Moves the remaining Nurion `workers/*` entries → `gen/1/workers_nurion_leftover/`
6. Parks the 34 D'' rows in `parked/` (list: `log/dpp_parked_<stamp>.txt`)
7. Runs `cycle_tools longrelease`
8. Writes `gen/2/fingerprint.json`. This is the UBAI baseline; `stale.log` gets a line; `cmd_stale` is not run.
9. Writes the identity manifests (`premigration/identity.sha256`, `orca_stat.txt`)
10. Writes `.ubai_migrated`

## 5. Control (plain file operations on login; nothing computed there)

| Action | How |
|---|---|
| Status | `cat $Q/RELAY_STATUS; tail $Q/log/relay.log; squeue -u $USER` |
| Stop new claims (running rows finish) | `echo "<reason> ($(date -Is))" > $Q/STOP` |
| Stop now (rows resume next time) | as above, then `cp $Q/STOP $Q/STOP_NOW` |
| Resume after STOP | `cat $Q/STOP* >> $Q/log/stop_history.log; rm $Q/STOP $Q/STOP_NOW; sbatch $R/ubai/relay.slurm` |
| After a HALT | read `$Q/RELAY_HALT`, fix the cause, `rm $Q/RELAY_HALT; sbatch $R/ubai/relay.slurm` |
| Outbox | bundles in `$B/d1_scratch/outbox/*.tar` (with `.sha256`); move them off the server |

**What HALTs the relay:**
- a cycle, QA, plan or submit failure
- a fingerprint change, or a change in autodE, repo, xtb or ORCA files
- a generation in which no row was claimed
- 5 or more rc≠0 rows in a generation
- 3 or more bad nodes
- two generations in a row with no finished row
- generation > `MAX_GEN`
- free quota < 20 GiB
- 8 or more relay runs in one generation
