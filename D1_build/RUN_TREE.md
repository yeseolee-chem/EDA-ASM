# Where the D1 build code lives

| what | where (GitHub `yeseolee-chem/EDA-ASM`) |
|---|---|
| autodE pilot code (TS search, stereo, references, inputs, SP, label assembly) | this branch `d1-build`, `D1_build/d1_autode_pilot/` |
| validation (V-sets, pre-registration, VALIDATION_REPORT) | this branch, `D1_build/validation/` |
| production run tree — Nurion campaign, Nurion → UBAI port, UBAI production (worker pool, `nurion/worker.pbs`, `main_submit.sh`, `cycle_tools.py`, gates, aggregation, `ubai/` shims and relay, `env_recipe/`) | branch `d1-run` (own history; live copy `/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run`) |
| D1 labels, status, manifest, geometries | branch `d1-dataset`, `D1_build/dataset/` |
| D1X (interior reactions, same pipeline) | branch `d1x`, `analysis/d1x/` (job wrappers: `analysis/d1x/jobs/README.md`) |

Not in git: logs, `*.bak_*`, compiled autodE extensions (`*.so`), per-row scratch/outputs (`/gpfs/tmp_cpu2/...`).
The edits to autodE, EDA-ASM and the run tree that were used on UBAI are kept as diffs in `d1-run:env_recipe/`.
