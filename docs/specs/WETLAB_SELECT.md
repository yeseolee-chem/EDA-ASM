# 실험 후보 선별(배포 모델 → DFT → 시약) — Claude Code 실행 명령서

**목표:** 니트론 [3+2] 실험의 4개 세트(Set 0, Set I, Set S, Set V)를 모두 갖춘 후보 묶음 하나를 찾는다. 배포 모델(pairgnn-share 116f38a)로 니트론 안쪽칸 420반응을 훑어 순위를 매기고, 순위가 높은 계열만 라벨 수준 DFT(D1·D1X와 같은 autodE 사슬)로 확인한 뒤, 통과한 묶음을 정밀 수준(DLPNO-CCSD(T)//ωB97X-D3, 5개 용매)으로 다시 계산한다. 모든 게이트를 통과하면 시약 목록(2D SDF)을 만든다. 시약 구매와 실험은 사용자가 한다. 실험 결과가 오면 미리 정한 검정으로 판정한다(Phase H).

**설계 요약 (계획 문서 "실험 후보 선별 계획", 사용자 승인 2026-12-19 22:02 KST: "정할 것들은 추천 옵션으로"):**
1. **후보 = 묶음 (Y0, YI, 용매 1, 용매 2).** 니트론 10개 X(C-(p-X-페닐)-N-메틸; X = NMe2, OMe, Me, H, F, Cl, CO2Me, CF3, CN, NO2)를 네 세트가 공유한다. Set 0 = 8A(p-Y0-스타이렌) 행, 용매 1. Set I = 8A의 YI 행, 용매 1. Set S = 8B(2-(p-Y0-페닐)노보넨) 행, 용매 1. Set V = Set 0 행을 용매 2에서(DFT만; 모델은 물 기준이라 못 본다).
2. **행 모양.** 한 행 = 한 골격·한 Y·한 TS 라벨, X 10개. 채널 c(strain, inter, solv, barrier)마다 직선 e = a + bσ와 꺾인 선 e = a + bσ + Δb·max(0, σ − σ*)를 맞추고, 꺾임 크기 K = (점들에서) |꺾인 선 − 직선|의 최댓값. σ*는 σp 사이 중점 5개(−0.085, 0.03, 0.145, 0.34, 0.495) 중 Set 0 행이 정하고 묶음 전체에 고정한다.
3. **세트 조건 (kcal/mol).** Set 0: K_strain ≥ 0.5, K_inter ≥ 0.5, 두 Δb 부호 반대, K_barrier ≤ 0.25. Set I: K_barrier ≥ 0.5, 기울기 변화 차이 중 inter 몫 f_inter ≥ 0.7. Set S: K_barrier ≥ 0.5, f_strain ≥ 0.7, barrier Δb 부호가 Set I와 반대. Set V: 용매 2에서 K_barrier ≤ 0.25, 두 용매의 barrier 기울기 차 ≥ 1.0 kcal/mol/σ. 모든 행의 ΔG‡ 폭 ≤ RT ln 288 = 3.36(25 °C에서 반감기 10분–48시간).
4. **깔때기.** 모델 순위(5개 seed 중 4개 통과, 순위만 씀) → G1: 상위 Y0 5개의 Set 0 행을 라벨 수준 DFT로(실패하면 다음 5개 한 번) → G2: 통과한 Y0의 Set I(YI 2개)·Set S 행 → G3: 가장 좋은 묶음을 정밀 수준으로(G3a Set 0을 5개 용매에서, 용매 쌍 선택; G3b Set I·S) → G4: 폭, 주 위치이성질체, 시약 목록. 어느 게이트든 실패하면 STOP하고 시약을 사지 않는다.
5. 결정 전체는 부록 R `DECISIONS.md`(D-1~D-14). 문턱값은 부록 A `wl_common.py`에 있고, Phase A commit 뒤에는 바꾸지 않는다.

**순서:** 0 점검 → A 도구·검사·격자·사전 등록 commit → B 격자 xTB 구조와 토큰 → **STOP 1** → B 계속 → C 모델 예측 → D 순위 → E-1 DFT 실행 트리 → **STOP 2** → E G1 → (E G1 2회차 **STOP 2b**) → **STOP 3** → E G2 → F 정밀 probe → **STOP 4** → F set0·G3a → F sets·G3b·G4·시약 → **STOP 5 보고** → (사용자 실험) → H 판정. 각 Phase의 "확인"이 하나라도 다르면 **STOP**(13절)하고 보고한다. subagent는 쓰지 않는다.

## 1. 규칙

1. **저장소.** 새 worktree `$WT`(브랜치 `wetlab`, `origin/d1x`에서 시작)에서만 작업한다. commit하는 것은 `analysis/wetlab/`(부록 A~R의 파일, `results/`의 작은 결과 파일), `docs/specs/WETLAB_SELECT.md`(이 파일)뿐이다. push는 `git push origin wetlab`만 한다(force 없음). 다른 브랜치·태그를 만들거나 바꾸지 않는다.
2. **읽기만 하는 것:** `$WT`의 `analysis/wetlab/` 밖의 모든 추적 파일, D1X worktree `$WD1X`와 그 작업 폴더(`/gpfs/tmp_cpu2/yeseo1ee/d1x/` 전체, `$XG` 포함), `$D1RUN`, `$PGTOK`, `$PGENV`, `$PGS`(pairgnn-share clone; commit·push하지 않는다). 예외 하나: Phase B의 `f_preflight.py`가 `analysis/d1x/g2/results/F_tol/<tag>.json`을 새로 쓴다(추적 안 됨). B가 끝날 때 `analysis/wetlab/results/B_ftol/`로 옮긴다.
3. **사전 등록.** Phase A의 commit·push(도구, 문턱값, `DECISIONS.md`)는 격자의 모델 예측이나 DFT 값을 하나라도 읽기 전에 한다. 그 뒤 문턱값·방법·선택 규칙을 바꿔야 할 것 같으면 STOP. 도구의 버그(예외, 경로, 형식)는 고쳐도 된다: 고치기 전에 무엇이 왜 틀렸는지 `DECISIONS.md`에 D-15부터 적고, 고친 파일을 commit한다. 고친 뒤 Phase A의 selftest를 다시 돌린다.
4. **클러스터.** python·xtb·CREST·ORCA 실행은 전부 `sbatch --time=48:00:00`. 로그인 노드에서는 git, 파일 복사·편집, 제출, 조회(`squeue`, `sacct`, `sinfo`, `mmlsquota`, `du`, `ls`, `cat`, `sha256sum`)만 한다. 상주 프로세스·sleep 반복 금지. 동시에 실행 10개, 제출(대기 포함, 배열 원소 하나 = 한 칸) 20개 이하. cpu2 QOS는 job당 64코어까지. 사용자의 다른 job(D1XS, label_repeat 등)은 건드리지 않고 남는 자리만 쓴다.
5. **바깥 행동 금지.** 시약 주문, 업체 문의, 메일, 외부 서비스 업로드를 하지 않는다. 시약 목록은 사용자에게 주는 파일일 뿐이다.
6. 숫자는 실행 결과 파일에서만 옮긴다. 참고 문헌은 14절의 목록만 쓰고 DOI를 새로 지어내지 않는다.
7. 각 차례가 job 제출로 끝나면 job 번호를 보고하고 그 차례를 끝낸다(기다리지 않는다). 사용자가 "계속"이라고 하면 다음 확인을 한다.

## 2. 이름

| 이름 | 값 |
|---|---|
| `$WD1X` | `/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x` (D1X worktree. `git worktree add`의 출발점으로만 쓴다) |
| `$WT` | `/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab` (새 worktree, 브랜치 `wetlab`) |
| `$R` | `$WT/analysis/wetlab/results` |
| `$WL` | `/gpfs/tmp_cpu2/yeseo1ee/wetlab` (이번 작업 폴더. 저장소 밖) |
| `$T` | `$WL/tools` (부록 파일 사본과 `SHA256SUMS`) |
| `$WG` | `$WL/g2` (격자 G2 구조와 토큰; D1XG2의 `$XG` 자리) |
| `$WM` | `$WL/model` (토큰 링크, 쌍, 예측) |
| `$WD` | `$WL/dft` (라벨 수준 DFT; analysis/d1x 도구의 `D1X_BASE`. 실행 트리 `$WD/run`, 대기열 `$Q=$WD/scratch/queue`, 작업 `$WD/work`) |
| `$WP` | `$WL/precise` (정밀 계산) |
| `$PGS` | `$WL/pairgnn-share` (GitHub clone, `116f38a` detached. 읽기만) |
| `$PGTOK` | `/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens` (모델의 D1 토큰. 읽기만) |
| `$PGENV` | `/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn` (predict.py 환경. 읽기만) |
| `$XG` | `/gpfs/tmp_cpu2/yeseo1ee/d1x/g2` (D1XG2 결과. 읽기만) |
| `$D1RUN` | `/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run` (D1 실행 트리와 `nurion/env.sh`. 읽기만) |
| `$D1PY` | `/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python` (D1 실행 환경: Python 3.9.5, autodE 1.4.5, RDKit 2024.03) |
| reactot | `source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh && conda activate reactot` |

모든 job 스크립트는 `analysis/wetlab/jobs/wl_env.sh`를 읽어 위 경로와 `D1X_BASE=$WD`, `D1X_RESULTS=$WD/d1x_results`, `PYTHONDONTWRITEBYTECODE=1`을 export한다. 로그는 `$WL/logs/<job 이름>_<번호>.out`.

**python job 꼴:**
```bash
sbatch -p cpu1,cpu2 -J wl_<이름> --export=ALL,ENVN=<reactot|d1|pairgnn>,SDIR=<wetlab|d1x>,SCRIPT=<파일>,ARGS="<인자>" \
       $WT/analysis/wetlab/jobs/wl_py.slurm
```
아래에서 `[reactot] grid.py build`는 ENVN=reactot, SDIR=wetlab, SCRIPT=grid.py, ARGS="build"인 이 꼴을 줄여 쓴 것이다. `[d1 · d1x] collect.py agg`는 ENVN=d1, SDIR=d1x다. 기본 자원은 2코어·16 GB이며, 따로 적은 곳만 `-c`, `--mem`을 더한다. job이 끝나면(`sacct -j <id> -X -n -o State,ExitCode`) 로그를 읽는다.

## 3. Phase 0 — 점검

**0-1 worktree.**
```bash
git -C $WD1X fetch origin
git -C $WD1X ls-remote --heads origin wetlab          # 비어 있어야 한다
test ! -e $WT && git -C $WD1X worktree add -b wetlab $WT origin/d1x
git -C $WT rev-parse HEAD                              # = BASE로 적는다
```
`$WT`가 이미 있거나 원격에 `wetlab`이 있으면 STOP. 아래 파일이 `$WT`에 있어야 한다(없으면 STOP): `analysis/d1x/results/{interior_manifest.csv.gz,labels_d1x.json,geometries_d1x.tar.gz}`, `analysis/d1x/surrogate/results/anchors_d1x.csv`, `analysis/d1_pair/sigma_hansch1991.csv`, `analysis/d1x/{runtree_edit.py,collect.py,refs_cr.py,x_common.py}`, `analysis/d1x/jobs/xrun_setup.slurm`, `analysis/d1x/g2/{m_x.py,f_preflight.py,site_g2r/sitecustomize.py,jobs/gx.slurm,jobs/g2x.slurm}`, `analysis/deploy/{g2_deploy.py,meta_lf.py,feat_lf.py,tokens_lf.py,dep_common.py}`, `gnn3/channels.py`. `sha256sum analysis/d1x/results/interior_manifest.csv.gz` = `5e4c95d972feb71f4806734d2c109be569ad2551d95f6b3244d4c8b405e83c7d`, `analysis/d1x/surrogate/results/anchors_d1x.csv` = `77b7c3d45e6cc595cdfeeec44eaf649bb181a4b65812ebf6dd31a5fa3ef31700`(다르면 STOP).

**0-2 작업 폴더.** `$WL`이 없어야 한다(있으면 STOP). `mkdir -p $WL/logs $WL/env $T`. 이 파일을 `$WL/WETLAB_SELECT.md`로 둔다.

**0-3 pairgnn-share.**
```bash
git clone https://github.com/yeseolee-chem/pairgnn-share $PGS && git -C $PGS checkout --detach 116f38a
git -C $PGS rev-parse HEAD                              # 116f38a로 시작
```
`$PGS`에서 `sha256sum`이 아래와 같아야 한다(다르면 STOP):

| 파일 | sha256 |
|---|---|
| `pipeline/results/model_final/final_seed0.pt` | `0446cc10cd403f97d0a9947ba20831e50fec865dd254fb5403385fa878747310` |
| `pipeline/results/model_final/final_seed1.pt` | `1898034ca3187ac49244e0d128e47a7086ba35f4c35f9d540090e97dc130d1c0` |
| `pipeline/results/model_final/final_seed2.pt` | `e6dd48e1727c803f90c3aed1fcbcb61cf0ca5b387bf5d49a6c9fa3394185229b` |
| `pipeline/results/model_final/final_seed3.pt` | `a769777f1262cee525d904b8f6afa07444dc0b09020f914b74a1295d0e39d24c` |
| `pipeline/results/model_final/final_seed4.pt` | `eece2741516ea8dcaaf93b04fc1706606a86de3b0d7c2e5798db2a2499c239a6` |
| `pipeline/model/scripts/predict.py` | `016238158b6f67d25d46c5767af848b8c4c7e0b6e11cb1b27f9b3decd7c5e991` |
| `pipeline/model/data/reactions.csv` | `add6f7c82dd4a8f6a77aca9436088e644d90e5679170176cda7e3e55909cac3b` |
| `upstream_data/references/X_targets.csv` | `52e433439703feac3c2cbfdaa4572c4647bc130259f6f0142912035f51ac15e5` |
| `upstream_data/dataset/token_manifest.csv` | `f424d12d50f9be0753e9cc43b082b042f47a231809fec498f2ee28c90762018e` |

토큰: `ls $PGTOK | grep -c '\.npz$'`를 적는다(8,617이어야 한다). `token_manifest.csv`의 행 중 `rxn_id` 순으로 1번째, 1001번째, 2001번째, …, 8001번째(9개)의 `sha256`이 `sha256sum $PGTOK/<rxn_id>.npz`와 같아야 한다. 하나라도 다르면 STOP.

**0-4 환경 (job 하나).** 아래를 `$WL/env_check.sh`로 쓰고 `sbatch -p cpu1,cpu2 -J wl_env --output=$WL/logs/%x_%j.out $WL/env_check.sh`:
```bash
#!/bin/bash
source /gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/nurion/env.sh || { echo "env.sh"; exit 2; }
"$D1_PY" -V
"$D1_PY" -c 'import autode, rdkit, pandas; print("autodE", autode.__version__, "RDKit", rdkit.__version__, "pandas", pandas.__version__)'
"$XTB_BIN" --version 2>&1 | grep -m1 -i version
ls -l "$ORCA_BIN"; ls -d "$MPI_ROOT"
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh && conda activate reactot && \
  python -c 'import sys, rdkit, pandas, numpy, scipy, pyarrow, matplotlib; print("reactot", sys.version.split()[0], rdkit.__version__, pandas.__version__, scipy.__version__, pyarrow.__version__, matplotlib.__version__)'
/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python -c 'import torch; print("pairgnn torch", torch.__version__)'
echo "CREST: $(command -v crest) $(ls "$(dirname "$XTB_BIN")" | grep -i '^crest' | tr '\n' ' ')"
sinfo -p cpu1,cpu2 -h -o "%P %c %m %D" | sort -u
```
확인: Python 3.9.5, autodE `1.4.5`, xtb 6.7.1, ORCA 실행 파일과 MPI 폴더, reactot·pairgnn import 성공. 노드 목록에 16코어·96 GB 이상 노드가 있다(정밀 계산 worker 크기).

**0-5 CREST.** 0-4가 CREST를 찾았으면 그 경로를 쓴다. 없으면 사용자 공간에 설치한다(추천 옵션):
```bash
sbatch -p cpu1,cpu2 -J wl_crest --output=$WL/logs/%x_%j.out --wrap "source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh && \
  conda create -y -p $WL/env/crest -c conda-forge crest xtb=6.7.1 && $WL/env/crest/bin/crest --version"
```
설치가 실패하면 STOP. 그다음 `$WL/env/precise_env.sh`를 쓴다(정밀 계산 run.sh가 읽는다):
```bash
# WETLAB_SELECT precise level: ORCA / MPI from the D1 run env, xtb 6.7.1, CREST
source /gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/nurion/env.sh
export CREST_BIN=<0-4 또는 0-5의 crest 경로>
export PATH=$(dirname "$XTB_BIN"):$(dirname "$ORCA_BIN"):$PATH
export OMP_NUM_THREADS=${NC:-16} OMP_STACKSIZE=4G
ulimit -s unlimited 2>/dev/null || true
```
CREST·xtb 판(`crest --version`, `xtb --version`)을 보고에 적는다.

**0-6 대기열과 디스크.** `squeue -u $USER -h | wc -l`, 실행 중 수(`-t R`)를 적고 `free_run = 10 − 실행 중`, `free_submit = 20 − 전체`를 계산한다. `mmlsquota`로 남은 할당량을 적는다. 크기 판단은 B-2(G2 한 행), E-4(DFT 한 행), F-1(probe)에서 잰 값으로 한다.

## 4. Phase A — 도구, 검사, 격자, 사전 등록

**A-1 파일.** 부록 A~Q의 각 파일과 부록 R `DECISIONS.md`를 `$T/<부록 제목의 경로>`에 펜스 안의 내용 그대로 쓴다(마지막 줄 끝 줄바꿈 하나 포함; `mkdir -p $T/jobs` 먼저). 부록 S를 `$T/SHA256SUMS`로 쓰고 `cd $T && sha256sum -c SHA256SUMS` → 18개 모두 OK(아니면 STOP). `mkdir -p $WT/analysis/wetlab/jobs $WT/docs/specs` 후 18개 파일을 같은 상대 경로로 `$WT/analysis/wetlab/`에 복사하고, 이 파일을 `$WT/docs/specs/WETLAB_SELECT.md`로 복사한다.

**A-2 selftest (job 하나, reactot, `-c 4`):**
```bash
sbatch -p cpu1,cpu2 -c 4 --mem=16G -J wl_selftest --output=$WL/logs/%x_%j.out --export=ALL,PYTHONDONTWRITEBYTECODE=1 \
  --wrap "source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh && conda activate reactot && cd $WT/analysis/wetlab && \
          python score.py selftest && python experiment.py selftest && python precise.py selftest && \
          for f in jobs/*; do bash -n \$f || exit 3; done && echo jobs-syntax-ok"
```
확인: `selftest PASS []`(score), `selftest PASS`(experiment; 출력에 Set I Δβ −2.206, Set S +2.137, Set V 기울기 차 −1.420, 음성 대조 실패 True), `selftest PASS`(precise; 실제 D1X 니트론 TS 12개에서 단편 크기와 E/Z가 라벨과 일치), `jobs-syntax-ok`.

**A-3 격자 (`[reactot] grid.py build` → 끝나면 `[reactot] grid.py check`, 그다음 `[reactot] test_precise.py`).** 확인(`$R/A_report.json`):
- `grid_rows` 8A 840, 8B 1680; `cells` 420; `labels` 8A 4, 8B 8; `smoke_ids` `["TX248061", "TX278521"]`
- `anchors_status`: XH unique 2520; HY unique 2420, no stereo match 100; HH unique 2520
- `shared_with_d1x_anchor_map` 5, `a4_differences` `[]`, `stop` `[]`
- check 출력 `A check: outputs unchanged True, rows 2520, stop []`
- `$WG/inputs/`에 `d1x_g2_manifest.csv`(2,520행), `smoke_ids.csv`, `all_ids.csv`, `$WG/prof_empty`, `$WG/g2ref`가 있다.
- `test_precise.py`(가짜 ORCA·CREST 출력으로 정밀 단계 전체): `test_precise PASS`, 8A barrier `159.334583` = 독립 계산, 8B `227.302096`, g3a 선택 (toluene, dmso).

**A-4 DFT 실행 목록 (`[d1] dft_tasks.py install`).** 출력 `{"manifest_rows": 2520, …, "tasks_rows": 0}`. 시험 환경의 `manifest_sha256`은 `9b78cf7350ed712d5dc899163d1a8841767ce76baf5386289639957440e08b77`이었다(다르면 보고에 적는다. STOP은 행 수가 다를 때만).

**A-5 ORCA·CREST smoke.** `[reactot] precise.py smoke inputs` → `$WL/smoke/tasks.txt`. 그다음
```bash
sbatch -p cpu1,cpu2 -J wl_pool_smoke --export=ALL,TASKS=$WL/smoke/tasks.txt $WT/analysis/wetlab/jobs/wl_pool.slurm
```
끝나면 `[reactot] precise.py smoke check`. 확인: exit 0, `$R/P0_smoke.json`의 `stop` `[]`. 즉 5개 용매 SMD 출력의 ε가 0.001 안에서 2.3741, 4.7113, 35.688, 46.826, 32.613이고, `FINAL SINGLE POINT ENERGY` = `Total Energy after SMD CDS correction`, 기체상·DLPNO 계산이 정상 종료하고 T1 진단이 나오며, 제약 CREST(D1X TS TX248152)의 형성 결합 거리 변화 ≤ 0.05 Å. ORCA 판(출력 머리의 `Program Version`)과 물의 ΔG_solv 5개를 보고에 적는다. ORCA가 메모리로 실패하면 `precise.py`의 `MAXCORE`를 낮춰(D-15로 기록) 다시 돈다.

**A-6 commit·push (사전 등록).**
```bash
cd $WT && git add analysis/wetlab docs/specs/WETLAB_SELECT.md
git status --porcelain --untracked-files=all          # analysis/wetlab/, docs/specs/ 밖의 줄이 없어야 한다
git commit -m "wetlab: candidate selection tools, thresholds and decisions (before predictions)"
git push origin wetlab
```
commit을 `A_COMMIT`으로 적는다. 이 commit 뒤에만 B 이후로 간다.

## 5. Phase B — 격자의 xTB 구조(G2)와 토큰 (D1XG2 경로 X-1 그대로)

방법과 코드는 D1XG2(`analysis/d1x/g2/results/REPORT_D1XG2.md`, X-1~X-8)와 같다: `analysis/deploy/g2_deploy.py`(autodE 1.4.5, `XTB2 ALPB(water)`) → `analysis/d1x/g2/m_x.py` → `feat_lf` / `tokens_lf`. 바꾸는 것은 scratch·결과 경로(`DEP_SCRATCH=$WG`, `DEP_RESULTS=$WG/results`, `DEP_G2=$WG/g2ref`)뿐이다(`jobs/wl_g2.slurm`, `jobs/wl_gx.slurm`). DFT 라벨은 열지 않는다.

**B-1 토큰 경로 재현 (먼저).** D1XG2 F-2의 명령을 그대로 쓴다. `sacct -j 1149715 -X -n -o JobName%30,SubmitLine%2000`(D1XG2 F-2 job; 기록이 없으면 D1XS의 `1153847`)으로 sbatch 줄(`--export`의 `PYENV`, `D1PAIR_PHASE`, `DEP_*`)을 얻고, 로그 `/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/<JobName>_<id>.out`에서 `=== ` 줄(자식 명령과 인자)을 읽는다. 둘 다 못 찾으면 STOP.
- 대상: `$XG/g2lf_final`의 `.done` 폴더 중 이름(meta_rxn_id)이 가장 작은 5개. D1XG2 F-1(`analysis/d1x/g2/f1_x.py prep`)과 같은 구조로 `$WG/tokcheck/`를 만든다: `g2lf_final/<5개 폴더의 사본>`, `labels_lf.json`·`input_meta_lf.csv`(`$XG`의 두 파일에서 그 5행만), 빈 `prof_empty/`.
- 같은 명령을 `DEP_SCRATCH=$WG/tokcheck`, `DEP_RESULTS=$WG/tokcheck/results`, `DEP_G2=$WG/g2ref`로(그 밖의 `DEP_*` 경로도 `$XG` → `$WG/tokcheck`) `wl_gx.slurm`으로 돌린다: `cd $WT/analysis/d1_pair && sbatch -p cpu1,cpu2 --cpus-per-task=8 --mem=32G -J wl_tokcheck --export=ALL,PYENV=venv5,D1PAIR_PHASE=F,… ../wetlab/jobs/wl_gx.slurm <자식 명령들을 ' ::: '로 이음>`. `$XG`에는 아무것도 쓰지 않는다(`dep_common.WRITE_OK` = `DEP_SCRATCH`, `DEP_RESULTS`).
- 비교: `[reactot] predict_wl.py tokcheck <tokcheck의 토큰 폴더> $XG/fu2/tokens` → `$R/B_tokcheck.json`, `passes` true(키·모양 같음, 정수 배열 같음, 실수 |차| ≤ 1e-6; D1XG2 X-4). 아니면 STOP.

**B-2 G2 smoke.**
```bash
sbatch -p cpu1,cpu2 --cpus-per-task=8 --mem=32G -J wl_g2_smoke $WT/analysis/wetlab/jobs/wl_g2.slurm \
  $WT/analysis/deploy/g2_deploy.py pool $WG/inputs/smoke_ids.csv 2 4 --manifest $WG/inputs/d1x_g2_manifest.csv --out $WG
```
확인(D1XG2 S와 같음): 두 행의 `result.json`이 있고, `$WG/jobs/<job_id>/inputs.tar.gz`의 모든 ORCA 입력 첫 줄에 `XTB2 ALPB(water)`가 있고 범함수·기저·`CPCM`·`SMD` 단어가 없다. 두 행의 core-h(`result.json`)와 폴더 크기(`du -s $WG/jobs/<job_id> $WG/g2lf_final/<meta_rxn_id>`)를 잰다. 같은 이유의 실패가 2건이면 STOP.

### STOP 1 — G2 비용

보고: 0의 결과(판, CREST 경로, 노드, 대기열, 디스크), A의 확인, B-1, B-2. 예상 계산량 = 2,520행 × 0.92 core-h(D1XG2 평균) ≈ 2,300 core-h와 smoke로 잰 값, 디스크 = 한 행 크기 × 2,520. 사용자가 "계속"이라고 하면 B-3으로 간다.

**B-3 G2 전체.** 64코어 job 6개(반응 16개 × 4코어; D1XG2 X-7):
```bash
for i in 0 1 2 3 4 5; do
  sbatch -p cpu1,cpu2 --cpus-per-task=64 --mem=240G -J wl_g2_$i $WT/analysis/wetlab/jobs/wl_g2.slurm \
    $WT/analysis/deploy/g2_deploy.py pool $WG/inputs/all_ids.csv 16 4 --manifest $WG/inputs/d1x_g2_manifest.csv --out $WG --slice $i 6
done
```
자리(`free_run`)가 모자라면 남은 slice는 `--dependency=afterany:<앞 job>`으로 잇는다. 48 h에 잘린 slice는 같은 명령으로 다시 낸다(끝난 행은 건너뛴다).

**B-4 집계.** 모든 slice가 끝나면 `$WG/g2lf_final/*/.done`과 `.fail_*`를 골격(8A/8B)·실패 이유별로 세어 `$R/B_g2_status.csv`(meta_rxn_id, job_id, core, status, reason)와 `$R/B_report.json`에 쓴다. D1XG2의 nitrone ok 비율 0.89와 나란히 적는다. 남은 행이 있으면 STOP.

**B-5 메타데이터:** `sbatch -p cpu1,cpu2 -J wl_m $WT/analysis/wetlab/jobs/wl_g2.slurm $WT/analysis/d1x/g2/m_x.py run` → `$WG/labels_lf.json`, `$WG/input_meta_lf.csv`, `$WG/results/M_report.json`(문제 0, 14개 DFT 키 NaN 왕복 True). 아니면 STOP.

**B-6 토큰.** B-1의 명령을 이번에는 격자 전체로(입력 `$WG/g2lf_final`, `$WG/labels_lf.json`, `$WG/input_meta_lf.csv`, `$WG/prof_empty`; 출력은 F-2 명령의 경로를 `$XG` → `$WG`로 바꾼 곳: 토큰 `$WG/fu2/tokens/<meta_rxn_id>.npz`) `--cpus-per-task=32 --mem=120G`로 돌린다. 확인: T 게이트(`T_lf_check`) 모두 True, 토큰 수 = G2 ok 수. `analysis/d1x/g2/results/F_tol/`에 새로 생긴 파일을 `$R/B_ftol/`로 옮긴다(`git -C $WT status --porcelain`에서 `analysis/d1x` 줄이 사라져야 한다). 토큰 수와 탈락을 `$R/B_report.json`에 더한다.

## 6. Phase C — 모델 예측

격자 토큰 폴더가 `$WG/fu2/tokens`가 아니면(B-6의 출력 경로) 아래 두 job에 `--export`로 `WL_TOK_GRID=<그 폴더>`를 더한다.
1. `[reactot] predict_wl.py pairs` → `$WM/pairs.csv`, `$WM/tokens/`(링크), `$R/C_pairs.json`. 확인: `stop` 없음(C-1: 격자 id와 축 anchor id가 겹치지 않음). 쌍 수(kind row / XH / HY)와 토큰이 없어 빠진 TS 수를 적는다.
2. `-c 8 --mem=32G [pairgnn] predict_wl.py run` → `$WM/pred/seed0..4.csv`, `ensemble.csv`, `$R/C_pred/`, `$R/C_report.json`. 확인: `stop` `[]`(C-2: 앙상블 = 5개 seed 평균, ≤ 1e-4; 행 수 = 쌍 수).

## 7. Phase D — 순위 (`[reactot] score.py model`)

출력 `$R/D_rows.csv`, `D_bundles.csv`, `D_select.json`, `D_top_rows.png`. 확인: `D_select.json`의 `round1`, `round2`가 서로 다른 Y0 5개씩이고 Y0마다 `per_Y0[Y0].YI`가 2개다. 모델 기준 통과 묶음 수, 경로 전환·불완전으로 빠진 행 수, round1 Y0와 σ*를 보고에 적는다. 그림을 열어 행마다 점 10개(또는 9개)와 꺾인 선이 그려졌는지 본다. 모델은 순위만 정한다(D-6): 통과 묶음이 0개여도 순위대로 G1로 간다.

## 8. Phase E — 라벨 수준 DFT (G1, G2)

D1·D1X의 작업 풀(`nurion/worker.pbs` → `run_task.sh`: ts → stereo → ref → inputs → sp → label)을 `$WD/run`의 사본으로 그대로 돌린다. 경로 말고는 아무것도 바꾸지 않는다(`runtree_edit.py apply`, D1X와 같음).

**E-1 실행 트리:** `sbatch -p cpu1,cpu2 $WT/analysis/wetlab/jobs/wl_setup.slurm`. 확인: `runtree_edit.py check`와 `dft_tasks.py check` 통과, D1 dataset `sha256sum -c` OK, `quota_base.txt` 한 줄. 아니면 STOP.

**E-2 G1 목록:** `[d1] dft_tasks.py g1` → 출력 `G1 round 1: 200 new tasks …; estimate … core-h (D1X nitrone mean …) / … core-h (50.8 per task)`. 시험 환경 값은 5,204 / 10,159 core-h였다(Y0 5개 × X 10 × 라벨 4).

### STOP 2 — G1 비용

보고: B·C·D의 결과(토큰 수, 예측 검사, round1의 Y0 5개와 모델 여유, `D_top_rows.png`), E-1, E-2의 예상 core-h, 대기열. 사용자가 "계속"이라고 하면 E-3.

**E-3 제출.** `sbatch -p cpu1,cpu2 --export=ALL,W_RUN=<free_run − 1, 최대 10> $WT/analysis/wetlab/jobs/wl_cycle.slurm`. cycle은 매 시간 자기 다음 회차를 예약하고 `wl_submit.sh`로 worker(job 이름 `wlw`, 8코어·48 GB·48 h)를 채우며 실행 중 worker에 afterany 후속을 단다(D1X D-27·D-29와 같음; `--exclude=n116`). 멈추려면 `touch $WD/work/M/CYCLE_STOP`.

**E-4 점검** ("계속"마다):
1. 중간 점검(D1X 7-3, D-26과 같은 방법): worker가 50·150·…행에서 쓰는 `$WD/run/results/INTERIM_state.json`의 hits 중 ok 비율 말고 네 조건(같은 사유의 `pipeline` ≥ 3, 만든 라벨 중 게이트 탈락 > 2 %, 재실행 뒤 `infra_fail` > 5 %, 입체 행 중 `stereo_mismatch` > 15 %)이 있으면 `$Q/STOP`과 `CYCLE_STOP`을 쓰고 STOP.
2. 벽시간 절단(D1X D-30): `$Q/failed/<T>`가 빈 파일이고 그 행의 claim 주인 job이 `sacct`에서 `TIMEOUT`이면, 표시를 `$WD/work/M/failed_<T>.walltime_<날짜>`로 옮기고 claim은 둔다(다음 worker가 체크포인트에서 잇는다). `DECISIONS.md`에 한 줄 적는다.
3. 처음 끝난 행 하나의 폴더 크기 × 남은 행 수가 남은 할당량의 80 %를 넘으면 STOP.
4. worker가 시작하자마자 끝나면(`$Q/pbslog/<id>.OU`에 TMP_MIN_GB) 그 노드를 `EXCL`에 더해 cycle을 다시 낸다(D-27).

**E-5 G1 판정** (`$WD/run/d1x_tasks.csv`의 모든 행이 `$Q/done` 또는 `$Q/failed`에 있을 때):
1. `[d1 · d1x] collect.py agg` → `$WD/work/C/agg/{labels_d1.json,d1_status.csv}`
2. `[reactot · d1x] refs_cr.py run` → `$WD/work/R/labels_d1x_cr.json`; R-G1, R-G2(D1X D-10의 판정: key마다 cr2 값 퍼짐 ≤ 0.05 kcal/mol) 통과. 아니면 STOP.
3. `[reactot] dft_tasks.py table` → `$R/E_labels_3ch.csv`, `E_table.json`; `barrier_mismatch` `[]`(3채널 barrier = 라벨 barrier, 1e-6). 아니면 STOP.
4. `[reactot] score.py gate g1` → `$R/E_G1.json`. Y0마다 통과 여부, 지배 라벨 L*, σ*, 여유(margin), 빠진 X를 적는다.
5. 통과한 Y0가 없으면: `[d1] dft_tasks.py g1 --round 2` → **STOP 2b**(같은 꼴의 비용 보고) → "계속"이면 E-3~E-5를 다시. 2회차도 없으면 STOP(후보 없음, 13절).

**E-6 G2 목록:** 먼저 `mkdir -p $WD/work/M/pre_g2 && cp $WD/run/d1x_tasks.csv $R/E_tasks_sha.json $WD/work/M/pre_g2/`(되돌리기용). 그다음 `[d1] dft_tasks.py g2` → 통과한 Y0마다 Set I(YI 2개 × X 10 × 라벨 4)와 Set S(X 10 × 라벨 8) = 160행(YI가 겹치면 그만큼 적다). 출력의 예상 core-h를 적고, Y0별 예상(8A 행 × 26.0, 8B 행 × 43.9 core-h)도 계산해 둔다.

### STOP 3 — G2 비용

보고: `E_G1.json` 요약(통과 Y0, σ*, 여유, 실패 이유), G1의 실제 core-h(`E_table.json` `core_h_sum`)와 class 표, E-6의 예상 core-h(전체와 Y0별). 사용자가 "계속"이면 그대로 E-3(cycle 제출)으로 간다. "계속 N"이면 `pre_g2`의 두 파일을 제자리로 되돌린 뒤 `[d1] dft_tasks.py g2 --top N`(G1 순서의 앞 N개 Y0만)으로 다시 만들고 E-3으로 간다.

**E-7 G2 판정:** E-5의 1~3을 다시 한 뒤 `[reactot] score.py gate g2` → `$R/E_G2.json`(통과 묶음을 가장 약한 여유 순으로). 통과 묶음이 없으면 STOP(후보 없음).

**E-8 commit·push:** `$R`의 새 파일(`E_*.json`, `E_labels_3ch.csv`, `B_*`, `C_*`, `D_*`)을 commit("wetlab: model screen and label-level DFT gates")하고 push한다.

## 9. Phase F — 정밀 수준 (G3, G4)

대상은 `E_G2.json`의 첫 묶음(`--bundle 0`). 계산 단계마다 같은 순서를 밟는다: `[reactot] precise.py <단계> --plan <이름>`이 계산 폴더와 `$WP/tasks/<이름>_<단계>.txt`를 만들고, worker를 낸다:
```bash
N=$(wc -l < $WP/tasks/<이름>_<단계>.txt); K=<min(N, free_run)>
sbatch -p cpu1,cpu2 --array=1-$K%$K -J wl_pool --export=ALL,TASKS=$WP/tasks/<이름>_<단계>.txt $WT/analysis/wetlab/jobs/wl_pool.slurm
```
worker(16코어·96 GB)는 목록의 계산을 하나씩 claim해 돌린다. "계속"마다 `[reactot] precise.py status --plan <이름>`으로 상태와 core-h를 보고, 벽시간에 잘린 계산은 `precise.py reset --plan <이름>` 뒤 같은 목록으로 worker를 다시 낸다(3회까지; 그 뒤에도 잘리면 STOP). 단계 순서: `crest` → (모두 끝나면) `opt` → `sp` → `assemble`. `opt`·`sp`가 "not done"으로 STOP을 내면 앞 단계가 덜 끝난 것이다(기다린다). 실패(`.fail`)는 다시 돌리지 않고 `checks/<이름>_sp.json`의 탈락 이유로 센다.

**F-1 probe.** `[reactot] precise.py plan probe` → (8A, Ph, Y0)와 (8B, Ph, Y0), 톨루엔. 위 순서로 끝까지 돌리고 `precise.py assemble --plan probe`, `precise.py cost --plan probe` → `$R/F_probe.json`, `F_cost_probe.json`. 진행 중 `status`의 core-h 합이 3,000을 넘으면 `touch $WP/STOP`(worker가 새 계산을 잡지 않는다) 후 STOP 4로 간다.

### STOP 4 — 정밀 비용

보고: probe 두 반응의 TS 시드 수, 콘포머 수, 단계별 core-h, 탈락 이유(`checks/probe_sp.json`), 두 반응의 ΔG‡와 채널(strain, inter, solv, rest), 라벨 수준과의 차, `all − same`(니트론 E/Z), `F_cost_probe.json`의 추정(set0 5개 용매 50반응, Set I 10, Set S 10, 반응물 107개 종·용매)과 디스크. 사용자가 "계속"이면 `$WP/STOP`을 지우고 F-2.

**F-2 Set 0, 5개 용매:** `plan set0` → crest → opt → sp → `assemble --plan set0` → `[reactot] precise.py gate g3a` → `$R/F_G3a.json`. 확인: `passes` true이면 `chosen`의 (용매 1, 용매 2)를 적는다. false이면 STOP(용매별 Set 0 통과 여부와 가장 약한 조건을 보고; 다음 묶음으로 갈지는 사용자가 정한다).

**F-3 Set I·S, 용매 1:** `plan sets --solvent <용매 1>` → crest → opt → sp → `assemble --plan sets` → `gate g3b` → `$R/F_G3b.json`. false이면 STOP.

**F-4 G4와 시약:** `gate g4` → `$R/F_G4.json`(행마다 폭 ≤ 3.36, 주 위치이성질체 하나, X별 반감기). false이면 STOP. `[reactot] precise.py reagents` → `$R/G_reagents.sdf`(2D), `G_reagents.csv`. 열어서 니트론 10개(Z와 E 표기, 알데하이드 전구체), 스타이렌 2개(Y0, YI), 노보넨 1개, MeNHOH·HCl이 있는지 본다.

**F-5 commit·push:** `$R/F_*`, `G_reagents.*`, `REPORT_WETLAB.md`(12절)를 commit("wetlab: precise-level gates and reagent list")하고 push한다.

### STOP 5 — 최종 보고

12절의 보고를 하고 멈춘다. 시약 구매와 실험은 사용자가 정한다.

## 10. Phase H — 실험 판정 (사용자가 측정값을 준 뒤)

사용자가 `$R/H_kinetics.csv`(열 `set`(0/I/S/V), `X`, `T_K`, `k`(M⁻¹ s⁻¹), 선택 `k_se`; 반복 측정은 여러 행)를 주면 `[reactot] experiment.py fit` → `$R/H_experiment.json`, `H_sets.png`. 판정(D-13)은 σ*를 G1 값으로 고정하고 바꾸지 않는다. 세트별 Δβ와 95 % 구간, 통과 여부, Muggeo 추정 꺾임 위치(참고), 그림을 보고하고 commit·push한다.

## 11. 실패와 예외 처리 요약

| 상황 | 처리 |
|---|---|
| G2(xTB)가 한 TS에서 실패 | 그 TS는 토큰이 없어 모델 행에서 빠진다(점 9개까지 허용, 그 아래면 그 행 불완전) |
| 라벨 수준 DFT 한 행 실패(no_ts 등) | 다시 돌리지 않는다. L*가 9개 X 미만이면 그 행 실패(`incomplete`) |
| 벽시간 절단 | E-4 2(라벨 수준), `precise.py reset`(정밀) |
| 정밀 TS 콘포머가 검사 탈락 | 그 콘포머만 빠진다. 한 반응의 TS가 모두 빠지면 `assemble`이 그 반응을 빈 칸으로 둔다 → 그 행 불완전 → 게이트 실패 → STOP |
| `all − same` > 0.2 kcal/mol | `assemble`이 STOP을 낸다. 반응·값을 보고(니트론 E/Z 상호 변환이 중요한 계라는 뜻) |

## 12. 보고 (한국어, `$R/REPORT_WETLAB.md`에도 같은 내용)

1. 실행 요약: BASE, A_COMMIT, 마지막 push, 기간, Phase별 job 번호와 core-h(G2, 라벨 수준 G1·G2, 정밀 probe·set0·sets), 판(autodE, xtb, CREST, ORCA)
2. 격자와 토큰: A의 숫자, G2 ok(8A/8B), 토큰 수, B-1 재현
3. 모델 순위: 통과 묶음 수, round1·round2 Y0, 상위 5개 묶음의 seed 여유와 σ*
4. G1·G2 표: Y0(·YI)마다 class 수, L*, σ*, K(채널별), f, 여유, 통과/실패 이유
5. 정밀 수준: 반응마다 ΔG‡_eff와 채널, 라벨 수준과의 차, 니트론 기준 이성질체, TS 콘포머 수와 탈락 이유; G3a 용매별 표와 고른 쌍; G3b의 K, f, 부호; G4 폭·위치이성질체·반감기
6. 최종 묶음 (Y0, YI, 용매 1, 용매 2, σ*)과 예측: Set마다 ΔG‡ 행과 예상 Δβ(= −Δb_barrier / (RT ln 10))
7. 시약 목록(`G_reagents.csv`)과 사용자 확인 사항: 노보넨 합성 경로(검증된 1차 문헌을 이 지시서가 정하지 않았다), 니트론 E/Z를 NMR(NOE)로 확인, 용해도, 분석법(NMR 적분, 과량 알켄 유사 1차 조건)
8. 정해진 꼴과 다르게 한 것(DECISIONS D-15부터)과 그 이유(없으면 없다고)

## 13. STOP 목록

- 0: worktree·원격 브랜치가 이미 있다, 필요한 파일·sha256이 다르다, `$WL`이 이미 있다, pairgnn-share 파일·토큰 sha256이 다르다, 환경 판이 다르다, CREST 설치 실패.
- A: SHA256SUMS 불일치, selftest 실패, 격자 숫자가 다르다, smoke 실패.
- B: 토큰 경로 재현 실패, smoke 같은 이유 실패 2건, 끝나지 않은 G2 행, m_x 문제, T 게이트 실패.
- C: C-1, C-2 실패.
- E: 실행 트리 검사 실패, 중간 점검 hit, 디스크 부족, R-G1·R-G2·barrier 일치 실패, G1 두 회차 모두 통과 없음, G2 통과 없음.
- F: 벽시간 절단 3회, probe 비용 상한, `all − same` 초과, G3a·G3b·G4 실패.
- 언제든: 문턱값·방법·선택 규칙을 바꿔야 함, 읽기 전용 경로를 고쳐야 함, force push가 필요함.

STOP하면 그 자리에서 멈추고, 무엇이 어긋났는지(파일·줄·값)와 선택지를 적어 보고한다. 계산 job 취소는 위에 쓴 경우 말고는 사용자가 정한다.

## 14. 참고 문헌 (DOI 확인됨; 이 목록만 쓴다)

| 쓰는 곳 | 문헌 |
|---|---|
| σp 값 | Hansch, Leo, Taft 1991, Chem. Rev., doi:10.1021/cr00002a004 |
| 활성화 변형 모델(strain/interaction) | Bickelhaupt & Houk 2017, Angew. Chem. Int. Ed., doi:10.1002/anie.201701486 |
| 라벨 수준 TS 탐색 | Young et al. 2021, Angew. Chem. Int. Ed. (autodE), doi:10.1002/anie.202011941 |
| G2, CREST 에너지 | Bannwarth, Ehlert, Grimme 2019, J. Chem. Theory Comput. (GFN2-xTB), doi:10.1021/acs.jctc.8b01176 |
| xTB 용매 | Ehlert, Stahn, Spicher, Grimme 2021, J. Chem. Theory Comput. (ALPB), doi:10.1021/acs.jctc.1c00471 |
| 콘포머 | Pracht, Bohle, Grimme 2020, Phys. Chem. Chem. Phys. (CREST), doi:10.1039/C9CP06869D |
| 범함수 | Lin, Li, Mao, Chai 2013, J. Chem. Theory Comput. (ωB97X-D3), doi:10.1021/ct300715s |
| 기저 | Weigend & Ahlrichs 2005, Phys. Chem. Chem. Phys. (def2), doi:10.1039/b508541a |
| 보조 기저 | Weigend 2006, Phys. Chem. Chem. Phys. (def2/J), doi:10.1039/b515623h |
| RIJCOSX | Neese, Wennmohs, Hansen, Becker 2009, Chem. Phys., doi:10.1016/j.chemphys.2008.10.036 |
| 용매 모델 | Marenich, Cramer, Truhlar 2009, J. Phys. Chem. B (SMD), doi:10.1021/jp810292n |
| 결합 클러스터 | Riplinger & Neese 2013, J. Chem. Phys. (DLPNO-CCSD(T)), doi:10.1063/1.4773581 |
| ORCA | Neese 2022, WIREs Comput. Mol. Sci., doi:10.1002/wcms.1606 |
| 열 보정 | Grimme 2012, Chem. Eur. J. (quasi-RRHO), doi:10.1002/chem.201200497 |
| 공유 반지름(단편 판정) | Cordero et al. 2008, Dalton Trans., doi:10.1039/b801115j |
| 속도 상수 | Eyring 1935, J. Chem. Phys., doi:10.1063/1.1749604 |
| 꺾임 위치 추정(참고) | Muggeo 2003, Stat. Med., doi:10.1002/sim.1545 |
| 니트론 E/Z | Bjørgo, Boyd, Neill, Jennings 1977, J. Chem. Soc. Perkin Trans. 1, doi:10.1039/P19770000254 |
| 니트론 합성 | Yavuz et al. 2011, Molecules, doi:10.3390/molecules16086677 |

## 부록

부록 A~R은 저장소의 `analysis/wetlab/` 아래에 들어갈 파일이다. 각 파일을 `$T/<제목의 경로>`에 펜스 안의 내용 그대로 쓴다(마지막 줄 끝의 줄바꿈 하나 포함; `mkdir -p $T/jobs` 먼저). 다 쓴 뒤 `cd $T && sha256sum -c SHA256SUMS`(부록 S).

### 부록 A. paths, design, thresholds, helpers — `analysis/wetlab/wl_common.py`

`````python
"""wl_common.py - WETLAB_SELECT: paths, the design (X, Y, sigma_p, sigma* grid), thresholds and small helpers.

Standard library + numpy/pandas only. Every path can be overridden by an environment variable of the same name
(WL_BASE, WL_RESULTS, WL_PGS, ...); the defaults are the cluster paths of the instruction file.
The thresholds below are the user-approved defaults of the plan (2026-12-19) and are fixed before any model
prediction or DFT value of the grid is read (Phase A commit).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                      # analysis/wetlab
REPO = HERE.parents[1]
RES = Path(os.environ.get("WL_RESULTS", HERE / "results"))

# ------------------------------------------------------------------ roots (scratch; never inside the repository)
WL = Path(os.environ.get("WL_BASE", "/gpfs/tmp_cpu2/yeseo1ee/wetlab"))
WG = Path(os.environ.get("WL_G2", WL / "g2"))                # xTB G2 + tokens (route X-1), = DEP_SCRATCH there
WD = Path(os.environ.get("WL_DFT", WL / "dft"))              # label-level DFT, = D1X_BASE for analysis/d1x tools
WM = Path(os.environ.get("WL_MODEL", WL / "model"))          # token links, pairs, predictions
WP = Path(os.environ.get("WL_PRECISE", WL / "precise"))      # precise DFT
PGS = Path(os.environ.get("WL_PGS", WL / "pairgnn-share"))   # pairgnn-share checkout (files checked in Phase 0)
PGTOK = Path(os.environ.get("WL_PGTOK", "/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens"))   # the model's D1 tokens
XG = Path(os.environ.get("WL_XG", "/gpfs/tmp_cpu2/yeseo1ee/d1x/g2"))                     # D1XG2 scratch (read only)
SIGMA_CSV = REPO / "analysis" / "d1_pair" / "sigma_hansch1991.csv"                      # Hansch, Leo, Taft 1991

# ------------------------------------------------------------------ design
CORES = {"8A": "nitrone/A", "8B": "nitrone/B"}             # 8A nitrone + p-Y-styrene, 8B nitrone + 2-(p-Y-phenyl)norbornene
X_LABELS = ["p-NMe2", "p-OMe", "p-Me", "Ph", "p-F", "p-Cl", "p-CO2Me", "p-CF3", "p-CN", "p-NO2"]   # R1 (nitrone C-aryl)
Y_PARA = ["p-Ac", "p-Bn", "p-Br", "p-CF3", "p-CHO", "p-CN", "p-CO2Me", "p-Cl", "p-F", "p-Me", "p-NH2", "p-NMe2",
          "p-NO2", "p-OH", "p-OMe", "p-Ph", "p-SMe", "p-SiMe3", "p-Ts", "p-tBu"]
Y_LABELS = Y_PARA + ["Ph"]                                   # R2 (alkene aryl); Ph = unsubstituted phenyl (Y = H)
REF_ORDER = ["Ph", "p-Me", "p-F", "p-OMe", "p-Cl", "p-CO2Me", "p-CF3", "p-CN", "p-NMe2", "p-NO2"]  # row reference
EXPECTED = {"8A": 840, "8B": 1680, "cells": 420}
TS_ID = re.compile(r"^(?P<cell>.+)_(?P<r>r\d)(?:_(?P<face>exo|endo))?_(?P<s>s\d+)$")

# ------------------------------------------------------------------ thresholds (plan defaults, approved 2026-12-19)
TAU_K = 0.5          # kcal/mol: Set 0, kink size K of strain and of inter
TAU_S = 0.25         # kcal/mol: "straight" barrier (Set 0, Set V)
TAU_B = 0.5          # kcal/mol: barrier kink of Set I and Set S (0.37 log k at 25 C)
TAU_V = 1.0          # kcal/mol per sigma: barrier slope difference solvent 1 vs solvent 2
F_MIN = 0.7          # share of the slope-change difference carried by the knob channel (Set I inter, Set S strain)
DOM_WINDOW = 3.6     # kcal/mol: 2 x interior barrier MAE 1.818 (D1XS primary, lam max): labels that may dominate
SEEDS = 5
SEED_PASS = 4        # a bundle passes the model screen if >= 4 of the 5 seed networks pass
N_Y0, N_YI = 5, 2
PRECISE_WINDOW = 4.0  # kcal/mol: label-level TS within this of the lowest label of the reaction go to the precise level
T_K = 298.15
SOLVENTS = ["toluene", "chloroform", "acetonitrile", "dmso", "methanol"]   # ORCA SMD names (Phase 0 P-0 checks them)
ALPB = {"toluene": "toluene", "chloroform": "chcl3", "acetonitrile": "acetonitrile", "dmso": "dmso",
        "methanol": "methanol"}                                              # xtb / CREST ALPB names
SMD_EPS = {"toluene": 2.3741, "chloroform": 4.7113, "acetonitrile": 35.688, "dmso": 46.826, "methanol": 32.613}

# ------------------------------------------------------------------ physical constants (CODATA 2018)
KB = 1.380649e-23
H = 6.62607015e-34
NA = 6.02214076e23
C_CM = 2.99792458e10
R_KCAL = 8.314462618 / 4184.0                                # kcal/(mol K)
HARTREE_KCAL = 627.5094740631
AMU = 1.66053906660e-27
P_STD = 101325.0


def rt(T=T_K):
    return R_KCAL * T


def spread_max(T=T_K):
    """Largest row spread of dG++ that keeps every half-life inside 10 min .. 48 h at one temperature: RT ln(288)."""
    return rt(T) * math.log(48 * 60 / 10)


def sigma_table():
    """{X label: sigma_p} for the 10 nitrones (Ph -> H). Reads analysis/d1_pair/sigma_hansch1991.csv."""
    import pandas as pd
    s = pd.read_csv(SIGMA_CSV).set_index("X").sigma_p
    return {x: float(s["H" if x == "Ph" else x.split("-", 1)[1]]) for x in X_LABELS}


def sigma_star_grid(sig=None):
    """Midpoints between neighbouring sigma_p values with >= 3 nitrones on each side (5 values)."""
    sig = sig or sigma_table()
    xs = sorted(set(sig.values()))
    out = []
    for a, b in zip(xs, xs[1:]):
        p = round((a + b) / 2, 6)
        if sum(v < p for v in sig.values()) >= 3 and sum(v > p for v in sig.values()) >= 3:
            out.append(p)
    return out


def label_of(ts_id: str) -> str:
    """'NI8-B_Ph_p-Cl_r1_exo_s1' -> 'r1_exo_s1' (regio, face, stereo index: the TS label shared along a row)."""
    m = TS_ID.match(ts_id)
    return "_".join(v for v in (m["r"], m["face"], m["s"]) if v)


def sha256(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def guard(path) -> Path:
    """Writes are allowed only under $WL and analysis/wetlab/results."""
    q = Path(os.path.abspath(path))
    for r in (WL, RES):
        if q == r or r in q.parents:
            return q
    raise SystemExit(f"STOP: write outside {WL} / {RES}: {q}")


def write_atomic(path, data) -> Path:
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    if callable(data):
        os.close(fd)
        data(tmp)
    else:
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)
    return path


def write_json(path, obj) -> Path:
    return write_atomic(path, json.dumps(obj, indent=1, default=str, allow_nan=True) + "\n")


def write_csv(path, df) -> Path:
    return write_atomic(path, lambda p: df.to_csv(p, index=False))


def read_json(path):
    return json.loads(Path(path).read_text())
`````

### 부록 B. nitrone interior grid, G2 inputs, axis anchors — `analysis/wetlab/grid.py`

`````python
#!/usr/bin/env python3
"""grid.py - WETLAB_SELECT Phase A: the nitrone interior grid, its G2 inputs and its axis anchors.

    python grid.py build     # reactot env (rdkit, pandas): results/A_grid.csv, results/A_anchors.csv, results/A_report.json,
                             #   $WG/inputs/{d1x_g2_manifest.csv, smoke_ids.csv, all_ids.csv}, $WG/prof_empty, $WG/g2ref links
    python grid.py check     # the same numbers again from the written files (exit 3 = STOP)

Grid = rows of analysis/d1x/results/interior_manifest.csv.gz (D1X enumeration, unchanged) with core 8A or 8B,
R1 in the 10 experimental nitrones (p-X-phenyl, X = NMe2 OMe Me H F Cl CO2Me CF3 CN NO2; Ph = X = H) and R2 in the
21 alkene aryls (20 p-Y + Ph). Expected: 8A 840 TS rows, 8B 1680, 420 cells (210 per core).

G2 manifest = the grid rows, every column verbatim except kind D1X -> D1 (as D1XG2 l_x.py; g2_deploy.check_manifest
accepts kind D1 only). File name d1x_g2_manifest.csv because analysis/d1x/g2/m_x.py reads that name under DEP_SCRATCH.
smoke_ids = the first job of each core in job_id order.

Anchors (D1X rule, analysis/d1x/surrogate/anchor_map.py, re-implemented line by line for all grid rows because that
script is locked to the pre-registered D1X rows): for interior row i = (X, Y) the anchors are D1 reactions of the cells
(X, H), (H, Y), (H, H) of the same core whose product is a chirality-aware substructure of i's product (mirror image
allowed); one hit = unique, several = the one with i's regio index if exactly one, else ambiguous; only reactions of
the model data set count. Check A-4: for the grid rows that are also D1X pre-registered rows, the result equals
analysis/d1x/surrogate/results/anchors_d1x.csv (status and rxn columns).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

IM = W.REPO / "analysis" / "d1x" / "results" / "interior_manifest.csv.gz"
D1X_ANCHORS = W.REPO / "analysis" / "d1x" / "surrogate" / "results" / "anchors_d1x.csv"
G2R = Path(os.environ.get("WL_G2R", "/gpfs/tmp_cpu2/yeseo1ee/g2r"))
ANCHORS = ("XH", "HY", "HH")


def mirror(m):
    from rdkit import Chem
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return m


def grid_rows(im: pd.DataFrame) -> pd.DataFrame:
    g = im[im.core.isin(list(W.CORES)) & im.R1.isin(W.X_LABELS) & im.R2.isin(W.Y_LABELS)].copy()
    g["label"] = [W.label_of(t) for t in g.ts_id]
    return g.sort_values("job_id").reset_index(drop=True)


def anchor_table(g: pd.DataFrame, d1: pd.DataFrame, dataset_ids: set) -> pd.DataFrame:
    """= anchor_map.py main(), the 'anchor' rule, on the given rows."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    d1 = d1.copy()
    d1["cell"] = [W.TS_ID.match(t)["cell"] for t in d1.ts_id]
    d1["r"] = [W.TS_ID.match(t)["r"] for t in d1.ts_id]
    d1["in_dataset"] = d1.rxn_id.isin(dataset_ids)
    by_cell = {c: x for c, x in d1.groupby("cell")}
    mols = {}

    def mol(s):
        if s not in mols:
            mols[s] = Chem.MolFromSmiles(s)
        return mols[s]

    def anchor(target, cell, regio):
        x = by_cell.get(cell)
        if x is None:
            return "no D1 row", None
        x = x[x.in_dataset]
        if not len(x):
            return "not in dataset", None
        t = mol(target)
        hits = [(int(rid), r) for rid, r, ps in zip(x.rxn_id, x.r, x.product_smiles)
                if t.HasSubstructMatch(mol(ps), useChirality=True)
                or t.HasSubstructMatch(mirror(mol(ps)), useChirality=True)]
        if len(hits) == 1:
            return "unique", hits[0][0]
        if not hits:
            return "no stereo match", None
        same = [rid for rid, r in hits if r == regio]
        return ("regio tie-break", same[0]) if len(same) == 1 else ("ambiguous", None)

    out = []
    for r in g.itertuples():
        regio = W.TS_ID.match(r.ts_id)["r"]
        rec = dict(job_id=r.job_id, meta_rxn_id=int(r.meta_rxn_id), core=r.core, R1=r.R1, R2=r.R2, label=r.label,
                   ts_id=r.ts_id)
        for v in ANCHORS:
            st, rid = anchor(r.product_smiles, getattr(r, f"d1_cell_{v}"), regio)
            rec[f"status_{v}"], rec[f"rxn_{v}"] = st, rid
        out.append(rec)
    res = pd.DataFrame(out)
    for v in ANCHORS:
        res[f"rxn_{v}"] = res[f"rxn_{v}"].astype("Int64")
    res["n_axis_anchors"] = res[["rxn_XH", "rxn_HY"]].notna().sum(axis=1)
    return res


def cmd_build() -> int:
    t0 = time.time()
    im = pd.read_csv(IM, keep_default_na=False, dtype=str)
    g = grid_rows(im)
    stop = []
    n = g.core.value_counts().to_dict()
    cells = g.cell_id.nunique()
    if n.get("8A") != W.EXPECTED["8A"] or n.get("8B") != W.EXPECTED["8B"] or cells != W.EXPECTED["cells"]:
        stop.append(f"A-1 grid rows {n} cells {cells} != expected {W.EXPECTED}")
    full = g.groupby(["core", "R2", "label"]).R1.nunique()
    if (full != len(W.X_LABELS)).any():
        stop.append(f"A-1 rows (core, Y, label) without all 10 X: {int((full != 10).sum())}")
    if (g.kind != "D1X").any():
        stop.append("A-1 kind != D1X in the grid rows")
    W.write_csv(W.RES / "A_grid.csv", g)

    # ---- G2 inputs (route X-1, as D1XG2 l_x.py)
    m2 = g.drop(columns=["label"]).copy()
    m2["kind"] = "D1"
    inp = W.WG / "inputs"
    W.write_csv(inp / "d1x_g2_manifest.csv", m2)
    smoke = g.groupby("core").job_id.min().sort_values()
    W.write_csv(inp / "smoke_ids.csv", pd.DataFrame({"job_id": smoke.tolist()}))
    W.write_csv(inp / "all_ids.csv", pd.DataFrame({"job_id": g.job_id.tolist()}))
    W.guard(W.WG / "prof_empty").mkdir(parents=True, exist_ok=True)
    if any((W.WG / "prof_empty").iterdir()):
        stop.append("A-2 $WG/prof_empty is not empty")
    ref = W.guard(W.WG / "g2ref")
    ref.mkdir(parents=True, exist_ok=True)
    links = {ref / "ts_templates": G2R / "ts_templates", ref / "X182_d1_g2.parquet": G2R / "lf" / "X182_lf.parquet"}
    for link, target in links.items():
        if not target.exists():
            stop.append(f"A-2 link target missing: {target}")
        elif not link.is_symlink():
            link.symlink_to(target)
        elif os.readlink(link) != str(target):
            stop.append(f"A-2 {link} points to {os.readlink(link)}, not {target}")

    # ---- anchors
    d1 = pd.read_csv(W.PGS / "upstream_data" / "references" / "X_targets.csv")
    ds = set(pd.read_csv(W.PGS / "pipeline" / "model" / "data" / "reactions.csv", usecols=["rxn_id"]).rxn_id)
    anc = anchor_table(g, d1, ds)
    W.write_csv(W.RES / "A_anchors.csv", anc)
    # A-4 identical to the D1X anchor map on the shared rows
    ref_a = pd.read_csv(D1X_ANCHORS, skiprows=1)                 # line 1 is the provenance note
    both = anc.merge(ref_a, on="job_id", suffixes=("", "_d1x"))
    diff = []
    for v in ANCHORS:
        a = pd.Series([str(int(x)) if pd.notna(x) else "NA" for x in both[f"rxn_{v}"]], index=both.index)
        b = pd.Series([str(int(x)) if pd.notna(x) else "NA" for x in both[f"rxn_{v}_d1x"]], index=both.index)
        diff += both.loc[(a != b) | (both[f"status_{v}"] != both[f"status_{v}_d1x"]), "job_id"].tolist()
    if diff:
        stop.append(f"A-4 anchors differ from anchors_d1x.csv on {sorted(set(diff))[:10]}")
    st = {v: anc[f"status_{v}"].value_counts().to_dict() for v in ANCHORS}
    rep = dict(spec="WETLAB_SELECT Phase A", grid_rows=n, cells=cells, labels=g.groupby("core").label.nunique().to_dict(),
               smoke_ids=smoke.tolist(), anchors_status=st,
               n_axis_anchors=anc.n_axis_anchors.value_counts().sort_index().to_dict(),
               shared_with_d1x_anchor_map=len(both), a4_differences=sorted(set(diff)),
               inputs={str(p): W.sha256(p) for p in (IM, W.PGS / "upstream_data" / "references" / "X_targets.csv",
                                                      W.PGS / "pipeline" / "model" / "data" / "reactions.csv", D1X_ANCHORS)},
               outputs={str(p): W.sha256(p) for p in (W.RES / "A_grid.csv", W.RES / "A_anchors.csv",
                                                       inp / "d1x_g2_manifest.csv", inp / "smoke_ids.csv", inp / "all_ids.csv")},
               stop=stop, seconds=round(time.time() - t0, 1))
    W.write_json(W.RES / "A_report.json", rep)
    print(json.dumps({k: rep[k] for k in ("grid_rows", "cells", "labels", "smoke_ids", "n_axis_anchors",
                                          "shared_with_d1x_anchor_map", "stop")}, default=str))
    return 3 if stop else 0


def cmd_check() -> int:
    rep = W.read_json(W.RES / "A_report.json")
    bad = [p for p, s in rep["outputs"].items() if W.sha256(p) != s]
    g = pd.read_csv(W.RES / "A_grid.csv", keep_default_na=False, dtype=str)
    ok = not bad and not rep["stop"] and len(g) == W.EXPECTED["8A"] + W.EXPECTED["8B"]
    print(f"A check: outputs unchanged {not bad}, rows {len(g)}, stop {rep['stop']}")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit({"build": cmd_build, "check": cmd_check}[sys.argv[1]]())
`````

### 부록 C. pairs, token links, deployed-model predictions, token check — `analysis/wetlab/predict_wl.py`

`````python
#!/usr/bin/env python3
"""predict_wl.py - WETLAB_SELECT Phase C: pairs, token folder and the deployed model's predictions.

    python predict_wl.py pairs   # reactot env: $WM/pairs.csv, $WM/tokens/ (links), results/C_pairs.json
    python predict_wl.py tokcheck NEW_DIR REF_DIR   # Phase B-1: tokens rebuilt here vs D1XG2 tokens -> results/B_tokcheck.json
    python predict_wl.py run     # pairgnn env (pairgnn-share predict.py, unchanged): $WM/pred/seed0..4.csv, ensemble.csv,
                                 #   copies in results/C_pred/, results/C_report.json

Pairs (i, j) for pipeline/model/scripts/predict.py (y_ij = y_i - y_j; strain, inter, solv, barrier in kcal/mol):
  kind row : i = grid TS (X, Y, label), j = the reference TS of the same row (core, Y, label): X = Ph if its token
             exists, else the first X of wl_common.REF_ORDER with a token. These give the row shapes e_c(sigma).
  kind XH / HY : i = grid TS, j = its axis anchor (A_anchors.csv) if the anchor's token is in the model's token folder.
             These give absolute barriers (anchor DFT label + y_ij) for the dominance rule of score.py.
Token folder $WM/tokens = links to $WG/fu2/tokens/<meta_rxn_id>.npz (grid, made in Phase B) and to the model's
own tokens $PGTOK/<rxn_id>.npz (anchors). Predictions: one predict.py call per seed file (final_seed<k>.pt) and one
with all five (ensemble). Nothing of pairgnn-share is changed or copied.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

TOK_GRID = Path(os.environ.get("WL_TOK_GRID", W.WG / "fu2" / "tokens"))
PREDICT = W.PGS / "pipeline" / "model" / "scripts" / "predict.py"
MODELS = W.PGS / "pipeline" / "results" / "model_final"


def cmd_pairs() -> int:
    g = pd.read_csv(W.RES / "A_grid.csv", keep_default_na=False, dtype=str)
    anc = pd.read_csv(W.RES / "A_anchors.csv", dtype={"rxn_XH": "Int64", "rxn_HY": "Int64", "rxn_HH": "Int64"})
    have = {int(p.stem) for p in TOK_GRID.glob("*.npz")}
    g["meta_rxn_id"] = g.meta_rxn_id.astype(int)
    g["tok"] = g.meta_rxn_id.isin(have)
    rows, refs = [], {}
    for (core, y, lab), r in g.groupby(["core", "R2", "label"]):
        tok = dict(zip(r.R1, zip(r.meta_rxn_id, r.tok)))
        ref = next((x for x in W.REF_ORDER if tok.get(x, (0, False))[1]), None)
        refs[(core, y, lab)] = ref
        if ref is None:
            continue
        for x in W.X_LABELS:
            if x != ref and tok.get(x, (0, False))[1]:
                rows.append(dict(i_rxn=tok[x][0], j_rxn=tok[ref][0], kind="row", core=core, Y=y, label=lab, X=x, ref_X=ref))
    pg = {int(p.stem) for p in W.PGTOK.glob("*.npz")}
    m = anc.merge(g[["job_id", "tok"]], on="job_id")
    for v in ("XH", "HY"):
        sub = m[m.tok & m[f"rxn_{v}"].notna()]
        for r in sub.itertuples():
            j = int(getattr(r, f"rxn_{v}"))
            if j in pg:
                rows.append(dict(i_rxn=int(r.meta_rxn_id), j_rxn=j, kind=v, core=r.core, Y=r.R2, label=r.label, X=r.R1,
                                 ref_X=""))
    P = pd.DataFrame(rows)
    P.insert(0, "pair_id", range(1, len(P) + 1))
    W.write_csv(W.WM / "pairs.csv", P)
    W.write_csv(W.RES / "C_pairs.csv", P)                       # the same table, kept with the results
    # token folder (links)
    tdir = W.guard(W.WM / "tokens")
    tdir.mkdir(parents=True, exist_ok=True)
    need_g = sorted(set(P.i_rxn) | set(P.loc[P.kind == "row", "j_rxn"]))
    need_a = sorted(set(P.loc[P.kind != "row", "j_rxn"]))
    clash = set(need_g) & set(need_a)
    for rid, src in [(r, TOK_GRID) for r in need_g] + [(r, W.PGTOK) for r in need_a]:
        link = tdir / f"{rid}.npz"
        if not link.is_symlink():
            link.symlink_to(src / f"{rid}.npz")
    stop = []
    if clash:
        stop.append(f"C-1 grid and anchor ids overlap: {sorted(clash)[:5]}")
    no_ref = [k for k, v in refs.items() if v is None]
    rep = dict(grid_tokens=int(g.tok.sum()), grid_rows=len(g), rows_without_reference=len(no_ref),
               rows_reference_not_Ph=sum(1 for v in refs.values() if v not in (None, "Ph")),
               pairs=P.kind.value_counts().to_dict(), token_links=len(need_g) + len(need_a),
               pairs_sha256=W.sha256(W.WM / "pairs.csv"), stop=stop)
    W.write_json(W.RES / "C_pairs.json", rep)
    print(json.dumps(rep))
    return 3 if stop else 0


def cmd_run() -> int:
    t0 = time.time()
    out = W.guard(W.WM / "pred")
    out.mkdir(parents=True, exist_ok=True)
    runs = {f"seed{k}": str(MODELS / f"final_seed{k}.pt") for k in range(W.SEEDS)}
    runs["ensemble"] = str(MODELS / "final_seed*.pt")
    rec = {}
    for name, models in runs.items():
        dst = out / f"{name}.csv"
        if not dst.is_file():
            cmd = [sys.executable, str(PREDICT), "--models", models, "--tokens", str(W.WM / "tokens"),
                   "--pairs", str(W.WM / "pairs.csv"), "--out", str(dst)]
            print("===", " ".join(cmd), flush=True)
            r = subprocess.run(cmd, cwd=str(W.PGS))
            if r.returncode != 0:
                print(f"STOP: predict.py {name} rc {r.returncode}")
                return 3
        rec[name] = W.sha256(dst)
        W.guard(W.RES / "C_pred").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dst, W.RES / "C_pred" / f"{name}.csv")
    # C-2: the ensemble prediction equals the mean of the five seed predictions (predict.py averages the networks)
    seeds = [pd.read_csv(out / f"seed{k}.csv") for k in range(W.SEEDS)]
    ens = pd.read_csv(out / "ensemble.csv")
    dev = max(float((sum(s[t] for s in seeds) / W.SEEDS - ens[t]).abs().max()) for t in ("strain", "inter", "solv", "barrier"))
    pairs = pd.read_csv(W.WM / "pairs.csv")
    stop = [] if dev <= 1e-4 and len(ens) == len(pairs) else [f"C-2 ensemble vs seed mean {dev:.2e}, rows {len(ens)} / {len(pairs)}"]
    rep = dict(pred_sha256=rec, ensemble_vs_seed_mean_max=dev, n_pairs=len(ens), stop=stop, seconds=round(time.time() - t0, 1))
    W.write_json(W.RES / "C_report.json", rep)
    print(json.dumps(rep))
    return 3 if stop else 0


def cmd_tokcheck(new_dir, ref_dir) -> int:
    """Phase B-1: every token npz of new_dir against the file of the same name in ref_dir (D1XG2 X-4 rule):
    integer / bool arrays equal, float arrays |difference| <= 1e-6, same keys and shapes. -> results/B_tokcheck.json"""
    import numpy as np
    new_dir, ref_dir = Path(new_dir), Path(ref_dir)
    rows, stop = [], []
    files = sorted(new_dir.glob("*.npz"))
    for f in files:
        r = dict(file=f.name, sha256_equal=W.sha256(f) == W.sha256(ref_dir / f.name) if (ref_dir / f.name).is_file() else None)
        if r["sha256_equal"] is None:
            stop.append(f"{f.name}: no reference file")
            rows.append(r)
            continue
        a, b = np.load(f, allow_pickle=False), np.load(ref_dir / f.name, allow_pickle=False)
        if set(a.files) != set(b.files):
            stop.append(f"{f.name}: keys {sorted(a.files)} vs {sorted(b.files)}")
        dev = {}
        for k in sorted(set(a.files) & set(b.files)):
            x, y = a[k], b[k]
            if x.shape != y.shape:
                stop.append(f"{f.name}:{k} shape {x.shape} vs {y.shape}")
                continue
            if np.issubdtype(x.dtype, np.floating) or np.issubdtype(y.dtype, np.floating):
                d = float(np.nanmax(np.abs(x.astype(float) - y.astype(float)))) if x.size else 0.0
                same_nan = bool(np.array_equal(np.isnan(x.astype(float)), np.isnan(y.astype(float))))
                dev[k] = d
                if d > 1e-6 or not same_nan:
                    stop.append(f"{f.name}:{k} max |diff| {d:.2e}, NaN pattern equal {same_nan}")
            elif not np.array_equal(x, y):
                dev[k] = "differs"
                stop.append(f"{f.name}:{k} integer array differs")
            else:
                dev[k] = 0
        r["max_abs_diff"] = dev
        rows.append(r)
    if not files:
        stop.append(f"no npz in {new_dir}")
    rep = dict(new=str(new_dir), ref=str(ref_dir), files=rows, stop=stop, passes=not stop)
    W.write_json(W.RES / "B_tokcheck.json", rep)
    print(json.dumps(dict(files=len(files), sha256_equal=sum(bool(r.get("sha256_equal")) for r in rows), stop=stop)))
    return 3 if stop else 0


if __name__ == "__main__":
    if sys.argv[1] == "tokcheck":
        sys.exit(cmd_tokcheck(sys.argv[2], sys.argv[3]))
    sys.exit({"pairs": cmd_pairs, "run": cmd_run}[sys.argv[1]]())
`````

### 부록 D. row shapes, set conditions, model ranking, DFT gates G1 / G2 — `analysis/wetlab/score.py`

`````python
#!/usr/bin/env python3
"""score.py - WETLAB_SELECT row shapes, set conditions, bundle ranking (Phase D) and the DFT gates G1 / G2 (Phase E).

    python score.py model           # reactot env: results/C_pred/*.csv -> results/D_rows.csv, D_bundles.csv, D_select.json,
                                    #   D_top_rows.png
    python score.py gate g1         # results/E_labels_3ch.csv -> results/E_G1.json (Set 0 on label-level DFT, sigma* fixed)
    python score.py gate g2         # -> results/E_G2.json (Set I, Set S with the G1 sigma*)
    python score.py selftest        # synthetic rows with known kinks (no input files)

Row shape (plan "행 점수"). A row = one core, one Y (R2), one TS label (regio, face, stereo), the 10 nitrones X.
e_c(sigma_X) = value of channel c (strain, inter, solv, barrier; kcal/mol) relative to one reaction of the row (any
constant offset cancels below). Fits by least squares over the row's points:
    line   e = a + b sigma
    hinge  e = a + b sigma + db max(0, sigma - s*)
K_c(s*) = max over the row's points |hinge fit - line fit| (kcal/mol); db_c(s*) = slope change at s*.
s* is one of the 5 midpoints of wl_common.sigma_star_grid() that leave >= 3 points on each side.
Row s* (Set 0 row) = argmin over the grid of RSS_hinge(strain) + RSS_hinge(inter); it is kept for the bundle.

Conditions (margins m = (value - tau) / tau for ">= tau", (tau - value) / tau for "<= tau"; a sign condition that
fails gives m = -1, one that holds adds no margin; pass = every m >= 0):
  Set 0 (8A, Y0)    K_strain >= TAU_K, K_inter >= TAU_K, sign(db_strain) = -sign(db_inter), K_barrier <= TAU_S
  Set I (8A, YI)    K_barrier >= TAU_B, f_inter >= F_MIN,
                    f_inter = |db_inter^I - db_inter^0| / sum_c |db_c^I - db_c^0|  (c = strain, inter, solv)
  Set S (8B, Y0)    K_barrier >= TAU_B, f_strain >= F_MIN (same form with S and strain),
                    sign(db_barrier^S) = -sign(db_barrier^I)
Model screen (Phase D): values from the deployed model, pair (X Y, ref Y) of the same row, one prediction per seed
network. Dominance from the ensemble: absolute barrier of a grid TS = mean over its axis anchors j of
(DFT barrier_j + y^_barrier(i, j)). Plausible labels of a row = labels within DOM_WINDOW of the lowest label at some
X (labels with no anchor estimate count as plausible). Pathway switch = the lowest label changes along X (flag; such a
bundle is left out of the ranking). Every plausible label combination must pass. Bundle (Y0, YI) margin per seed =
min over all conditions and combinations; a bundle passes if >= SEED_PASS of the 5 seeds pass; ranking key = (passes,
second-smallest seed margin). G1 list = the first N_Y0 distinct Y0 in ranking order (round 1) and the next N_Y0
(round 2); for each Y0 the first N_YI YI of its bundles. A label row with fewer than 9 of the 10 X makes the bundle
"incomplete" (left out of the ranking).
DFT gates (Phase E): dominant label L* = the label with the lowest DFT barrier at the most X; the row fails
("pathway switch") if another ok label is lower than L* at an X where L* is ok, and ("incomplete") if L* is ok at
fewer than 9 of the 10 X. G1 fixes s* from the DFT Set 0 row.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

CH = ("strain", "inter", "solv", "barrier")
CH3 = ("strain", "inter", "solv")
MIN_POINTS = 9


# ------------------------------------------------------------------ fits
def _fit(x, y, s=None):
    A = np.c_[np.ones(len(x)), x] if s is None else np.c_[np.ones(len(x)), x, np.maximum(0.0, x - s)]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    yh = A @ coef
    return coef, yh, float(((y - yh) ** 2).sum())


def valid_s(x, grid):
    return [s for s in grid if (x < s).sum() >= 3 and (x > s).sum() >= 3]


def kink(x, y, s):
    """K (max |hinge - line| over the points), db (slope change), b (line slope), rss (hinge)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cl, yl, _ = _fit(x, y)
    ch, yh, rss = _fit(x, y, s)
    return dict(K=float(np.abs(yh - yl).max()), db=float(ch[2]), b=float(cl[1]), rss=rss)


def row_sstar(x, ys, grid):
    """argmin over the valid grid of the summed hinge RSS of the given channels (first in grid order on ties)."""
    best, arg = math.inf, None
    for s in valid_s(np.asarray(x, float), grid):
        tot = sum(kink(x, y, s)["rss"] for y in ys)
        if tot < best - 1e-15:
            best, arg = tot, s
    return arg


def shape(row: pd.DataFrame, s):
    """row: columns sigma + CH. -> {c: kink dict} at s."""
    x = row.sigma.to_numpy(float)
    return {c: kink(x, row[c].to_numpy(float), s) for c in CH}


def _m_ge(v, tau):
    return (v - tau) / tau


def _m_le(v, tau):
    return (tau - v) / tau


def sign_m(a, b):
    """condition sign(a) = -sign(b): margin None if it holds, -1 if not."""
    return None if (a > 0 > b) or (a < 0 < b) else -1.0


def set0(row, s=None, grid=None):
    grid = grid or W.sigma_star_grid()
    x = row.sigma.to_numpy(float)
    if s is None:
        s = row_sstar(x, [row.strain.to_numpy(float), row.inter.to_numpy(float)], grid)
    if s is None or s not in valid_s(x, grid):
        return dict(s=s, shape=None, margins={"sigma_star_invalid": -1.0})
    sh = shape(row, s)
    m = {"K_strain": _m_ge(sh["strain"]["K"], W.TAU_K), "K_inter": _m_ge(sh["inter"]["K"], W.TAU_K),
         "K_barrier": _m_le(sh["barrier"]["K"], W.TAU_S)}
    sg = sign_m(sh["strain"]["db"], sh["inter"]["db"])
    if sg is not None:
        m["sign_strain_inter"] = sg
    return dict(s=s, shape=sh, margins=m)


def fshare(sh_knob, sh_0, channel):
    d = {c: abs(sh_knob[c]["db"] - sh_0[c]["db"]) for c in CH3}
    tot = sum(d.values())
    return d[channel] / tot if tot > 1e-12 else float("nan")


def set_knob(row_knob, sh_0, s, channel):
    if s not in valid_s(row_knob.sigma.to_numpy(float), W.sigma_star_grid()):
        return dict(shape=None, f=float("nan"), margins={"sigma_star_invalid": -1.0})
    sh = shape(row_knob, s)
    f = fshare(sh, sh_0, channel)
    m = {"K_barrier": _m_ge(sh["barrier"]["K"], W.TAU_B), f"f_{channel}": _m_ge(f, W.F_MIN) if f == f else -1.0}
    return dict(shape=sh, f=f, margins=m)


def bundle_margin(r0, rI, rS, s=None):
    """Set 0 + Set I + Set S for one label combination -> (weakest margin, details)."""
    a = set0(r0, s)
    if a["shape"] is None:
        return -1.0, dict(s=a["s"], margins={"0:sigma_star_invalid": -1.0}, set0=a, setI=None, setS=None)
    b = set_knob(rI, a["shape"], a["s"], "inter")
    c = set_knob(rS, a["shape"], a["s"], "strain")
    m = {**{f"0:{k}": v for k, v in a["margins"].items()}, **{f"I:{k}": v for k, v in b["margins"].items()},
         **{f"S:{k}": v for k, v in c["margins"].items()}}
    if b["shape"] is not None and c["shape"] is not None:
        sg = sign_m(b["shape"]["barrier"]["db"], c["shape"]["barrier"]["db"])
        if sg is not None:
            m["IS:sign_barrier"] = sg
    return min(m.values()), dict(s=a["s"], margins=m, set0=a, setI=b, setS=c)


# ------------------------------------------------------------------ model screen (Phase D)
def model_rows(pred: pd.DataFrame, pairs: pd.DataFrame, sig: dict) -> pd.DataFrame:
    """Row points from the 'row' pairs: e_c(X) = y^_c(X, ref); the reference point itself is 0."""
    r = pairs[pairs.kind == "row"].merge(pred[["pair_id", *CH]], on="pair_id")
    pts = r[["core", "Y", "label", "X", *CH]].copy()
    refs = r.drop_duplicates(["core", "Y", "label"])[["core", "Y", "label", "ref_X"]].rename(columns={"ref_X": "X"})
    for c in CH:
        refs[c] = 0.0
    out = pd.concat([pts, refs], ignore_index=True)
    out["sigma"] = out.X.map(sig)
    return out.sort_values(["core", "Y", "label", "sigma"]).reset_index(drop=True)


def dominance(pred_ens: pd.DataFrame, pairs: pd.DataFrame, axis_barrier: dict):
    """-> {(core, Y): (plausible labels, switch flag, table)} from the ensemble anchor fill."""
    a = pairs[pairs.kind.isin(["XH", "HY"])].merge(pred_ens[["pair_id", "barrier"]], on="pair_id")
    a["E"] = [axis_barrier[int(j)] + y for j, y in zip(a.j_rxn, a.barrier)]
    est = a.groupby(["core", "Y", "label", "X"]).E.mean().reset_index()
    labels_all = pairs.groupby(["core", "Y"]).label.unique().to_dict()
    out = {}
    for key, labs in labels_all.items():
        e = est[(est.core == key[0]) & (est.Y == key[1])]
        plaus = set(labs) - set(e.label)                    # no estimate at all -> plausible
        lows = []
        for x, ex in e.groupby("X"):
            mn = ex.E.min()
            plaus |= set(ex.loc[ex.E <= mn + W.DOM_WINDOW, "label"])
            lows.append(ex.loc[ex.E.idxmin(), "label"])
        out[key] = (sorted(plaus), len(set(lows)) > 1, e)
    return out


def axis_barriers(reactions_csv) -> dict:
    """DFT barrier (kcal/mol) of every model data set reaction (anchor values) = column barrier of reactions.csv."""
    r = pd.read_csv(reactions_csv)
    return dict(zip(r.rxn_id.astype(int), r.barrier.astype(float)))


def cmd_model() -> int:
    t0 = time.time()
    sig = W.sigma_table()
    grid = W.sigma_star_grid(sig)
    pairs = pd.read_csv(W.RES / "C_pairs.csv", keep_default_na=False)
    preds = {k: pd.read_csv(W.RES / "C_pred" / f"seed{k}.csv") for k in range(W.SEEDS)}
    ens = pd.read_csv(W.RES / "C_pred" / "ensemble.csv")
    axis = axis_barriers(W.PGS / "pipeline" / "model" / "data" / "reactions.csv")
    dom = dominance(ens, pairs, axis)
    rows = {k: model_rows(p, pairs, sig) for k, p in preds.items()}
    rows["ens"] = model_rows(ens, pairs, sig)
    R = {k: {key: g for key, g in v.groupby(["core", "Y", "label"])} for k, v in rows.items()}

    def get(k, core, y, lab):
        g = R[k].get((core, y, lab))
        return g if g is not None and len(g) >= MIN_POINTS else None

    # per-row table (diagnostic): each label row, each seed, at its own Set 0 sigma* (8A) for reference
    rec_rows = []
    for k in list(range(W.SEEDS)) + ["ens"]:
        for (core, y, lab), g in R[k].items():
            if len(g) < MIN_POINTS:
                rec_rows.append(dict(seed=k, core=core, Y=y, label=lab, n=len(g), status="incomplete"))
                continue
            a = set0(g, grid=grid)
            rec = dict(seed=k, core=core, Y=y, label=lab, n=len(g), status="ok" if a["shape"] else "no sigma*", s=a["s"])
            for c in (CH if a["shape"] else ()):
                rec[f"K_{c}"], rec[f"db_{c}"], rec[f"b_{c}"] = (a["shape"][c][q] for q in ("K", "db", "b"))
            pl, sw, _ = dom[(core, y)]
            rec["plausible"], rec["switch"] = lab in pl, sw
            rec_rows.append(rec)
    W.write_csv(W.RES / "D_rows.csv", pd.DataFrame(rec_rows))

    # bundles
    out = []
    for y0, yi in itertools.permutations(W.Y_LABELS, 2):
        P0, sw0, _ = dom[("8A", y0)]
        PI, swI, _ = dom[("8A", yi)]
        PS, swS, _ = dom[("8B", y0)]
        rec = dict(Y0=y0, YI=yi, P0=" ".join(P0), PI=" ".join(PI), PS=" ".join(PS),
                   switch=bool(sw0 or swI or swS), incomplete=False)
        ms, worst = [], []
        for k in range(W.SEEDS):
            best = math.inf
            wname = ""
            for l0, li, ls in itertools.product(P0, PI, PS):
                r0, rI, rS = get(k, "8A", y0, l0), get(k, "8A", yi, li), get(k, "8B", y0, ls)
                if r0 is None or rI is None or rS is None:
                    rec["incomplete"] = True
                    best = -math.inf
                    wname = f"incomplete {l0}/{li}/{ls}"
                    break
                m, d = bundle_margin(r0, rI, rS)
                if m < best:
                    best, wname = m, f"{l0}/{li}/{ls} " + min(d["margins"], key=d["margins"].get)
            ms.append(best)
            worst.append(wname)
        for k in range(W.SEEDS):
            rec[f"m_seed{k}"], rec[f"weakest_seed{k}"] = ms[k], worst[k]
        rec["n_pass"] = int(sum(m >= 0 for m in ms))
        rec["passes"] = rec["n_pass"] >= W.SEED_PASS
        rec["m2"] = sorted(ms)[1]
        out.append(rec)
    B = pd.DataFrame(out)
    B["ranked"] = ~(B.switch | B.incomplete)
    B = B.sort_values(["ranked", "passes", "m2", "Y0", "YI"], ascending=[False, False, False, True, True]).reset_index(drop=True)
    B["rank"] = np.where(B.ranked, np.arange(1, len(B) + 1), 0)
    W.write_csv(W.RES / "D_bundles.csv", B)

    order = []
    for y in B.loc[B.ranked, "Y0"]:
        if y not in order:
            order.append(y)
    sel = {}
    for y in order[: 2 * W.N_Y0]:
        b = B[B.ranked & (B.Y0 == y)]
        sel[y] = dict(YI=b.YI.head(W.N_YI).tolist(), bundle_passes=bool(b.passes.iloc[0]), m2=float(b.m2.iloc[0]),
                      n_pass=int(b.n_pass.iloc[0]))
    res = dict(round1=order[: W.N_Y0], round2=order[W.N_Y0: 2 * W.N_Y0], per_Y0=sel,
               n_bundles=len(B), n_ranked=int(B.ranked.sum()), n_passing_bundles=int((B.ranked & B.passes).sum()),
               n_Y0_with_passing_bundle=int(B[B.ranked & B.passes].Y0.nunique()),
               n_switch=int(B.switch.sum()), n_incomplete=int(B.incomplete.sum()),
               thresholds=dict(TAU_K=W.TAU_K, TAU_S=W.TAU_S, TAU_B=W.TAU_B, F_MIN=W.F_MIN, DOM_WINDOW=W.DOM_WINDOW,
                               SEED_PASS=W.SEED_PASS, sigma_star_grid=grid),
               seconds=round(time.time() - t0, 1))
    W.write_json(W.RES / "D_select.json", res)
    try:
        figure_top(R["ens"], res["round1"], sig)
    except Exception as e:                                                # noqa: BLE001
        print("figure not drawn:", type(e).__name__, e)
    print(json.dumps({k: res[k] for k in ("round1", "round2", "n_ranked", "n_passing_bundles", "n_Y0_with_passing_bundle",
                                          "n_switch", "n_incomplete")}))
    return 0


def figure_top(R_ens, y0s, sig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"strain": "#D55E00", "inter": "#0072B2", "solv": "#009E73", "barrier": "#1A1A1A"}
    fig, axs = plt.subplots(1, len(y0s), figsize=(3.0 * len(y0s), 2.8), sharey=False, squeeze=False)
    for ax, y in zip(axs[0], y0s):
        labs = sorted(l for (c, yy, l) in R_ens if c == "8A" and yy == y)
        g = R_ens[("8A", y, labs[0])]
        for c in CH:
            ax.plot(g.sigma, g[c] - g[c].iloc[0], "o-", ms=3, lw=1, color=col[c], label=c)
        ax.set_title(f"8A {y} {labs[0]} (ensemble)", fontsize=8)
        ax.set_xlabel("sigma_p of X")
    axs[0][0].set_ylabel("e_c relative to first X (kcal/mol)")
    axs[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(W.guard(W.RES / "D_top_rows.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ DFT gates (Phase E)
def dft_rows(lab: pd.DataFrame, sig: dict):
    """label-level 3-channel table -> {(core, Y): (row DataFrame of the dominant label or None, reason, details)}.

    Dominant label L* = the label that is lowest at the most X (ties: lower mean barrier). The row = L*'s ok points;
    fail "pathway switch" if at some X where L* is ok another ok label is lower; fail "incomplete" if L* is ok at fewer
    than MIN_POINTS of the 10 X. An X where L* failed but another label is ok is listed (x_without_dominant)."""
    out = {}
    ok = lab[lab.status == "ok"].copy()
    for (core, y), _ in lab.groupby(["core", "R2"]):
        gk = ok[(ok.core == core) & (ok.R2 == y)]
        if not len(gk):
            out[(core, y)] = (None, "incomplete: no ok label", {})
            continue
        low = gk.loc[gk.groupby("R1").barrier.idxmin()]
        cnt = low.label.value_counts()
        top = [l for l in cnt.index if cnt[l] == cnt.max()]
        lstar = min(top, key=lambda l: gk[gk.label == l].barrier.mean())
        pts = gk[gk.label == lstar]
        gap = {x: float(sorted(gx.barrier)[1] - sorted(gx.barrier)[0]) if len(gx) > 1 else None for x, gx in gk.groupby("R1")}
        sw = {x: l for x, l in zip(low.R1, low.label) if l != lstar and x in set(pts.R1)}
        info = dict(label=lstar, gap_to_second=gap, x_without_dominant=sorted(set(gk.R1) - set(pts.R1)),
                    x_without_any=sorted(set(W.X_LABELS) - set(gk.R1)))
        if sw:
            out[(core, y)] = (None, f"pathway switch: lower label at {sw} than {lstar}", info)
            continue
        if len(pts) < MIN_POINTS:
            out[(core, y)] = (None, f"incomplete: {lstar} ok at {len(pts)} of 10 X", info)
            continue
        row = pts[["R1", *CH]].rename(columns={"R1": "X"}).copy()
        row["sigma"] = row.X.map(sig)
        out[(core, y)] = (row.sort_values("sigma"), "", info)
    return out


def _shape_json(sh):
    return {c: {q: round(v, 4) for q, v in sh[c].items()} for c in CH}


def cmd_gate(which: str) -> int:
    sig = W.sigma_table()
    grid = W.sigma_star_grid(sig)
    lab = pd.read_csv(W.RES / "E_labels_3ch.csv", keep_default_na=False)
    for c in CH:
        lab[c] = pd.to_numeric(lab[c], errors="coerce")
    rows = dft_rows(lab, sig)
    sel = W.read_json(W.RES / "D_select.json")
    if which == "g1":
        todo = W.read_json(W.RES / "E_tasks_g1.json")["Y0"]
        res = {}
        for y in todo:
            row, why, info = rows.get(("8A", y), (None, "not computed", {}))
            if row is None:
                res[y] = dict(passes=False, reason=why, **info)
                continue
            a = set0(row, grid=grid)
            res[y] = dict(passes=min(a["margins"].values()) >= 0, reason="", s_star=a["s"], margins=a["margins"],
                          shape=_shape_json(a["shape"]) if a["shape"] else None, **info)
        out = dict(gate="G1", Y0=res, passed=[y for y, r in res.items() if r["passes"]])
        W.write_json(W.RES / "E_G1.json", out)
        print(json.dumps({y: (r["passes"], r.get("s_star"), r["reason"][:60]) for y, r in res.items()}))
        return 0
    if which == "g2":
        g1 = W.read_json(W.RES / "E_G1.json")
        res = {}
        for y0 in W.read_json(W.RES / "E_tasks_g2.json")["Y0"]:     # the G1-passing Y0 sent to G2 (dft_tasks.py g2)
            s = g1["Y0"][y0]["s_star"]
            row0, _, _ = rows[("8A", y0)]
            a = set0(row0, s=s, grid=grid)
            rowS, whyS, infoS = rows.get(("8B", y0), (None, "not computed", {}))
            for yi in sel["per_Y0"][y0]["YI"]:
                rowI, whyI, infoI = rows.get(("8A", yi), (None, "not computed", {}))
                key = f"{y0}|{yi}"
                if rowI is None or rowS is None:
                    res[key] = dict(passes=False, reason=f"I: {whyI} S: {whyS}")
                    continue
                m, d = bundle_margin(row0, rowI, rowS, s=s)
                ok = d["setI"] is not None and d["setI"]["shape"] is not None and d["setS"]["shape"] is not None
                res[key] = dict(passes=m >= 0, weakest=m, reason="" if ok else "sigma* not valid for a row", s_star=s,
                                margins=d["margins"], labels=dict(I=infoI.get("label"), S=infoS.get("label")),
                                f_inter=d["setI"]["f"] if ok else None, f_strain=d["setS"]["f"] if ok else None,
                                shape_I=_shape_json(d["setI"]["shape"]) if ok else None,
                                shape_S=_shape_json(d["setS"]["shape"]) if ok else None)
        out = dict(gate="G2", bundles=res, passed=sorted((k for k, r in res.items() if r["passes"]),
                                                          key=lambda k: -res[k]["weakest"]))
        W.write_json(W.RES / "E_G2.json", out)
        print(json.dumps({k: (r["passes"], r.get("weakest"), r["reason"][:60]) for k, r in res.items()}))
        return 0
    raise SystemExit(f"unknown gate {which}")


# ------------------------------------------------------------------ self-test
def synthetic_row(sig, s, coefs, noise=0.0, rng=None):
    """coefs {c: (b, db)} for strain, inter, solv; barrier = their sum. Values at the 10 sigma_p."""
    x = np.array([sig[k] for k in W.X_LABELS])
    rng = rng or np.random.default_rng(0)
    d = {"X": W.X_LABELS, "sigma": x}
    for c in CH3:
        b, db = coefs[c]
        d[c] = b * x + db * np.maximum(0, x - s) + noise * rng.standard_normal(len(x))
    d["barrier"] = d["strain"] + d["inter"] + d["solv"]
    return pd.DataFrame(d).sort_values("sigma").reset_index(drop=True)


def cmd_selftest() -> int:
    sig = W.sigma_table()
    grid = W.sigma_star_grid(sig)
    assert grid == [-0.085, 0.03, 0.145, 0.34, 0.495], grid
    fails = []
    s = 0.145
    # Set 0: strain and inter kink opposite (db +4 / -4), solv straight -> barrier straight
    r0 = synthetic_row(sig, s, {"strain": (1.0, 4.0), "inter": (-2.0, -4.0), "solv": (0.5, 0.0)})
    a = set0(r0, grid=grid)
    if a["s"] != s:
        fails.append(f"row sigma* {a['s']} != {s}")
    if not (min(a["margins"].values()) >= 0 and a["shape"]["barrier"]["K"] < 1e-9):
        fails.append(f"Set 0 should pass: {a['margins']}")
    # analytic K of a pure hinge: max |hinge - line| for db 4 at s 0.145 (independent least-squares check)
    x = r0.sigma.to_numpy()
    y = 4.0 * np.maximum(0, x - s)
    cl = np.polyfit(x, y, 1)
    if abs(a["shape"]["strain"]["K"] - np.abs(y - np.polyval(cl, x)).max()) > 1e-9:
        fails.append("K differs from the direct computation")
    # Set I: inter kink removed (db_inter 0) -> barrier kinks with +4, f_inter = 1
    rI = synthetic_row(sig, s, {"strain": (1.0, 4.0), "inter": (-2.0, 0.0), "solv": (0.5, 0.0)})
    # Set S: strain kink removed -> barrier kinks with -4, f_strain = 1, sign opposite to I
    rS = synthetic_row(sig, s, {"strain": (1.0, 0.0), "inter": (-2.0, -4.0), "solv": (0.5, 0.0)})
    m, d = bundle_margin(r0, rI, rS)
    if not (m >= 0 and abs(d["setI"]["f"] - 1) < 1e-9 and abs(d["setS"]["f"] - 1) < 1e-9):
        fails.append(f"bundle should pass with f = 1: {m} {d['margins']}")
    # Set S with the same sign as I must fail
    rS2 = synthetic_row(sig, s, {"strain": (1.0, 8.0), "inter": (-2.0, -4.0), "solv": (0.5, 0.0)})
    m2, d2 = bundle_margin(r0, rI, rS2)
    if m2 >= 0 or "IS:sign_barrier" not in d2["margins"]:
        fails.append(f"same-sign I/S should fail: {d2['margins']}")
    # Set I where the change sits in solv -> f_inter 0 -> fail
    rI2 = synthetic_row(sig, s, {"strain": (1.0, 4.0), "inter": (-2.0, -4.0), "solv": (0.5, 3.0)})
    m3, d3 = bundle_margin(r0, rI2, rS)
    if m3 >= 0 or d3["setI"]["f"] > 1e-9:
        fails.append(f"solv knob should fail Set I: {d3['setI']['f']}")
    # offset invariance: adding a constant to a row changes nothing
    r0b = r0.copy()
    for c in CH:
        r0b[c] = r0b[c] + 7.3
    if abs(set0(r0b, grid=grid)["shape"]["inter"]["K"] - a["shape"]["inter"]["K"]) > 1e-9:
        fails.append("offset changes K")
    # dominance: two labels, B lower everywhere except one X -> switch
    print("selftest", "PASS" if not fails else "FAIL", fails)
    return 0 if not fails else 3


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "model":
        sys.exit(cmd_model())
    if cmd == "gate":
        sys.exit(cmd_gate(sys.argv[2]))
    if cmd == "selftest":
        sys.exit(cmd_selftest())
    raise SystemExit(__doc__)
`````

### 부록 E. label-level DFT task rows and the 3-channel table — `analysis/wetlab/dft_tasks.py`

`````python
#!/usr/bin/env python3
"""dft_tasks.py - WETLAB_SELECT Phase E: label-level DFT tasks for the D1 work pool in $WD/run, and the 3-channel table.

    python dft_tasks.py install          # D1 venv (rdkit): $WD/run/d1x_manifest.csv = the 2,520 grid rows (interior manifest
                                         #   columns, kind D1X), empty d1x_tasks.csv; results/E_install.json
    python dft_tasks.py g1 [--round 2]   # append the Set 0 rows (8A, Y0 of D_select.json round 1 or 2) -> E_tasks_g1.json
    python dft_tasks.py g2 [--top N]     # append the Set I rows (8A, YI of each G1-passing Y0; the first N in G1 order
                                         #   only with --top) and Set S rows (8B, Y0) -> E_tasks_g2.json
    python dft_tasks.py check            # manifest and tasks file unchanged since install / the last append (exit 3)
    python dft_tasks.py table            # reactot: $WD/work/R/labels_d1x_cr.json (refs_cr.py) + $WD/work/C/agg/d1_status.csv
                                         #   -> results/E_labels_3ch.csv, results/E_table.json

Task rows have D1's 8 columns (analysis/d1x/sample.py TASK_COLS): task_id = job_id, exp D1X (as D1X; worker.pbs reads it), priority = order of
appending, type chain, stages ts;stereo;ref;inputs;sp;label, pred_h = D1 make_tasks_all.pred_h from the product atom
count (the pool's time filter uses it with SPEED=4). Rows already in the tasks file are not added again.
Cost estimate printed for every append: tasks x D1X ok-row mean core-h of the same core (labels_d1x.json core_h:
nitrone/A, nitrone/B) and tasks x 50.8 (D1X total 17,779 core-h / 350 submitted rows).
3 channels: gnn3.channels.labels_to_channels on the 10 labels in gnn3 LABEL_CHANNELS order (= analysis/d1x/collect.py).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

RUN = W.WD / "run"
TASK_COLS = ["task_id", "exp", "priority", "type", "job_id", "stages", "arg", "pred_h"]
STAGES = "ts;stereo;ref;inputs;sp;label"
LABEL10 = ("d1_kcal", "d2_kcal", "elst_dft", "pauli_dft", "oi_dft", "disp_dft", "cpcm_dft", "cds_dft", "bsse_shift_kcal",
           "barrier_kcal")
PER_TASK_PLAN = 17779 / 350


def pred_h(n_atoms: int) -> float:        # D1 make_tasks_all.pred_h, verbatim (= analysis/d1x/sample.py)
    c = 0.18 * n_atoms ** 1.8
    s = 6.8 * (n_atoms / 14) ** 2.07
    return (c - s) / 8 + s / 8 * (1 / 6.3 + 0.1)


def grid():
    return pd.read_csv(W.RES / "A_grid.csv", keep_default_na=False, dtype=str)


def read_tasks():
    p = RUN / "d1x_tasks.csv"
    if not p.is_file():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_tasks(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=TASK_COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    W.write_atomic(RUN / "d1x_tasks.csv", buf.getvalue())


def core_h_mean():
    lab = json.load(open(W.REPO / "analysis" / "d1x" / "results" / "labels_d1x.json"))
    d = pd.DataFrame([dict(sk=r["skeleton"], ch=r.get("core_h")) for r in lab if r["dipole"] == "nitrone"])
    return {f"8{k}": float(v) for k, v in d.groupby("sk").ch.mean().items()}


def append(job_ids, tag):
    from rdkit import Chem
    g = grid().set_index("job_id")
    old = read_tasks()
    have = {r["task_id"] for r in old}
    start = max((int(r["priority"]) for r in old), default=0)
    new = []
    for j in job_ids:
        if j in have:
            continue
        n = Chem.AddHs(Chem.MolFromSmiles(g.at[j, "product_smiles"])).GetNumAtoms()
        new.append(dict(task_id=j, exp="D1X", priority=start + len(new) + 1, type="chain", job_id=j, stages=STAGES, arg="",
                        pred_h=f"{pred_h(n):.2f}"))
    write_tasks(old + new)
    W.write_json(W.RES / "E_tasks_sha.json", dict(rows=len(old) + len(new), sha256=W.sha256(RUN / "d1x_tasks.csv")))
    mean = core_h_mean()
    est = sum(mean[g.at[r["job_id"], "core"]] for r in new)
    print(f"{tag}: {len(new)} new tasks ({len(job_ids) - len(new)} already there); total {len(old) + len(new)}; "
          f"estimate {est:,.0f} core-h (D1X nitrone mean {mean}) / {len(new) * PER_TASK_PLAN:,.0f} core-h (50.8 per task)")
    return new, est


def cmd_install() -> int:
    g = grid()
    man = g.drop(columns=["label"]).sort_values("job_id")
    W.write_csv(RUN / "d1x_manifest.csv", man)
    if not (RUN / "d1x_tasks.csv").is_file():
        write_tasks([])
    rep = dict(manifest_rows=len(man), manifest_sha256=W.sha256(RUN / "d1x_manifest.csv"),
               tasks_rows=len(read_tasks()))
    W.write_json(W.RES / "E_install.json", rep)
    print(json.dumps(rep))
    return 0


def cmd_g1(round_no: int) -> int:
    sel = W.read_json(W.RES / "D_select.json")
    y0 = sel[f"round{round_no}"]
    g = grid()
    jobs = sorted(g[(g.core == "8A") & g.R2.isin(y0)].job_id)
    new, est = append(jobs, f"G1 round {round_no}")
    W.write_json(W.RES / "E_tasks_g1.json", dict(round=round_no, Y0=y0, job_ids=jobs, new=len(new), estimate_core_h=est))
    return 0


def cmd_g2(top=None) -> int:
    g1 = W.read_json(W.RES / "E_G1.json")
    sel = W.read_json(W.RES / "D_select.json")
    g = grid()
    jobs, rows = [], {}
    y0s = g1["passed"][:top] if top else g1["passed"]     # G1 order = model ranking order of D_select.json
    for y0 in y0s:
        yi = sel["per_Y0"][y0]["YI"]
        rows[y0] = dict(YI=yi)
        jobs += g[(g.core == "8A") & g.R2.isin(yi)].job_id.tolist()
        jobs += g[(g.core == "8B") & (g.R2 == y0)].job_id.tolist()
    jobs = sorted(set(jobs))
    new, est = append(jobs, "G2")
    W.write_json(W.RES / "E_tasks_g2.json", dict(Y0=y0s, rows=rows, job_ids=jobs, new=len(new), estimate_core_h=est))
    return 0


def cmd_check() -> int:
    """before every worker fill: manifest = E_install.json, tasks file = the last append (E_tasks_sha.json)."""
    a = W.read_json(W.RES / "E_install.json")
    t = W.read_json(W.RES / "E_tasks_sha.json")
    ok_m = W.sha256(RUN / "d1x_manifest.csv") == a["manifest_sha256"]
    ok_t = W.sha256(RUN / "d1x_tasks.csv") == t["sha256"]
    print(f"E check: manifest {ok_m}, tasks {ok_t} ({t['rows']} rows)")
    return 0 if ok_m and ok_t else 3


def cmd_table() -> int:
    import numpy as np
    sys.path.insert(0, str(W.REPO / "gnn3"))
    from gnn3.channels import labels_to_channels
    from gnn3.constants import LABEL_CHANNELS
    sys.path.insert(0, str(W.REPO / "analysis" / "d1_pair"))
    import d1pair_common as DP
    assert tuple(DP.D1_TCOL[t] for t in LABEL_CHANNELS) == LABEL10, "label -> column map differs from D1_TCOL"
    g = grid().set_index("job_id")
    tasks = [r["task_id"] for r in read_tasks()]
    st = pd.read_csv(W.WD / "work" / "C" / "agg" / "d1_status.csv", keep_default_na=False, dtype=str).set_index("job_id")
    rows = {r["job_id"]: r for r in json.load(open(W.WD / "work" / "R" / "labels_d1x_cr.json"))}
    out, bad_closure = [], []
    for j in tasks:
        rec = dict(job_id=j, core=g.at[j, "core"], R1=g.at[j, "R1"], R2=g.at[j, "R2"], label=g.at[j, "label"],
                   status=st.at[j, "class"] if j in st.index else "missing", core_h=st.at[j, "core_h"] if j in st.index else "")
        r = rows.get(j)
        if r is not None and rec["status"] == "ok":
            x = labels_to_channels(np.array([[float(r[c]) for c in LABEL10]]))[0]
            rec.update(strain=x[0], inter=x[1], solv=x[2], barrier=x[3], barrier_label=float(r["barrier_kcal"]))
            if abs(x[3] - float(r["barrier_kcal"])) > 1e-6:
                bad_closure.append(j)
        out.append(rec)
    T = pd.DataFrame(out)
    W.write_csv(W.RES / "E_labels_3ch.csv", T)
    rep = dict(tasks=len(tasks), classes=T.status.value_counts().to_dict(), barrier_mismatch=bad_closure,
               core_h_sum=float(pd.to_numeric(T.core_h, errors="coerce").sum()))
    W.write_json(W.RES / "E_table.json", rep)
    print(json.dumps(rep))
    return 3 if bad_closure else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["install"]:
        sys.exit(cmd_install())
    if a[:1] == ["g1"]:
        sys.exit(cmd_g1(int(a[2]) if len(a) > 2 and a[1] == "--round" else 1))
    if a[:1] == ["g2"]:
        sys.exit(cmd_g2(int(a[2]) if len(a) > 2 and a[1] == "--top" else None))
    if a[:1] == ["check"]:
        sys.exit(cmd_check())
    if a[:1] == ["table"]:
        sys.exit(cmd_table())
    raise SystemExit(__doc__)
`````

### 부록 F. precise level: CREST, ORCA inputs, checks, assembly, gates G3 / G4, reagents — `analysis/wetlab/precise.py`

`````python
#!/usr/bin/env python3
"""precise.py - WETLAB_SELECT Phase F: DLPNO-CCSD(T)//wB97X-D3 free energies of the chosen bundle's rows (gates G3, G4).

    python precise.py plan probe|set0|sets [--bundle 0] [--solvent S]   # reactot: -> $WP/plans/<name>.json
    python precise.py crest  --plan NAME        # reactot: CREST inputs (TS constrained, reactants) -> $WP/tasks/<NAME>_crest.txt
    python precise.py opt    --plan NAME        # after CREST: conformer choice, ORCA OptTS / Opt + Freq (SMD) inputs
    python precise.py sp     --plan NAME        # after opt: checks; gas DFT SP, DLPNO-CCSD(T) SP (TS, fragments, reactants)
    python precise.py status --plan NAME        # calc states (todo / claimed / done / fail) and core-h so far
    python precise.py reset  --plan NAME        # wall-killed calcs (.fail_wall): new start geometry, claim removed
    python precise.py assemble --plan NAME      # -> results/F_<NAME>_ts.csv, F_<NAME>_rxn.csv, F_<NAME>.json
    python precise.py gate g3a|g3b|g4           # -> results/F_G3a.json, F_G3b.json, F_G4.json
    python precise.py cost --plan NAME          # core-h per reaction-solvent and the extrapolation (probe)
    python precise.py reagents                  # -> results/G_reagents.sdf (2D), G_reagents.csv
    python precise.py smoke inputs|check        # Phase 0 P-4: water SMD in the 5 solvents, gas, DLPNO; constrained CREST on a
                                                #   D1X nitrone TS -> results/P0_smoke.json
    python precise.py selftest                  # parsers, qRRHO, fragments (needs analysis/d1x/results/geometries_d1x.tar.gz)

Level (plan doc "정밀 DFT"):
  conformers  CREST (GFN2-xTB, ALPB solvent); TS: forming bonds fixed at the label-level TS distances ($constrain,
              --noreftopo); up to N_CONF conformers within CONF_WIN_XTB of the lowest + the label-level TS itself.
              Nitrone: E and Z isomers each (RDKit embedding, CREST each); alkene: one search.
  geometry    ORCA wB97X-D3/def2-TZVP (def2/J, RIJCOSX), SMD(solvent); TS: OptTS with an exact Hessian (Recalc 5),
              TS_Mode = the shorter forming bond; reactants Opt; Freq on the final geometry.
  solvation   dG_solv = E(SMD) - E(gas), both wB97X-D3/def2-TZVP at the SMD geometry.
  electronic  DLPNO-CCSD(T)/def2-TZVP (def2-TZVP/C, TightPNO), gas, at the SMD geometry; for TS conformers with DFT
              G within DL_WIN of the reaction's lowest TS and reactant conformers within DL_WIN of their lowest.
  thermal     quasi-RRHO (Grimme 2012: w = 1/(1 + (omega0/omega)^alpha), omega0 100 cm-1, alpha 4, Bav 1e-44 kg m2)
              for the vibrational entropy, harmonic ZPE and enthalpy, ideal-gas translation / rotation (sigma 1), 298.15 K,
              1 atm -> 1 M: + RT ln(24.465) per species.
Per TS conformer t (reactants k = nitrone, alkene; ref_k = lowest-G conformer of k's reference ensemble):
  strain_t  = sum_k [E_DL(frag_k at t) - E_DL(ref_k)]          inter_t = E_DL(t) - sum_k E_DL(frag_k at t)
  solv_t    = dGsolv(t) - sum_k dGsolv(ref_k)                   thermal_t = Gcorr(t) - sum_k Gcorr(ref_k) - RT ln 24.465
  conf_t    = sum_k [G(ref_k) - G_ens,k] >= 0  (G_ens = -RT ln sum_i exp(-G_i/RT))
  dG_t = strain + inter + solv + thermal + conf (exact).
Reaction: dG_eff = -RT ln sum_t exp(-dG_t/RT); w_t = Boltzmann weights; channel_eff = sum_t w_t c_t;
  mix = dG_eff - sum_t w_t dG_t (<= 0); rest = thermal_eff + conf_eff + mix; barrier = strain + inter + solv + rest.
Nitrone isomer: reference = the isomer (E or Z) with the lower G_ens. "all" = every TS against it (primary);
  "same" = only TS whose nitrone C=N configuration is the reference's. |all - same| > 0.2 kcal/mol in any reaction = STOP.
TS checks (fail = conformer dropped, counted): ORCA terminated normally and converged; exactly one imaginary frequency,
  |nu| >= 100 cm-1; both forming bonds change with the same sign along it (|d| >= 0.02); both forming distances
  1.7-3.0 A; signed volumes at the forming carbons = the label-level TS (same stereo label); duplicates (|dE| < 0.05
  kcal/mol and moments of inertia within 1 %) removed. Reactants: no imaginary frequency; nitrone isomer kept.
SMD check: FINAL SINGLE POINT ENERGY = "Total Energy after SMD CDS correction" (|d| < 1e-6 Eh) in every SMD output.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

N_CONF, CONF_WIN_XTB, DL_WIN = 8, 3.0, 3.0          # conformers per seed, xTB window, DLPNO window (kcal/mol)
ALL_SAME_TOL = 0.2                                     # kcal/mol: "all" vs "same" nitrone-isomer barrier
NC, MAXCORE = 16, 4500                                 # cores per calc, MB per core (Phase 0 P-3 may lower them)
FC = 0.5                                               # Eh/bohr2: CREST distance constraint force constant
EMBED_SEED = 20261219
QRRHO = dict(w0=100.0, alpha=4.0, bav=1e-44)
SS = W.rt() * math.log(W.R_KCAL * 4184.0 * W.T_K * 1000.0 / W.P_STD)     # 1 atm -> 1 M per species, kcal/mol
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Si": 28.085, "S": 32.06, "Cl": 35.45,
        "Br": 79.904}
RCOV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Si": 1.11, "S": 1.05, "Cl": 1.02, "Br": 1.20}  # Cordero 2008
DFT = "wB97X-D3 def2-TZVP def2/J RIJCOSX TightSCF DefGrid3"
DLPNO = "DLPNO-CCSD(T) def2-TZVP def2-TZVP/C def2/J RIJCOSX TightPNO TightSCF"
AGG = W.WD / "work" / "C" / "agg"
R_LABELS = W.WD / "work" / "R" / "labels_d1x_cr.json"


# ================================================================== geometry helpers
def read_xyz(p):
    L = Path(p).read_text().split("\n")
    n = int(L[0].split()[0])
    el, X = [], []
    for s in L[2:2 + n]:
        t = s.split()
        el.append(t[0].capitalize() if len(t[0]) > 1 else t[0].upper())
        X.append([float(v) for v in t[1:4]])
    return el, np.array(X)


def xyz_text(el, X, comment=""):
    return f"{len(el)}\n{comment}\n" + "".join(f"{e:2s} {x:16.8f} {y:16.8f} {z:16.8f}\n" for e, (x, y, z) in zip(el, X))


def read_multi_xyz(p):
    """CREST crest_conformers.xyz -> [(energy_Eh, el, X)]"""
    L = Path(p).read_text().split("\n")
    out, i = [], 0
    while i < len(L) and L[i].strip():
        n = int(L[i].split()[0])
        e = float(L[i + 1].split()[0])
        el, X = [], []
        for s in L[i + 2:i + 2 + n]:
            t = s.split()
            el.append(t[0].capitalize() if len(t[0]) > 1 else t[0].upper())
            X.append([float(v) for v in t[1:4]])
        out.append((e, el, np.array(X)))
        i += 2 + n
    return out


def bonds(el, X, skip=()):
    skip = {frozenset(p) for p in skip}
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    out = set()
    for i in range(len(el)):
        for j in range(i + 1, len(el)):
            if frozenset((i, j)) not in skip and D[i, j] <= 1.25 * (RCOV[el[i]] + RCOV[el[j]]):
                out.add((i, j))
    return out


def components(n, edges):
    parent = list(range(n))

    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        parent[f(a)] = f(b)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def forming_pairs(rec, el, X):
    """label record formed_pairs_ts ('2-3 11-12') -> 0-based pairs; base chosen by formed_d1 / formed_d2 (STOP if neither)."""
    raw = [tuple(int(v) for v in p.split("-")) for p in str(rec["formed_pairs_ts"]).split()]
    want = sorted([float(rec["formed_d1"]), float(rec["formed_d2"])])
    for base in (0, 1):
        pr = [(a - base, b - base) for a, b in raw]
        if all(0 <= a < len(el) and 0 <= b < len(el) for a, b in pr):
            d = sorted(float(np.linalg.norm(X[a] - X[b])) for a, b in pr)
            if len(d) == 2 and all(abs(u - v) < 0.02 for u, v in zip(d, want)):
                return pr
    raise SystemExit(f"STOP: forming pairs {rec['formed_pairs_ts']} do not match formed_d1/d2 in {rec['job_id']}")


def nitrone_atoms(el, X, frag, pairs):
    """(C_aryl, C_nitrone, N, C_methyl, O) of the nitrone fragment (N bonded to one O and two C)."""
    B = bonds(el, X, skip=pairs)
    nb = {i: set() for i in range(len(el))}
    for a, b in B:
        nb[a].add(b)
        nb[b].add(a)
    form = {a for p in pairs for a in p}
    for n in frag:
        if el[n] != "N":
            continue
        o = [k for k in nb[n] if el[k] == "O"]
        c = [k for k in nb[n] if el[k] == "C"]
        if len(o) == 1 and len(c) == 2:
            cn = [k for k in c if k in form]
            if len(cn) != 1:
                continue
            cn = cn[0]
            cme = [k for k in c if k != cn][0]
            car = [k for k in nb[cn] if el[k] == "C"]
            if len(car) == 1:
                return car[0], cn, n, cme, o[0]
    return None


def nitrone_atoms_mol(el, X):
    """the same for an isolated nitrone (no forming pairs): C=N-O with C bonded to N, H and one aryl C."""
    B = bonds(el, X)
    nb = {i: set() for i in range(len(el))}
    for a, b in B:
        nb[a].add(b)
        nb[b].add(a)
    for n in range(len(el)):
        if el[n] != "N":
            continue
        o = [k for k in nb[n] if el[k] == "O"]
        c = [k for k in nb[n] if el[k] == "C"]
        if len(o) == 1 and len(c) == 2:
            for cn in c:
                hs = [k for k in nb[cn] if el[k] == "H"]
                car = [k for k in nb[cn] if el[k] == "C"]
                if len(hs) == 1 and len(car) == 1:
                    return car[0], cn, n, [k for k in c if k != cn][0], o[0]
    return None


def dihedral(X, a, b, c, d):
    b0, b1, b2 = X[a] - X[b], X[c] - X[b], X[d] - X[c]
    b1n = b1 / np.linalg.norm(b1)
    v, w = b0 - b0 @ b1n * b1n, b2 - b2 @ b1n * b1n
    return math.degrees(math.atan2(np.cross(b1n, v) @ w, v @ w))


def ez(X, atoms):
    """Z (aryl and O cis about C=N) <=> aryl C and N-methyl C trans: |dihedral(C_ar, C, N, C_Me)| > 90."""
    car, cn, n, cme, _ = atoms
    return "Z" if abs(dihedral(X, car, cn, n, cme)) > 90 else "E"


def chir_signs(el, X, pairs):
    """signed volumes at every carbon of the forming pairs (neighbours incl. its forming partner, lowest 3 indices)."""
    B = bonds(el, X, skip=pairs) | {tuple(sorted(p)) for p in pairs}
    nb = {i: set() for i in range(len(el))}
    for a, b in B:
        nb[a].add(b)
        nb[b].add(a)
    out = {}
    for a in sorted({x for p in pairs for x in p}):
        if el[a] != "C" or len(nb[a]) < 3:
            continue
        n1, n2, n3 = sorted(nb[a])[:3]
        out[a] = int(np.sign((X[n1] - X[a]) @ np.cross(X[n2] - X[a], X[n3] - X[a])))
    return out


def inertia(el, X):
    m = np.array([MASS[e] for e in el]) * W.AMU
    c = (m[:, None] * X).sum(0) / m.sum()
    Y = (X - c) * 1e-10
    I = np.zeros((3, 3))
    for mi, r in zip(m, Y):
        I += mi * (r @ r * np.eye(3) - np.outer(r, r))
    return np.sort(np.linalg.eigvalsh(I))


# ================================================================== thermochemistry
def qrrho(el, X, freqs_cm, T=W.T_K, sigma=1, **kw):
    """Gcorr (kcal/mol) = ZPE + H_th - T S at 1 atm, ideal gas, quasi-RRHO entropy (Grimme 2012). Imaginary modes skipped."""
    p = dict(QRRHO, **kw)
    kT = W.KB * T
    R = W.R_KCAL * 4184.0                                   # J/(mol K)
    m = sum(MASS[e] for e in el) * W.AMU
    qt = (2 * math.pi * m * kT / W.H ** 2) ** 1.5 * kT / W.P_STD
    S_t = R * (math.log(qt) + 2.5)
    I = inertia(el, X)
    if I[0] / I[2] < 1e-6:                                   # linear
        S_r = R * (math.log(8 * math.pi ** 2 * I[2] * kT / (sigma * W.H ** 2)) + 1.0)
        H_r = R * T
    else:
        qr = math.sqrt(math.pi * I.prod()) / sigma * (8 * math.pi ** 2 * kT / W.H ** 2) ** 1.5
        S_r = R * (math.log(qr) + 1.5)
        H_r = 1.5 * R * T
    zpe = Hv = Sv = 0.0
    for f in freqs_cm:
        if f <= 0:
            continue
        nu = f * W.C_CM
        x = W.H * nu / kT
        zpe += 0.5 * W.H * nu * W.NA
        Hv += W.H * nu * W.NA / math.expm1(x)
        s_h = R * (x / math.expm1(x) - math.log(-math.expm1(-x)))
        mu = W.H / (8 * math.pi ** 2 * nu)
        mup = mu * p["bav"] / (mu + p["bav"])
        s_f = R * (0.5 + math.log(math.sqrt(8 * math.pi ** 3 * mup * kT / W.H ** 2)))
        w = 1.0 / (1.0 + (p["w0"] / f) ** p["alpha"])
        Sv += w * s_h + (1 - w) * s_f
    H = 2.5 * R * T + H_r + Hv + zpe
    S = S_t + S_r + Sv
    return (H - T * S) / 4184.0


# ================================================================== ORCA output
def orca_parse(p):
    t = Path(p).read_text(errors="replace")
    r = dict(normal="****ORCA TERMINATED NORMALLY****" in t, converged="THE OPTIMIZATION HAS CONVERGED" in t)
    e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", t)
    r["E"] = float(e[-1]) if e else None
    c = re.findall(r"Total Energy after SMD CDS correction\s*=?\s*(-?\d+\.\d+)", t)
    r["E_cds"] = float(c[-1]) if c else None
    g = re.findall(r"G-E\(el\)\s+\.\.\.\s+(-?\d+\.\d+)\s+Eh", t)
    r["orca_GmE"] = float(g[-1]) * W.HARTREE_KCAL if g else None
    t1 = re.findall(r"T1 diagnostic\s+\.\.\.\s+(\d+\.\d+)", t)
    r["T1"] = float(t1[-1]) if t1 else None
    k = t.rfind("VIBRATIONAL FREQUENCIES")
    fr = []
    if k >= 0:
        for line in t[k:].split("\n")[1:]:
            mm = re.match(r"^\s*(\d+):\s+(-?\d+\.\d+)\s+cm\*\*-1", line)
            if mm:
                fr.append(float(mm.group(2)))
            elif fr and line.strip() and not line.strip().startswith("Scaling"):
                if not re.match(r"^\s*\d+:", line):
                    break
    r["freqs"] = fr
    k = t.rfind("NORMAL MODES")
    modes = {}
    if k >= 0 and fr:
        cols = None
        for line in t[k:].split("\n")[1:]:
            if "IR SPECTRUM" in line:
                break
            s = line.split()
            if s and all(re.fullmatch(r"\d+", v) for v in s):
                cols = [int(v) for v in s]
            elif cols and len(s) == len(cols) + 1 and re.fullmatch(r"\d+", s[0]):
                for ci, v in zip(cols, s[1:]):
                    modes.setdefault(ci, {})[int(s[0])] = float(v)
        n3 = len(fr)
        r["modes"] = {ci: np.array([d[i] for i in range(n3)]) for ci, d in modes.items() if len(d) == n3}
    else:
        r["modes"] = {}
    return r


def mode_check(X, mode, pairs):
    U = mode.reshape(-1, 3)
    d = []
    for a, b in pairs:
        e = (X[a] - X[b]) / np.linalg.norm(X[a] - X[b])
        d.append(float(e @ (U[a] - U[b])))
    ok = all(abs(v) >= 0.02 for v in d) and (d[0] > 0) == (d[1] > 0)
    return ok, d


# ================================================================== inputs
def orca_input(kind, solvent, start_xyz, ts_bond=None, nc=NC, maxcore=MAXCORE):
    smd = solvent is not None and kind in ("optts", "opt", "smd")
    kw = {"optts": f"{DFT} OptTS Freq", "opt": f"{DFT} Opt Freq", "smd": DFT, "gas": DFT, "dl": DLPNO}[kind]
    s = f"! {kw}" + (f" CPCM({solvent})" if smd else "") + "\n"
    s += f"%maxcore {maxcore}\n%pal nprocs {nc} end\n"
    if smd:
        s += f'%cpcm\n  smd true\n  SMDsolvent "{solvent}"\nend\n'
    if kind == "optts":
        s += f"%geom\n  Calc_Hess true\n  Recalc_Hess 5\n  MaxIter 200\n  TS_Mode {{B {ts_bond[0]} {ts_bond[1]}}} end\nend\n"
    elif kind == "opt":
        s += "%geom\n  MaxIter 200\nend\n"
    s += f"* xyzfile 0 1 {start_xyz}\n"
    return s


def run_sh(kind):
    """run.sh of one calc dir: node-local work dir, outputs copied back; env from $WL/env/precise_env.sh (Phase 0)."""
    if kind == "crest":
        body = ('cp start.xyz *.inp "$T"/ 2>/dev/null || cp start.xyz "$T"/\ncd "$T"\n'
                '"$CREST_BIN" start.xyz $(cat "$D/crest_args") --T "$NC" > "$D/out.txt" 2>&1\nrc=$?\n'
                'cp crest_conformers.xyz crest_best.xyz "$D"/ 2>/dev/null\n')
    else:
        body = ('cp in.inp start.xyz "$T"/\ncd "$T"\n"$ORCA_BIN" in.inp > "$D/out.txt" 2>&1\nrc=$?\n'
                'cp in.xyz in.hess in_trj.xyz "$D"/ 2>/dev/null\n')
    return ("#!/bin/bash\n# precise.py calc: one CREST or ORCA run in a node-local folder\nset -u\n"
            'D=$(cd "$(dirname "$0")" && pwd)\nsource "${WL_ENV:-/gpfs/tmp_cpu2/yeseo1ee/wetlab/env/precise_env.sh}"\n'
            'NC=${NC:-16}\nT=$(mktemp -d "${TMPDIR:-/tmp}/wl.XXXXXX")\ncd "$D"\n' + body +
            'rm -rf "$T"\nexit $rc\n')


def write_calc(d, kind, el, X, inp=None, crest_args=None, cinp=None):
    d = W.guard(d)
    d.mkdir(parents=True, exist_ok=True)
    if (d / ".done").exists():
        return False
    W.write_atomic(d / "start.xyz", xyz_text(el, X))
    if kind == "crest":
        W.write_atomic(d / "crest_args", crest_args + "\n")
        if cinp:
            W.write_atomic(d / "constrain.inp", cinp)
    else:
        W.write_atomic(d / "in.inp", inp)
    W.write_atomic(d / "run.sh", run_sh(kind))
    os.chmod(d / "run.sh", 0o755)
    return True


def state(d):
    d = Path(d)
    for s in ("done", "fail", "fail_wall"):
        if (d / f".{s}").exists():
            return s
    return "claimed" if (d / ".claim").exists() else ("todo" if (d / "run.sh").exists() else "absent")


# ================================================================== plan
def lab_table():
    T = pd.read_csv(W.RES / "E_labels_3ch.csv", keep_default_na=False)
    T = T[T.status == "ok"].copy()
    T["barrier"] = T.barrier.astype(float)
    return T


def bundle(k):
    g2 = W.read_json(W.RES / "E_G2.json")
    if k >= len(g2["passed"]):
        raise SystemExit(f"STOP: no G2-passing bundle number {k} (passed: {g2['passed']})")
    y0, yi = g2["passed"][k].split("|")
    s = W.read_json(W.RES / "E_G1.json")["Y0"][y0]["s_star"]
    return y0, yi, s


def cmd_plan(name, k, solvent):
    y0, yi, s = bundle(k)
    lab = lab_table()
    if name == "probe":
        rx = [("8A", "Ph", y0, "toluene"), ("8B", "Ph", y0, "toluene")]
    elif name == "set0":
        rx = [("8A", x, y0, sv) for sv in W.SOLVENTS for x in W.X_LABELS]
    elif name == "sets":
        if solvent not in W.SOLVENTS:
            raise SystemExit("sets needs --solvent (solvent 1 of results/F_G3a.json)")
        rx = [("8A", x, yi, solvent) for x in W.X_LABELS] + [("8B", x, y0, solvent) for x in W.X_LABELS]
    else:
        raise SystemExit(f"unknown plan {name}")
    out, miss = [], []
    for core, x, y, sv in rx:
        g = lab[(lab.core == core) & (lab.R1 == x) & (lab.R2 == y)]
        if not len(g):
            miss.append((core, x, y))
            continue
        b0 = g.barrier.min()
        keep = g[g.barrier <= b0 + W.PRECISE_WINDOW].sort_values("barrier")
        out.append(dict(core=core, X=x, Y=y, solvent=sv, seeds=keep.job_id.tolist(), labels=keep.label.tolist(),
                        label_barriers=[round(v, 3) for v in keep.barrier], dropped_labels=int(len(g) - len(keep))))
    if miss:
        raise SystemExit(f"STOP: reactions without an ok label-level TS: {miss}")
    plan = dict(name=name, bundle=k, Y0=y0, YI=yi, s_star=s, reactions=out, when=time.strftime("%Y-%m-%d %H:%M"))
    W.write_json(W.WP / "plans" / f"{name}.json", plan)
    print(f"plan {name}: bundle {y0}|{yi} s* {s}; {len(out)} reaction-solvents, "
          f"{sum(len(r['seeds']) for r in out)} TS seeds (label-level TS within {W.PRECISE_WINDOW} kcal/mol)")
    return 0


def load_plan(name):
    return W.read_json(W.WP / "plans" / f"{name}.json")


def label_records():
    return {r["job_id"]: r for r in json.load(open(R_LABELS))}


def grid():
    return pd.read_csv(W.RES / "A_grid.csv", keep_default_na=False, dtype=str).set_index("job_id")


def molecules(plan):
    """reactant species of the plan: {name: smiles}; nitrone E and Z separately."""
    from rdkit import Chem
    from rdkit.Chem import rdCIPLabeler
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    g = grid()
    out = {}
    for r in plan["reactions"]:
        row = g.loc[r["seeds"][0]]
        m = Chem.MolFromSmiles(row["dipole_smiles"])
        for iso in EnumerateStereoisomers(m, options=StereoEnumerationOptions(onlyUnassigned=True)):
            rdCIPLabeler.AssignCIPLabels(iso)
            cip = [b.GetProp("_CIPCode") for b in iso.GetBonds() if b.HasProp("_CIPCode")]
            if len(cip) != 1:
                raise SystemExit(f"STOP: nitrone {row['dipole_smiles']} has {len(cip)} stereo double bonds")
            out[f"nitrone_{r['X']}_{cip[0]}"] = Chem.MolToSmiles(iso)
        kind = "styrene" if r["core"] == "8A" else "norbornene"
        out[f"{kind}_{r['Y'] if r['core'] == '8A' else r['Y']}"] = row["dipolarophile_smiles"]
    return out


def species_of(r):
    k = "styrene" if r["core"] == "8A" else "norbornene"
    return [f"nitrone_{r['X']}_Z", f"nitrone_{r['X']}_E", f"{k}_{r['Y']}"]


def embed(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ps = AllChem.ETKDGv3()
    ps.randomSeed = EMBED_SEED
    if AllChem.EmbedMolecule(m, ps) != 0:
        raise SystemExit(f"STOP: embedding failed for {smiles}")
    AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    el = [a.GetSymbol() for a in m.GetAtoms()]
    return el, m.GetConformer().GetPositions()


# ================================================================== steps
def ts_dirs(job, sv):
    return W.WP / "ts" / job / sv


def mol_dirs(name, sv):
    return W.WP / "mol" / name / sv


def cmd_crest(name):
    plan = load_plan(name)
    recs = label_records()
    tasks = []
    for r in plan["reactions"]:
        sv = r["solvent"]
        for job in r["seeds"]:
            el, X = read_xyz(AGG / "geometries" / job / "ts.xyz")
            pr = forming_pairs(recs[job], el, X)
            cinp = "$constrain\n  force constant=%.2f\n" % FC + "".join(
                f"  distance: {a + 1}, {b + 1}, {np.linalg.norm(X[a] - X[b]):.4f}\n" for a, b in pr) + "$end\n"
            d = ts_dirs(job, sv) / "crest"
            if write_calc(d, "crest", el, X, crest_args=f"--gfn2 --alpb {W.ALPB[sv]} --cinp constrain.inp --noreftopo",
                          cinp=cinp):
                tasks.append(d)
            W.write_json(ts_dirs(job, sv) / "seed.json", dict(job_id=job, pairs=pr, label=recs[job]["ts_id"],
                                                               signs={str(k): v for k, v in chir_signs(el, X, pr).items()}))
    for nm, smi in molecules(plan).items():
        for sv in sorted({r["solvent"] for r in plan["reactions"] if nm in species_of(r)}):
            el, X = embed(smi)
            if nm.startswith("nitrone"):
                at = nitrone_atoms_mol(el, X)
                if at is None or ez(X, at) != nm[-1]:
                    raise SystemExit(f"STOP: embedded {nm} is not {nm[-1]} ({smi})")
            d = mol_dirs(nm, sv) / "crest"
            if write_calc(d, "crest", el, X, crest_args=f"--gfn2 --alpb {W.ALPB[sv]}"):
                tasks.append(d)
            W.write_json(mol_dirs(nm, sv) / "mol.json", dict(name=nm, smiles=smi))
    return write_tasks(name, "crest", tasks)


def write_tasks(name, step, dirs):
    p = W.WP / "tasks" / f"{name}_{step}.txt"
    W.write_atomic(p, "".join(f"{d}\n" for d in dirs))
    print(f"{step}: {len(dirs)} calcs -> {p}")
    return 0


def crest_pick(d, seed=None):
    f = d / "crest_conformers.xyz"
    if state(d) != "done" or not f.is_file():
        return None
    C = read_multi_xyz(f)
    e0 = min(c[0] for c in C)
    keep = [c for c in C if (c[0] - e0) * W.HARTREE_KCAL <= CONF_WIN_XTB][:N_CONF]
    out = [(c[1], c[2]) for c in keep]
    if seed is not None:
        out = [seed] + out
    return out


def cmd_opt(name):
    plan = load_plan(name)
    tasks, missing = [], []
    for r in plan["reactions"]:
        sv = r["solvent"]
        for job in r["seeds"]:
            base = ts_dirs(job, sv)
            sd = W.read_json(base / "seed.json")
            el0, X0 = read_xyz(AGG / "geometries" / job / "ts.xyz")
            confs = crest_pick(base / "crest", seed=(el0, X0))
            if confs is None:
                missing.append(str(base / "crest"))
                continue
            pr = [tuple(p) for p in sd["pairs"]]
            for i, (el, X) in enumerate(confs):
                dd = [np.linalg.norm(X[a] - X[b]) for a, b in pr]
                tb = pr[int(np.argmin(dd))]
                d = base / f"c{i}" / "opt"
                if write_calc(d, "orca", el, X, inp=orca_input("optts", sv, "start.xyz", ts_bond=tb)):
                    tasks.append(d)
    for nm in sorted({s for r in plan["reactions"] for s in species_of(r)}):
        for sv in sorted({r["solvent"] for r in plan["reactions"] if nm in species_of(r)}):
            base = mol_dirs(nm, sv)
            confs = crest_pick(base / "crest")
            if confs is None:
                missing.append(str(base / "crest"))
                continue
            for i, (el, X) in enumerate(confs):
                d = base / f"c{i}" / "opt"
                if write_calc(d, "orca", el, X, inp=orca_input("opt", sv, "start.xyz")):
                    tasks.append(d)
    if missing:
        print(f"STOP: CREST not done for {len(missing)}: {missing[:5]}")
        return 3
    return write_tasks(name, "opt", tasks)


def check_ts(d, sd):
    """-> (ok, reason, info) for one optimized TS conformer."""
    o = orca_parse(d / "out.txt")
    if not (o["normal"] and o["converged"] and (d / "in.xyz").is_file()):
        return False, "not converged / abnormal end", o
    if o["E_cds"] is None or abs(o["E"] - o["E_cds"]) > 1e-6:
        return False, "SMD check", o
    el, X = read_xyz(d / "in.xyz")
    pr = [tuple(p) for p in sd["pairs"]]
    im = [(i, f) for i, f in enumerate(o["freqs"]) if f < 0]
    if len(im) != 1 or abs(im[0][1]) < 100:
        return False, f"imaginary modes {[round(f, 1) for _, f in im]}", o
    ok, dv = mode_check(X, o["modes"][im[0][0]], pr)
    if not ok:
        return False, f"mode not along both forming bonds {dv}", o
    dist = [float(np.linalg.norm(X[a] - X[b])) for a, b in pr]
    if not all(1.7 <= v <= 3.0 for v in dist):
        return False, f"forming distances {dist}", o
    sg = chir_signs(el, X, pr)
    if {str(k): v for k, v in sg.items()} != sd["signs"]:
        return False, "stereo label changed", o
    frags = components(len(el), bonds(el, X, skip=pr))
    if len(frags) != 2:
        return False, f"{len(frags)} fragments", o
    nat = None
    for f in frags:
        nat = nitrone_atoms(el, X, f, pr) or nat
    if nat is None:
        return False, "nitrone atoms not found", o
    o.update(el=el, X=X, frags=frags, dist=dist, imag=im[0][1], ez=ez(X, nat),
             nitrone_frag=[i for i, f in enumerate(frags) if nat[2] in f][0], I=inertia(el, X).tolist())
    return True, "", o


def check_mol(d, nm):
    o = orca_parse(d / "out.txt")
    if not (o["normal"] and o["converged"] and (d / "in.xyz").is_file()):
        return False, "not converged / abnormal end", o
    if o["E_cds"] is None or abs(o["E"] - o["E_cds"]) > 1e-6:
        return False, "SMD check", o
    if any(f < 0 for f in o["freqs"]):
        return False, f"imaginary {[f for f in o['freqs'] if f < 0]}", o
    el, X = read_xyz(d / "in.xyz")
    if nm.startswith("nitrone"):
        at = nitrone_atoms_mol(el, X)
        if at is None or ez(X, at) != nm[-1]:
            return False, "nitrone isomer changed", o
    o.update(el=el, X=X, I=inertia(el, X).tolist())
    return True, "", o


def dedupe(items):
    """items [(key, G_kcal, E_kcal, I)] -> keys kept (|dE| < 0.05 kcal/mol and inertia within 1 % = duplicate)."""
    kept = []
    for k, g, e, I in sorted(items, key=lambda t: t[1]):
        if any(abs(e - e2) < 0.05 and np.all(np.abs(np.array(I) - np.array(I2)) / np.array(I2) < 0.01) for _, _, e2, I2 in kept):
            continue
        kept.append((k, g, e, I))
    return [k for k, *_ in kept]


def conf_dirs(base):
    return sorted((p for p in base.glob("c*") if p.is_dir() and re.fullmatch(r"c\d+", p.name)), key=lambda p: int(p.name[1:]))


def cmd_sp(name):
    """checks of every optimized conformer; gas DFT SP for all that pass; DLPNO SP within DL_WIN (DFT G)."""
    plan = load_plan(name)
    tasks, rep, notdone = [], {"ts": {}, "mol": {}}, []
    for r in plan["reactions"]:
        sv = r["solvent"]
        cand = []
        for job in r["seeds"]:
            base = ts_dirs(job, sv)
            sd = W.read_json(base / "seed.json")
            for c in conf_dirs(base):
                st = state(c / "opt")
                if st in ("todo", "claimed", "fail_wall", "absent"):
                    notdone.append(str(c / "opt"))
                    continue
                ok, why, o = check_ts(c / "opt", sd) if st == "done" else (False, "ORCA failed", {})
                rep["ts"][str(c)] = why or "ok"
                if ok:
                    g = o["E"] * W.HARTREE_KCAL + qrrho(o["el"], o["X"], o["freqs"])
                    cand.append((c, g, o["E"] * W.HARTREE_KCAL, o["I"], o))
        keep = set(dedupe([(str(c), g, e, I) for c, g, e, I, _ in cand]))
        g0 = min((g for c, g, *_ in cand if str(c) in keep), default=None)
        for c, g, e, I, o in cand:
            if str(c) not in keep:
                rep["ts"][str(c)] = "duplicate"
                continue
            for k, X in (("gas", o["X"]),):
                if write_calc(c / k, "orca", o["el"], X, inp=orca_input("gas", None, "start.xyz")):
                    tasks.append(c / k)
            if g - g0 <= DL_WIN:
                fr = o["frags"]
                for k, idx in (("dl", list(range(len(o["el"])))), ("f1", fr[0]), ("f2", fr[1])):
                    if write_calc(c / k, "orca", [o["el"][i] for i in idx], o["X"][idx], inp=orca_input("dl", None, "start.xyz")):
                        tasks.append(c / k)
                W.write_json(c / "frags.json", dict(frags=fr, nitrone_frag=o["nitrone_frag"], ez=o["ez"], imag=o["imag"],
                                                    dist=o["dist"]))
    for nm in sorted({s for r in plan["reactions"] for s in species_of(r)}):
        for sv in sorted({r["solvent"] for r in plan["reactions"] if nm in species_of(r)}):
            base = mol_dirs(nm, sv)
            cand = []
            for c in conf_dirs(base):
                st = state(c / "opt")
                if st != "done":
                    if st != "fail":
                        notdone.append(str(c / "opt"))
                    rep["mol"][str(c)] = st
                    continue
                ok, why, o = check_mol(c / "opt", nm)
                rep["mol"][str(c)] = why or "ok"
                if ok:
                    cand.append((c, o["E"] * W.HARTREE_KCAL + qrrho(o["el"], o["X"], o["freqs"]), o["E"] * W.HARTREE_KCAL,
                                 o["I"], o))
            keep = set(dedupe([(str(c), g, e, I) for c, g, e, I, _ in cand]))
            g0 = min((g for c, g, *_ in cand if str(c) in keep), default=None)
            for c, g, e, I, o in cand:
                if str(c) not in keep:
                    rep["mol"][str(c)] = "duplicate"
                    continue
                if write_calc(c / "gas", "orca", o["el"], o["X"], inp=orca_input("gas", None, "start.xyz")):
                    tasks.append(c / "gas")
                if g - g0 <= DL_WIN and write_calc(c / "dl", "orca", o["el"], o["X"], inp=orca_input("dl", None, "start.xyz")):
                    tasks.append(c / "dl")
    W.write_json(W.WP / "checks" / f"{name}_sp.json", rep)
    vc = pd.Series(list(rep["ts"].values()) + list(rep["mol"].values())).value_counts().to_dict()
    print(f"sp: checks {vc}")
    if notdone:
        print(f"STOP: opt not finished for {len(notdone)}: {notdone[:5]}")
        return 3
    return write_tasks(name, "sp", tasks)


def cmd_status(name):
    rows = []
    for p in sorted((W.WP / "tasks").glob(f"{name}_*.txt")):
        for d in p.read_text().split():
            d = Path(d)
            ch = 0.0
            if (d / ".cost").is_file():
                c, s = (d / ".cost").read_text().split()[:2]
                ch = int(c) * float(s) / 3600
            rows.append(dict(step=p.stem.split("_")[-1], state=state(d), core_h=ch))
    T = pd.DataFrame(rows)
    if len(T):
        print(T.groupby(["step", "state"]).agg(n=("state", "size"), core_h=("core_h", "sum")).round(1).to_string())
    return 0


def cmd_reset(name):
    n = 0
    for p in sorted((W.WP / "tasks").glob(f"{name}_*.txt")):
        for d in p.read_text().split():
            d = Path(d)
            if state(d) != "fail_wall":
                continue
            trj = d / "in_trj.xyz"
            if trj.is_file() and (d / "in.inp").is_file():
                last = read_multi_xyz_any(trj)[-1]
                W.write_atomic(d / "start.xyz", xyz_text(*last))
            for f in (".fail_wall", ".claim"):
                q = d / f
                if q.is_dir():
                    import shutil
                    shutil.rmtree(q)
                elif q.exists():
                    q.unlink()
            n += 1
    print(f"reset {n} wall-killed calcs (OptTS / Opt restart from the last geometry of in_trj.xyz)")
    return 0


def read_multi_xyz_any(p):
    L = Path(p).read_text().split("\n")
    out, i = [], 0
    while i < len(L) and L[i].strip():
        n = int(L[i].split()[0])
        el = [s.split()[0] for s in L[i + 2:i + 2 + n]]
        X = np.array([[float(v) for v in s.split()[1:4]] for s in L[i + 2:i + 2 + n]])
        out.append((el, X))
        i += 2 + n
    return out


# ================================================================== assemble
def energy(d):
    if state(d) != "done":
        return None
    o = orca_parse(d / "out.txt")
    return o["E"] * W.HARTREE_KCAL if o["normal"] and o["E"] is not None else None


def mol_ensemble(nm, sv):
    """-> dict(G_ens, ref=dict(E_dl, dGsolv, Gcorr, G), n, G_list) on DLPNO-complete conformers; None if none."""
    base = mol_dirs(nm, sv)
    rows = []
    for c in conf_dirs(base):
        e_dl, e_gas = energy(c / "dl"), energy(c / "gas")
        if e_dl is None or e_gas is None or state(c / "opt") != "done":
            continue
        ok, _, o = check_mol(c / "opt", nm)
        if not ok:
            continue
        gc = qrrho(o["el"], o["X"], o["freqs"]) + SS
        ds = o["E"] * W.HARTREE_KCAL - e_gas
        rows.append(dict(conf=c.name, E_dl=e_dl, dGsolv=ds, Gcorr=gc, G=e_dl + ds + gc, T1=orca_parse(c / "dl" / "out.txt")["T1"],
                         orca_GmE=o["orca_GmE"], own_GmE=qrrho(o["el"], o["X"], o["freqs"])))
    if not rows:
        return None
    G = np.array([r["G"] for r in rows])
    ref = rows[int(G.argmin())]
    gens = float(G.min() - W.rt() * math.log(np.exp(-(G - G.min()) / W.rt()).sum()))
    return dict(G_ens=gens, ref=ref, n=len(rows), confs=rows)


def cmd_assemble(name):
    plan = load_plan(name)
    g = grid()
    ts_rows, rx_rows, stop = [], [], []
    for r in plan["reactions"]:
        sv = r["solvent"]
        sp = species_of(r)
        ens = {k: mol_ensemble(k, sv) for k in sp}
        if any(v is None for v in ens.values()):
            stop.append(f"{r['core']} {r['X']} {r['Y']} {sv}: reactant ensemble missing {[k for k, v in ens.items() if v is None]}")
            continue
        iso = "Z" if ens[sp[0]]["G_ens"] <= ens[sp[1]]["G_ens"] else "E"
        nit, alk = ens[sp[0] if iso == "Z" else sp[1]], ens[sp[2]]
        conf_term = (nit["ref"]["G"] - nit["G_ens"]) + (alk["ref"]["G"] - alk["G_ens"])
        T = []
        for job in r["seeds"]:
            base = ts_dirs(job, sv)
            sd = W.read_json(base / "seed.json")
            for c in conf_dirs(base):
                if not (c / "frags.json").is_file():
                    continue
                e = {k: energy(c / k) for k in ("dl", "f1", "f2", "gas")}
                if any(v is None for v in e.values()):
                    continue
                ok, why, o = check_ts(c / "opt", sd)
                if not ok:
                    continue
                fj = W.read_json(c / "frags.json")
                nf = fj["nitrone_frag"]
                e_f = {nf: e["f1"] if nf == 0 else e["f2"], 1 - nf: e["f2"] if nf == 0 else e["f1"]}
                strain = (e_f[nf] - nit["ref"]["E_dl"]) + (e_f[1 - nf] - alk["ref"]["E_dl"])
                inter = e["dl"] - e["f1"] - e["f2"]
                solv = (o["E"] * W.HARTREE_KCAL - e["gas"]) - nit["ref"]["dGsolv"] - alk["ref"]["dGsolv"]
                thermal = (qrrho(o["el"], o["X"], o["freqs"]) + SS) - nit["ref"]["Gcorr"] - alk["ref"]["Gcorr"]
                dg = strain + inter + solv + thermal + conf_term
                G_ts = e["dl"] + (o["E"] * W.HARTREE_KCAL - e["gas"]) + qrrho(o["el"], o["X"], o["freqs"]) + SS
                direct = G_ts - nit["G_ens"] - alk["G_ens"]
                if abs(direct - dg) > 1e-6:
                    stop.append(f"closure {c}: {direct - dg}")
                lab = g.at[job, "label"]
                T.append(dict(core=r["core"], X=r["X"], Y=r["Y"], solvent=sv, job_id=job, label=lab, regio=lab.split("_")[0],
                              conf=c.name, ez=fj["ez"], imag=fj["imag"], d1=fj["dist"][0], d2=fj["dist"][1], strain=strain,
                              inter=inter, solv=solv, thermal=thermal, conf_term=conf_term, dG=dg,
                              T1=orca_parse(c / "dl" / "out.txt")["T1"]))
        if not T:
            stop.append(f"{r['core']} {r['X']} {r['Y']} {sv}: no TS conformer passed")
            continue
        D = pd.DataFrame(T)
        res = dict(core=r["core"], X=r["X"], Y=r["Y"], solvent=sv, n_ts=len(D), nitrone_ref=iso,
                   dG_EZ=ens[sp[1]]["G_ens"] - ens[sp[0]]["G_ens"])
        for tag, sub in (("all", D), ("same", D[D.ez == iso])):
            if not len(sub):
                res[f"barrier_{tag}"] = float("nan")
                continue
            dgv = sub.dG.to_numpy()
            m = dgv.min()
            w = np.exp(-(dgv - m) / W.rt())
            w /= w.sum()
            eff = float(m - W.rt() * math.log(np.exp(-(dgv - m) / W.rt()).sum()))
            res[f"barrier_{tag}"] = eff
            if tag == "all":
                D["w"] = w
                for ch in ("strain", "inter", "solv", "thermal", "conf_term"):
                    res[ch] = float((w * sub[ch]).sum())
                res["mix"] = eff - float((w * dgv).sum())
                res["rest"] = res["thermal"] + res["conf_term"] + res["mix"]
                res["barrier"] = eff
                res["closure"] = res["strain"] + res["inter"] + res["solv"] + res["rest"] - eff
                sh = D.groupby("regio").w.sum()
                res["major_regio"], res["major_regio_share"] = str(sh.idxmax()), float(sh.max())
                res["label_shares"] = json.dumps(D.groupby("label").w.sum().round(4).to_dict())
                res["max_T1"] = float(D.T1.max()) if D.T1.notna().any() else None
        res["all_minus_same"] = res["barrier_all"] - res["barrier_same"] if res["barrier_same"] == res["barrier_same"] else None
        if res["all_minus_same"] is None or abs(res["all_minus_same"]) > ALL_SAME_TOL:
            stop.append(f"{r['core']} {r['X']} {r['Y']} {sv}: all - same nitrone isomer = {res['all_minus_same']}")
        k = 1.380649e-23 * W.T_K / 6.62607015e-34 * math.exp(-res["barrier"] / W.rt())
        res.update(k_M1s1=k, t_half_h_1M=math.log(2) / k / 3600, t_half_h_0p2M=math.log(2) / (0.2 * k) / 3600)
        rx_rows.append(res)
        ts_rows += D.to_dict("records")
    W.write_csv(W.RES / f"F_{name}_ts.csv", pd.DataFrame(ts_rows))
    W.write_csv(W.RES / f"F_{name}_rxn.csv", pd.DataFrame(rx_rows))
    rep = dict(plan=name, n_reactions=len(rx_rows), n_ts=len(ts_rows), stop=stop, ss_kcal=SS, rt=W.rt())
    W.write_json(W.RES / f"F_{name}.json", rep)
    print(json.dumps(rep, indent=1, default=str)[:3000])
    return 3 if stop else 0


# ================================================================== gates
def prow(T, core, y, sv, sig):
    d = T[(T.core == core) & (T.Y == y) & (T.solvent == sv)].copy()
    if sorted(d.X) != sorted(W.X_LABELS):
        return None
    d["sigma"] = d.X.map(sig)
    return d.sort_values("sigma").reset_index(drop=True)


def k4(row, s):
    import score as S
    x = row.sigma.to_numpy(float)
    return {c: S.kink(x, row[c].to_numpy(float), s) for c in ("strain", "inter", "solv", "rest", "barrier")}


def f4(sh_k, sh_0, ch):
    d = {c: abs(sh_k[c]["db"] - sh_0[c]["db"]) for c in ("strain", "inter", "solv", "rest")}
    tot = sum(d.values())
    return d[ch] / tot if tot > 1e-12 else float("nan")


def m_ge(v, t):
    return (v - t) / t


def m_le(v, t):
    return (t - v) / t


def spread(row):
    return float(row.barrier.max() - row.barrier.min())


def all_rxn():
    fs = sorted(W.RES.glob("F_*_rxn.csv"))
    T = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    return T.drop_duplicates(["core", "X", "Y", "solvent"], keep="last") if len(T) else T


def cmd_gate(which):
    sig = W.sigma_table()
    T = all_rxn()
    if which == "g3a":
        plan = load_plan("set0")
        y0, s = plan["Y0"], plan["s_star"]
        per = {}
        for sv in W.SOLVENTS:
            row = prow(T, "8A", y0, sv, sig)
            if row is None:
                per[sv] = dict(complete=False)
                continue
            sh = k4(row, s)
            m0 = {"K_strain": m_ge(sh["strain"]["K"], W.TAU_K), "K_inter": m_ge(sh["inter"]["K"], W.TAU_K),
                  "K_barrier": m_le(sh["barrier"]["K"], W.TAU_S), "spread": m_le(spread(row), W.spread_max())}
            if not ((sh["strain"]["db"] > 0 > sh["inter"]["db"]) or (sh["strain"]["db"] < 0 < sh["inter"]["db"])):
                m0["sign_strain_inter"] = -1.0
            per[sv] = dict(complete=True, margins=m0, b_barrier=sh["barrier"]["b"], K={c: sh[c]["K"] for c in sh},
                           db={c: sh[c]["db"] for c in sh}, spread=spread(row), set0_pass=min(m0.values()) >= 0,
                           v_ok=(sh["barrier"]["K"] <= W.TAU_S and spread(row) <= W.spread_max()))
        pairs = []
        for s1 in W.SOLVENTS:
            for s2 in W.SOLVENTS:
                if s1 == s2 or not per[s1].get("complete") or not per[s2].get("complete"):
                    continue
                m = dict({f"s1:{k}": v for k, v in per[s1]["margins"].items()},
                         **{"s2:K_barrier": m_le(per[s2]["K"]["barrier"], W.TAU_S),
                            "s2:spread": m_le(per[s2]["spread"], W.spread_max()),
                            "V:slope_diff": m_ge(abs(per[s1]["b_barrier"] - per[s2]["b_barrier"]), W.TAU_V)})
                pairs.append(dict(s1=s1, s2=s2, weakest=min(m.values()), margins=m))
        pairs.sort(key=lambda p: -p["weakest"])
        best = pairs[0] if pairs and pairs[0]["weakest"] >= 0 else None
        out = dict(gate="G3a", Y0=y0, s_star=s, per_solvent=per, pairs=pairs, chosen=best, passes=best is not None)
        W.write_json(W.RES / "F_G3a.json", out)
        print(json.dumps(dict(passes=out["passes"], chosen=best and (best["s1"], best["s2"], round(best["weakest"], 3)),
                              set0_by_solvent={k: v.get("set0_pass") for k, v in per.items()})))
        return 0
    if which == "g3b":
        a = W.read_json(W.RES / "F_G3a.json")
        plan = load_plan("sets")
        s1, s, y0, yi = plan["reactions"][0]["solvent"], plan["s_star"], plan["Y0"], plan["YI"]
        if not a["chosen"] or a["chosen"]["s1"] != s1:
            raise SystemExit(f"STOP: plan 'sets' solvent {s1} is not the G3a solvent 1")
        r0, rI, rS = prow(T, "8A", y0, s1, sig), prow(T, "8A", yi, s1, sig), prow(T, "8B", y0, s1, sig)
        if rI is None or rS is None:
            raise SystemExit("STOP: Set I or Set S row incomplete at the precise level")
        h0, hI, hS = k4(r0, s), k4(rI, s), k4(rS, s)
        fI, fS = f4(hI, h0, "inter"), f4(hS, h0, "strain")
        m = {"I:K_barrier": m_ge(hI["barrier"]["K"], W.TAU_B), "I:f_inter": m_ge(fI, W.F_MIN) if fI == fI else -1.0,
             "S:K_barrier": m_ge(hS["barrier"]["K"], W.TAU_B), "S:f_strain": m_ge(fS, W.F_MIN) if fS == fS else -1.0,
             "I:spread": m_le(spread(rI), W.spread_max()), "S:spread": m_le(spread(rS), W.spread_max())}
        if not ((hI["barrier"]["db"] > 0 > hS["barrier"]["db"]) or (hI["barrier"]["db"] < 0 < hS["barrier"]["db"])):
            m["IS:sign_barrier"] = -1.0
        out = dict(gate="G3b", solvent=s1, s_star=s, margins=m, weakest=min(m.values()), passes=min(m.values()) >= 0,
                   f_inter=fI, f_strain=fS, K=dict(I={c: hI[c]["K"] for c in hI}, S={c: hS[c]["K"] for c in hS}),
                   db=dict(set0={c: h0[c]["db"] for c in h0}, I={c: hI[c]["db"] for c in hI}, S={c: hS[c]["db"] for c in hS}))
        W.write_json(W.RES / "F_G3b.json", out)
        print(json.dumps(dict(passes=out["passes"], weakest=round(out["weakest"], 3), f_inter=fI, f_strain=fS)))
        return 0
    if which == "g4":
        a, b = W.read_json(W.RES / "F_G3a.json"), W.read_json(W.RES / "F_G3b.json")
        plan = load_plan("sets")
        s1, s2 = a["chosen"]["s1"], a["chosen"]["s2"]
        rows = {"Set 0": ("8A", plan["Y0"], s1), "Set V": ("8A", plan["Y0"], s2), "Set I": ("8A", plan["YI"], s1),
                "Set S": ("8B", plan["Y0"], s1)}
        res = {}
        for k, (core, y, sv) in rows.items():
            row = prow(T, core, y, sv, sig)
            regs = row.major_regio.tolist()
            res[k] = dict(core=core, Y=y, solvent=sv, spread=spread(row), spread_ok=spread(row) <= W.spread_max(),
                          same_major_regio=len(set(regs)) == 1, major_regio=sorted(set(regs)),
                          min_major_share=float(row.major_regio_share.min()),
                          t_half_h_1M=dict(zip(row.X, row.t_half_h_1M.round(3))),
                          barrier=dict(zip(row.X, row.barrier.round(3))))
        ok = all(v["spread_ok"] and v["same_major_regio"] for v in res.values()) and b["passes"]
        out = dict(gate="G4", rows=res, passes=ok, spread_max=W.spread_max(),
                   note="reagent availability, solubility and analytics are the user's check")
        W.write_json(W.RES / "F_G4.json", out)
        print(json.dumps({k: (v["spread_ok"], v["same_major_regio"], round(v["spread"], 2)) for k, v in res.items()}))
        return 0
    raise SystemExit(f"unknown gate {which}")


def cmd_cost(name):
    plan = load_plan(name)
    per = []
    for r in plan["reactions"]:
        ch = 0.0
        for job in r["seeds"]:
            for f in ts_dirs(job, r["solvent"]).rglob(".cost"):
                c, s = f.read_text().split()[:2]
                ch += int(c) * float(s) / 3600
        per.append(dict(core=r["core"], X=r["X"], Y=r["Y"], solvent=r["solvent"], n_seeds=len(r["seeds"]), ts_core_h=ch))
    mol = 0.0
    for f in (W.WP / "mol").rglob(".cost"):
        c, s = f.read_text().split()[:2]
        mol += int(c) * float(s) / 3600
    P = pd.DataFrame(per)
    out = dict(plan=name, per_reaction=per, reactant_core_h_all_plans=mol)
    if name == "probe":
        c8a = P[P.core == "8A"].ts_core_h.mean()
        c8b = P[P.core == "8B"].ts_core_h.mean()
        mol_per = mol / max(1, len({(p.parents[2].name, p.parents[1].name) for p in (W.WP / "mol").rglob("opt")}))
        est = dict(set0_5_solvents=50 * c8a, setI=10 * c8a, setS=10 * c8b,
                   reactants=mol_per * (10 * 2 * 5 + 5 + 2))
        est["total"] = sum(est.values())
        out.update(core_h_8A=c8a, core_h_8B=c8b, estimate=est,
                   note="per reaction-solvent TS core-h of the 2 probe reactions x the row counts; reactants: per species-"
                        "solvent mean x 107 (10 nitrones E+Z x 5 solvents + Y0 styrene x 5 + YI styrene, Y0 norbornene)")
    W.write_json(W.RES / f"F_cost_{name}.json", out)
    print(json.dumps(out, indent=1, default=float)[:2500])
    return 0


# ================================================================== reagents
ARYL = {"p-NMe2": "4-(dimethylamino)", "p-OMe": "4-methoxy", "p-Me": "4-methyl", "Ph": "", "p-F": "4-fluoro",
        "p-Cl": "4-chloro", "p-CO2Me": "4-(methoxycarbonyl)", "p-CF3": "4-(trifluoromethyl)", "p-CN": "4-cyano",
        "p-NO2": "4-nitro", "p-Ac": "4-acetyl", "p-Bn": "4-benzyl", "p-Br": "4-bromo", "p-CHO": "4-formyl",
        "p-NH2": "4-amino", "p-OH": "4-hydroxy", "p-Ph": "4-phenyl", "p-SMe": "4-(methylsulfanyl)",
        "p-SiMe3": "4-(trimethylsilyl)", "p-Ts": "4-[(4-methylphenyl)sulfonyl]", "p-tBu": "4-tert-butyl"}


def cmd_reagents():
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdCIPLabeler, rdMolDescriptors
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    a = W.read_json(W.RES / "F_G3a.json")
    plan = load_plan("sets")
    g = grid()
    y0, yi = plan["Y0"], plan["YI"]
    items = []
    for x in W.X_LABELS:
        row = g[(g.core == "8A") & (g.R1 == x)].iloc[0]
        nit = Chem.MolFromSmiles(row.dipole_smiles)
        ar = f"{ARYL[x]}phenyl"
        for iso in EnumerateStereoisomers(nit, options=StereoEnumerationOptions(onlyUnassigned=True)):
            rdCIPLabeler.AssignCIPLabels(iso)
            if [b.GetProp("_CIPCode") for b in iso.GetBonds() if b.HasProp("_CIPCode")] == ["Z"]:
                items.append((f"(Z)-1-({ar})-N-methylmethanimine oxide [nitrone X = {x}]", Chem.MolToSmiles(iso),
                              "nitrone (Sets 0, I, S, V)"))
        if not row.dipole_smiles.startswith("C[N+]([O-])=C"):
            raise SystemExit(f"STOP: unexpected nitrone SMILES {row.dipole_smiles}")
        ald = Chem.MolFromSmiles("O=C" + row.dipole_smiles[len("C[N+]([O-])=C"):])
        items.append((f"{ARYL[x]}benzaldehyde [nitrone precursor, X = {x}]", Chem.MolToSmiles(ald), "precursor"))
    for core, y, role in (("8A", y0, "Set 0 / V dipolarophile"), ("8A", yi, "Set I dipolarophile"),
                          ("8B", y0, "Set S dipolarophile")):
        row = g[(g.core == core) & (g.R2 == y)].iloc[0]
        nm = f"{ARYL[y]}styrene" if core == "8A" else f"2-({ARYL[y]}phenyl)bicyclo[2.2.1]hept-2-ene"
        items.append((f"{nm} [Y = {y}]", row.dipolarophile_smiles, role))
    items.append(("N-methylhydroxylamine hydrochloride", "CNO.Cl", "precursor"))
    w = Chem.SDWriter(str(W.guard(W.RES / "G_reagents.sdf")))
    rows = []
    for nm, smi, role in items:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise SystemExit(f"STOP: SMILES does not parse for {nm}: {smi}")
        AllChem.Compute2DCoords(m)
        rdCIPLabeler.AssignCIPLabels(m)
        cip = [b.GetProp("_CIPCode") for b in m.GetBonds() if b.HasProp("_CIPCode")]
        m.SetProp("_Name", nm)
        m.SetProp("role", role)
        m.SetProp("smiles", smi)
        w.write(m)
        rows.append(dict(name=nm, role=role, smiles=smi, formula=rdMolDescriptors.CalcMolFormula(m),
                         mw=round(Descriptors.MolWt(m), 3), double_bond_cip=",".join(cip)))
    w.close()
    W.write_csv(W.RES / "G_reagents.csv", pd.DataFrame(rows))
    print(pd.DataFrame(rows).to_string())
    print(f"solvents: solvent 1 {a['chosen']['s1']}, solvent 2 {a['chosen']['s2']}")
    return 0


# ================================================================== Phase 0 smoke test (P-4)
SMOKE_TS = "TX248152"          # D1X nitrone/A grid row (Ph, p-SiMe3) with a label-level TS in analysis/d1x/results
WATER = (["O", "H", "H"], np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]))


def cmd_smoke(what):
    import tarfile
    root = W.WL / "smoke"
    if what == "inputs":
        dirs = []
        for sv in W.SOLVENTS:
            d = root / f"water_smd_{sv}"
            write_calc(d, "orca", *WATER, inp=orca_input("smd", sv, "start.xyz"))
            dirs.append(d)
        for k in ("gas", "dl"):
            d = root / f"water_{k}"
            write_calc(d, "orca", *WATER, inp=orca_input(k, None, "start.xyz"))
            dirs.append(d)
        lab = {r["job_id"]: r for r in json.load(open(W.REPO / "analysis" / "d1x" / "results" / "labels_d1x.json"))}
        with tarfile.open(W.REPO / "analysis" / "d1x" / "results" / "geometries_d1x.tar.gz") as t:
            f = root / "ts_seed.xyz"
            W.write_atomic(f, t.extractfile(f"geometries/{SMOKE_TS}/ts.xyz").read())
        el, X = read_xyz(f)
        pr = forming_pairs(lab[SMOKE_TS], el, X)
        cinp = "$constrain\n  force constant=%.2f\n" % FC + "".join(
            f"  distance: {a + 1}, {b + 1}, {np.linalg.norm(X[a] - X[b]):.4f}\n" for a, b in pr) + "$end\n"
        d = root / "crest_ts"
        write_calc(d, "crest", el, X, crest_args=f"--gfn2 --alpb {W.ALPB['toluene']} --cinp constrain.inp --noreftopo",
                   cinp=cinp)
        W.write_json(root / "crest_ts.json", dict(pairs=pr, d=[float(np.linalg.norm(X[a] - X[b])) for a, b in pr]))
        dirs.append(d)
        return write_tasks_path(root / "tasks.txt", dirs)
    rep, bad = {}, []
    for sv in W.SOLVENTS:
        d = root / f"water_smd_{sv}"
        t = (d / "out.txt").read_text(errors="replace") if (d / "out.txt").is_file() else ""
        o = orca_parse(d / "out.txt") if t else {}
        eps = re.findall(r"Epsilon\s+\.\.\.\s+([\d.]+)", t)
        r = dict(normal=o.get("normal"), E=o.get("E"), E_cds=o.get("E_cds"), epsilon=float(eps[-1]) if eps else None,
                 expected=W.SMD_EPS[sv], smd_word="SMD" in t)
        r["ok"] = bool(r["normal"] and r["E_cds"] is not None and abs(r["E"] - r["E_cds"]) < 1e-6 and r["epsilon"] is not None
                       and abs(r["epsilon"] - W.SMD_EPS[sv]) < 1e-3)
        rep[sv] = r
        if not r["ok"]:
            bad.append(sv)
    for k in ("gas", "dl"):
        o = orca_parse(root / f"water_{k}" / "out.txt") if (root / f"water_{k}" / "out.txt").is_file() else {}
        rep[k] = dict(normal=o.get("normal"), E=o.get("E"), T1=o.get("T1"))
        if not o.get("normal") or (k == "dl" and o.get("T1") is None):
            bad.append(k)
    if all(rep[sv]["ok"] for sv in W.SOLVENTS) and rep["gas"]["E"]:
        rep["dGsolv_water_kcal"] = {sv: (rep[sv]["E"] - rep["gas"]["E"]) * W.HARTREE_KCAL for sv in W.SOLVENTS}
    d = root / "crest_ts"
    cj = W.read_json(root / "crest_ts.json")
    if (d / "crest_conformers.xyz").is_file():
        C = read_multi_xyz(d / "crest_conformers.xyz")
        dev = max(abs(float(np.linalg.norm(c[2][a] - c[2][b])) - t) for c in C for (a, b), t in zip(cj["pairs"], cj["d"]))
        rep["crest_ts"] = dict(n_conformers=len(C), max_forming_distance_change_A=dev,
                               window_kcal=(max(c[0] for c in C) - min(c[0] for c in C)) * W.HARTREE_KCAL)
        if dev > 0.05:
            bad.append("crest constraint")
    else:
        rep["crest_ts"] = None
        bad.append("crest")
    rep["stop"] = bad
    W.write_json(W.RES / "P0_smoke.json", rep)
    print(json.dumps(rep, indent=1, default=str))
    return 3 if bad else 0


def write_tasks_path(p, dirs):
    W.write_atomic(p, "".join(f"{d}\n" for d in dirs))
    print(f"{len(dirs)} calcs -> {p}")
    return 0


# ================================================================== self-test
FAKE_OUT = """
               *****************
               * O   R   C   A *
               *****************
Total Energy after SMD CDS correction =   -100.123456789 Eh
FINAL SINGLE POINT ENERGY      -100.123456789
                    *** THE OPTIMIZATION HAS CONVERGED ***
-----------------------
VIBRATIONAL FREQUENCIES
-----------------------

Scaling factor for frequencies =  1.000000000  (already applied!)

     0:         0.00 cm**-1
     1:         0.00 cm**-1
     2:         0.00 cm**-1
     3:         0.00 cm**-1
     4:         0.00 cm**-1
     5:         0.00 cm**-1
     6:      -456.78 cm**-1 ***imaginary mode***
     7:        45.12 cm**-1
     8:       900.00 cm**-1

------------
NORMAL MODES
------------

                  0          1          2          3          4          5
      0       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      1       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      2       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      3       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      4       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      5       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      6       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      7       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      8       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
                  6          7          8
      0       0.500000   0.100000   0.000000
      1       0.000000   0.000000   0.000000
      2       0.000000   0.000000   0.000000
      3      -0.500000   0.100000   0.000000
      4       0.000000   0.000000   0.000000
      5       0.000000   0.000000   0.000000
      6       0.000000   0.000000   0.700000
      7       0.000000   0.000000   0.000000
      8       0.000000   0.000000   0.000000

-----------
IR SPECTRUM
-----------
G-E(el)                           ...      0.01234567 Eh      7.75 kcal/mol
                             ****ORCA TERMINATED NORMALLY****
"""


def cmd_selftest():
    import tarfile
    import tempfile
    fails = []
    # Sackur-Tetrode: Ar, 298.15 K: S_trans at 1 atm (code path) vs closed form; 1 bar value printed
    el, X = ["Ar"], np.zeros((1, 3))
    MASS["Ar"] = 39.948
    R = W.R_KCAL * 4184.0
    m = 39.948 * W.AMU
    kT = W.KB * W.T_K
    st = lambda p: R * (math.log((2 * math.pi * m * kT / W.H ** 2) ** 1.5 * kT / p) + 2.5)   # noqa: E731
    S_atm, S_bar = st(W.P_STD), st(1e5)
    print(f"Sackur-Tetrode Ar 298.15 K: {S_atm:.3f} J/(mol K) at 1 atm, {S_bar:.3f} at 1 bar")
    if abs(S_bar - 154.846) > 0.01:
        fails.append(f"Sackur-Tetrode Ar 1 bar {S_bar}")
    # qRRHO limits: high frequency -> harmonic, very low -> free rotor; monotone weight
    w = lambda f: 1 / (1 + (100 / f) ** 4)  # noqa: E731
    if not (w(1000) > 0.9999 and w(10) < 1e-3 and abs(w(100) - 0.5) < 1e-12):
        fails.append("qRRHO weight")
    # water (r 0.9572 A, angle 104.52 deg, fundamentals 1595 3657 3756 cm-1, sigma 2): S at 1 bar from H, G
    el = ["O", "H", "H"]
    X = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
    fr = [1595, 3657, 3756]
    zpe = sum(0.5 * W.H * f * W.C_CM * W.NA for f in fr) / 4184
    hv = sum(W.H * f * W.C_CM * W.NA / math.expm1(W.H * f * W.C_CM / kT) for f in fr) / 4184
    H = zpe + hv + 4 * W.rt()
    S_w = (H - qrrho(el, X, fr, sigma=2)) / W.T_K * 4184 + R * math.log(W.P_STD / 1e5)
    print(f"water S(298.15 K, 1 bar, sigma 2) = {S_w:.2f} J/(mol K) (CODATA key value 188.835)")
    if abs(S_w - 188.835) > 0.5:
        fails.append(f"water entropy {S_w}")
    # quasi-RRHO: a 20 cm-1 mode gets less entropy than the harmonic oscillator, a 2000 cm-1 mode the same
    g20, g20h = qrrho(el, X, fr + [20]), qrrho(el, X, fr + [20], w0=1e-9)
    g2k, g2kh = qrrho(el, X, fr + [2000]), qrrho(el, X, fr + [2000], w0=1e-9)
    if not (g20 > g20h and abs(g2k - g2kh) < 1e-6):
        fails.append("qRRHO low / high mode")
    # SS term
    print(f"1 atm -> 1 M per species: {SS:.4f} kcal/mol")
    if abs(SS - 1.8943) > 0.001:
        fails.append(f"SS {SS}")
    # ORCA parser on a fake output
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "out.txt"
        p.write_text(FAKE_OUT)
        o = orca_parse(p)
        Xm = np.array([[0, 0, 0], [2.0, 0, 0], [5, 0, 0]], float)
        ok, dv = mode_check(Xm, o["modes"][6], [(0, 1), (1, 0)])
        if not (o["normal"] and o["E"] == -100.123456789 and o["E_cds"] == o["E"] and o["freqs"][6] == -456.78
                and len(o["freqs"]) == 9 and abs(o["modes"][6][0] - 0.5) < 1e-12 and abs(o["modes"][8][6] - 0.7) < 1e-12
                and abs(o["orca_GmE"] - 0.01234567 * W.HARTREE_KCAL) < 1e-9):
            fails.append(f"ORCA parser {o['freqs']} {o['E']} {o['E_cds']}")
        print(f"ORCA parser: E {o['E']}, freqs {o['freqs']}, mode 6 atom 0 x {o['modes'][6][0]}, G-E(el) {o['orca_GmE']:.3f}")
    # fragments, forming pairs, nitrone atoms and E/Z on real D1X nitrone TS geometries
    tg = W.REPO / "analysis" / "d1x" / "results" / "geometries_d1x.tar.gz"
    lab = json.load(open(W.REPO / "analysis" / "d1x" / "results" / "labels_d1x.json"))
    nit = [r for r in lab if r["dipole"] == "nitrone" and r["R1"].split("-")[0] in ("Ph", "p", "m", "o")][:12]
    with tarfile.open(tg) as t, tempfile.TemporaryDirectory() as td:
        for r in nit:
            f = Path(td) / f"{r['job_id']}.xyz"
            f.write_bytes(t.extractfile(f"geometries/{r['job_id']}/ts.xyz").read())
            el, X = read_xyz(f)
            pr = forming_pairs(r, el, X)
            fr = components(len(el), bonds(el, X, skip=pr))
            sizes = sorted(len(x) for x in fr)
            nat = [nitrone_atoms(el, X, x, pr) for x in fr]
            nat = [a for a in nat if a]
            cfg = ez(X, nat[0]) if nat else None
            want = {"t": "Z", "c": "E"}.get(r["ts_dipole_config"])      # label pipeline: t = aryl trans to N-Me
            print(f"{r['job_id']} {r['ts_id']}: pairs {pr} fragments {sizes} (n_f1 {r['n_f1']}, n_f2 {r['n_f2']}) "
                  f"nitrone atoms {nat[0] if nat else None} C=N {cfg} (label ts_dipole_config {r['ts_dipole_config']}) "
                  f"signs {chir_signs(el, X, pr)}")
            if sizes != sorted([int(r["n_f1"]), int(r["n_f2"])]) or len(nat) != 1 or cfg != want:
                fails.append(f"fragments / C=N {r['job_id']}")
    print("selftest", "PASS" if not fails else f"FAIL {fails}")
    return 0 if not fails else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("what", nargs="?")
    ap.add_argument("--plan")
    ap.add_argument("--bundle", type=int, default=0)
    ap.add_argument("--solvent")
    a = ap.parse_args()
    if a.cmd == "plan":
        return cmd_plan(a.what, a.bundle, a.solvent)
    if a.cmd == "gate":
        return cmd_gate(a.what)
    f = {"crest": cmd_crest, "opt": cmd_opt, "sp": cmd_sp, "status": cmd_status, "reset": cmd_reset,
         "assemble": cmd_assemble, "cost": cmd_cost}
    if a.cmd in f:
        return f[a.cmd](a.plan)
    if a.cmd == "smoke":
        return cmd_smoke(a.what)
    if a.cmd == "reagents":
        return cmd_reagents()
    if a.cmd == "selftest":
        return cmd_selftest()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
`````

### 부록 G. end-to-end test of precise.py on synthetic outputs — `analysis/wetlab/test_precise.py`

`````python
#!/usr/bin/env python3
"""test_precise.py - WETLAB_SELECT Phase A test of precise.py on synthetic ORCA / CREST outputs (no quantum chemistry).

    python test_precise.py      # reactot env; needs results/A_grid.csv and analysis/d1x/results (geometries, labels)

1. A temporary $WL / results tree; plan 'probe' for a synthetic bundle; stand-in label-level TS geometries = real D1X
   nitrone TS (C-aryl rows of the same skeleton), relabelled to the probe job ids.
2. crest -> fake crest_conformers.xyz (2 conformers + the seed); opt -> fake OptTS / Opt outputs (one imaginary mode
   along both forming bonds for TS, none for reactants; chosen energies); sp -> fake gas DFT / DLPNO outputs.
3. assemble: every reaction barrier = an independent recomputation from the fake numbers (Boltzmann sums written out
   here), channel closure exact, nitrone reference isomer = the one with the lower ensemble G.
4. gate g3a on a synthetic set0 table: the only solvent pair that can pass is (toluene, dmso).
Exit 0 = PASS.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="wl_test_"))
RES0 = Path(os.environ.get("WL_RESULTS", HERE / "results"))
os.environ.update(WL_BASE=str(TMP / "wl"), WL_RESULTS=str(TMP / "results"))
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402
import precise as P  # noqa: E402

D1X = W.REPO / "analysis" / "d1x" / "results"
FAKE_HEAD = "               * O   R   C   A *\n"
FAKE_TAIL = "                             ****ORCA TERMINATED NORMALLY****\n"


def fake_out(E, freqs=None, mode=None, smd=False, opt=False):
    s = FAKE_HEAD
    if smd:
        s += f"Total Energy after SMD CDS correction =   {E:.10f} Eh\n"
    s += f"FINAL SINGLE POINT ENERGY      {E:.10f}\n"
    if opt:
        s += "                    *** THE OPTIMIZATION HAS CONVERGED ***\n"
    if freqs is not None:
        s += "-----------------------\nVIBRATIONAL FREQUENCIES\n-----------------------\n\n"
        s += "Scaling factor for frequencies =  1.000000000  (already applied!)\n\n"
        s += "".join(f"   {i:4d}:   {f:12.2f} cm**-1\n" for i, f in enumerate(freqs))
        s += "\n------------\nNORMAL MODES\n------------\n\n"
        n3 = len(freqs)
        M = np.zeros((n3, n3))
        if mode is not None:
            M[:, 6] = mode
        for c0 in range(0, n3, 6):
            cols = list(range(c0, min(n3, c0 + 6)))
            s += "      " + "".join(f"{c:11d}" for c in cols) + "\n"
            for i in range(n3):
                s += f"  {i:5d}  " + "".join(f"{M[i, c]:11.6f}" for c in cols) + "\n"
        s += "\n-----------\nIR SPECTRUM\n-----------\n"
    return s + FAKE_TAIL


def done(d, out, xyz=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "out.txt").write_text(out)
    if xyz is not None:
        (d / "in.xyz").write_text(xyz)
    (d / ".done").write_text("")
    (d / ".cost").write_text("16 3600\n")


def main() -> int:
    fails = []
    (TMP / "results").mkdir(parents=True)
    shutil.copy(RES0 / "A_grid.csv", TMP / "results" / "A_grid.csv")
    g = pd.read_csv(TMP / "results" / "A_grid.csv", keep_default_na=False, dtype=str)
    y0, yi = "p-Cl", "p-OMe"
    W.write_json(W.RES / "E_G1.json", dict(Y0={y0: dict(s_star=0.145)}, passed=[y0]))
    W.write_json(W.RES / "E_G2.json", dict(passed=[f"{y0}|{yi}"]))
    # label-level table: every TS of the two probe reactions ok; barriers so that one label is > 4 kcal/mol above
    rows = []
    for core in ("8A", "8B"):
        gg = g[(g.core == core) & (g.R1 == "Ph") & (g.R2 == y0)].sort_values("job_id")
        for i, r in enumerate(gg.itertuples()):
            rows.append(dict(job_id=r.job_id, core=core, R1="Ph", R2=y0, label=r.label, status="ok",
                             barrier=10.0 + (5.0 if i == len(gg) - 1 else 0.5 * i), strain=0, inter=0, solv=0))
    pd.DataFrame(rows).to_csv(W.RES / "E_labels_3ch.csv", index=False)
    # stand-in TS geometries + records from D1X nitrone C-aryl rows of the same skeleton
    lab = json.load(open(D1X / "labels_d1x.json"))
    src = {sk: [r for r in lab if r["dipole"] == "nitrone" and r["skeleton"] == sk and r["R1"].startswith("p-")
                and r["ts_dipole_config"] == "t"] for sk in ("A", "B")}
    recs = []
    with tarfile.open(D1X / "geometries_d1x.tar.gz") as t:
        for i, r in enumerate(rows):
            s = src[r["core"][1]][0]
            d = P.AGG / "geometries" / r["job_id"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "ts.xyz").write_bytes(t.extractfile(f"geometries/{s['job_id']}/ts.xyz").read())
            recs.append(dict(job_id=r["job_id"], ts_id=s["ts_id"], formed_pairs_ts=s["formed_pairs_ts"],
                             formed_d1=s["formed_d1"], formed_d2=s["formed_d2"]))
    P.R_LABELS.parent.mkdir(parents=True, exist_ok=True)
    P.R_LABELS.write_text(json.dumps(recs))

    assert P.cmd_plan("probe", 0, None) == 0
    plan = P.load_plan("probe")
    n_seeds = sum(len(r["seeds"]) for r in plan["reactions"])
    if n_seeds != len(rows) - 2:
        fails.append(f"plan window: {n_seeds} seeds of {len(rows)} (expected the 2 far labels dropped)")
    assert P.cmd_crest("probe") == 0
    rng = np.random.default_rng(1)
    for d in (TMP / "wl" / "precise").rglob("crest"):
        el, X = P.read_xyz(d / "start.xyz")
        txt = ""
        for k in range(2):
            Y = X + rng.normal(0, 0.01, X.shape) * (k > 0)
            txt += P.xyz_text(el, Y, f"{-50.0 - 0.001 * k:.6f}")
        (d / "crest_conformers.xyz").write_text(txt)
        (d / ".done").write_text("")
    assert P.cmd_opt("probe") == 0
    # fake opt outputs: TS conformer k of seed j: E_smd = -1000 + 0.6 k + 0.3 j kcal (as Eh), mode along forming bonds
    truth_ts = {}
    for r in plan["reactions"]:
        for j, job in enumerate(r["seeds"]):
            base = P.ts_dirs(job, r["solvent"])
            sd = W.read_json(base / "seed.json")
            for c in P.conf_dirs(base):
                k = int(c.name[1:])
                el, X = P.read_xyz(c / "opt" / "start.xyz")
                n3 = 3 * len(el)
                mode = np.zeros(n3)
                for a, b in sd["pairs"]:
                    e = (X[a] - X[b]) / np.linalg.norm(X[a] - X[b])
                    mode[3 * a:3 * a + 3] += 0.3 * e
                    mode[3 * b:3 * b + 3] -= 0.3 * e
                fr = [0.0] * 6 + [-420.0] + list(np.round(np.linspace(30, 3200, n3 - 7), 2))
                E = (-1000.0 + (1.0 * k + 0.13 * j) / W.HARTREE_KCAL)
                done(c / "opt", fake_out(E, fr, mode, smd=True, opt=True), P.xyz_text(el, X))
                truth_ts[str(c)] = dict(E=E, fr=fr, el=el, X=X)
    truth_mol = {}
    for nm in sorted({s for r in plan["reactions"] for s in P.species_of(r)}):
        base = P.mol_dirs(nm, "toluene")
        for c in P.conf_dirs(base):
            k = int(c.name[1:])
            el, X = P.read_xyz(c / "opt" / "start.xyz")
            n3 = 3 * len(el)
            fr = [0.0] * 6 + list(np.round(np.linspace(40, 3200, n3 - 6), 2))
            off = {"Z": 0.0, "E": 2.0}.get(nm[-1], 0.0) if nm.startswith("nitrone") else 0.0
            E = -500.0 + (off + 0.8 * k) / W.HARTREE_KCAL
            done(c / "opt", fake_out(E, fr, smd=True, opt=True), P.xyz_text(el, X))
            truth_mol[str(c)] = dict(E=E, fr=fr, el=el, X=X, nm=nm)
    rc = P.cmd_sp("probe")
    if rc != 0:
        fails.append(f"sp rc {rc}")
    # fake SP outputs: gas = E_smd + 5 kcal (TS) / + 4 kcal (reactants); DLPNO = E_smd - 30 (TS: + 0.1 k), fragments
    # = fixed offsets so that strain / inter are known
    for p in (TMP / "wl" / "precise" / "tasks").glob("probe_sp.txt"):
        for d in p.read_text().split():
            d = Path(d)
            c = str(d.parent)
            if c in truth_ts:
                E = truth_ts[c]["E"]
                v = {"gas": E + 5 / W.HARTREE_KCAL, "dl": E - 30 / W.HARTREE_KCAL,
                     "f1": -600.0 + 0.2 / W.HARTREE_KCAL, "f2": -430.0 + 0.1 / W.HARTREE_KCAL}[d.name]
            else:
                E = truth_mol[c]["E"]
                v = {"gas": E + 4 / W.HARTREE_KCAL, "dl": E - 30 / W.HARTREE_KCAL}[d.name]
            done(d, fake_out(v))
    rc = P.cmd_assemble("probe")
    rx = pd.read_csv(W.RES / "F_probe_rxn.csv")
    ts = pd.read_csv(W.RES / "F_probe_ts.csv")
    # independent recomputation
    RT = W.rt()

    def gc(t):
        return P.qrrho(t["el"], t["X"], t["fr"]) + P.SS

    for r in plan["reactions"]:
        sp = P.species_of(r)
        ens = {}
        for nm in sp:
            Gs = []
            for c, t in truth_mol.items():
                if t["nm"] != nm:
                    continue
                Ed = (t["E"] - 30 / W.HARTREE_KCAL) * W.HARTREE_KCAL
                Gs.append(Ed + (-4.0) + gc(t))
            Gs = np.array(Gs)
            ens[nm] = Gs.min() - RT * math.log(np.exp(-(Gs - Gs.min()) / RT).sum())
        iso = sp[0] if ens[sp[0]] <= ens[sp[1]] else sp[1]
        Gts = []
        for job in r["seeds"]:
            for c, t in truth_ts.items():
                if f"/ts/{job}/" in c:
                    Ed = (t["E"] - 30 / W.HARTREE_KCAL) * W.HARTREE_KCAL
                    Gts.append(Ed + (-5.0) + gc(t))
        Gts = np.array(Gts)
        # duplicates: conformer 1 is a 0.01 A perturbation of conformer 0 but 0.6 kcal/mol apart -> kept; the seed (c0)
        # and conformer c1 = CREST conformer 0 = the seed geometry, 0.6 kcal/mol apart -> kept. All TS within DL_WIN?
        dG = Gts - ens[iso] - ens[sp[2]]
        m = dG.min()
        eff = m - RT * math.log(np.exp(-(dG - m) / RT).sum())
        got = rx[(rx.core == r["core"])].barrier.iloc[0]
        print(f"{r['core']}: barrier {got:.6f} independent {eff:.6f} (n TS {len(Gts)}, rows {int((ts.core == r['core']).sum())})")
        if abs(got - eff) > 1e-6:
            fails.append(f"barrier {r['core']} {got} vs {eff}")
    if (rx.closure.abs() > 1e-9).any():
        fails.append("closure")
    if not (rx.nitrone_ref == "Z").all():
        fails.append("nitrone reference isomer")
    # gate g3a on synthetic rows
    sig = W.sigma_table()
    rows = []
    for sv in W.SOLVENTS:
        for x in W.X_LABELS:
            s = sig[x]
            h = max(0.0, s - 0.145)
            if sv == "toluene":
                st, it, so = 1.0 * s + 4.0 * h, -1.0 * s - 4.0 * h, 0.5 * s
            else:
                st, it, so = 0.2 * s, 0.1 * s, (1.4 if sv == "dmso" else 0.2) * s
            rows.append(dict(core="8A", X=x, Y=y0, solvent=sv, strain=st, inter=it, solv=so, rest=0.0,
                             barrier=st + it + so + 15, major_regio="r1", major_regio_share=0.9, t_half_h_1M=1.0))
    pd.DataFrame(rows).to_csv(W.RES / "F_set0_rxn.csv", index=False)
    W.write_json(W.WP / "plans" / "set0.json", dict(Y0=y0, YI=yi, s_star=0.145, reactions=[]))
    for f in W.RES.glob("F_probe_rxn.csv"):
        f.unlink()
    P.cmd_gate("g3a")
    a = W.read_json(W.RES / "F_G3a.json")
    ch = a["chosen"]
    print(f"g3a chosen {ch and (ch['s1'], ch['s2'], round(ch['weakest'], 3))}")
    if not ch or (ch["s1"], ch["s2"]) != ("toluene", "dmso"):
        fails.append(f"g3a chose {ch}")
    print("test_precise", "PASS" if not fails else f"FAIL {fails}", f"(tree {TMP})")
    if not fails:
        shutil.rmtree(TMP)
    return 0 if not fails else 3


if __name__ == "__main__":
    sys.exit(main())
`````

### 부록 H. measured rate constants against the four set conditions — `analysis/wetlab/experiment.py`

`````python
#!/usr/bin/env python3
"""experiment.py - WETLAB_SELECT Phase H: the measured rate constants against the four set conditions (fixed sigma*).

    python experiment.py fit [--data results/H_kinetics.csv]   # reactot: -> results/H_experiment.json, H_sets.png
    python experiment.py selftest                              # synthetic rows with known shapes (no input files)

Input (one row per measured run; replicate runs = several rows):
    set     0 | I | S | V        (V = the Set 0 nitrones + alkene in solvent 2)
    X       nitrone label of wl_common.X_LABELS
    T_K     temperature of the run (K)
    k       second-order rate constant (M-1 s-1; pseudo-first-order k_obs divided by the alkene concentration)
    k_se    standard error of k (optional; weights 1/var(log10 k), var = (k_se / (k ln 10))^2; none = equal weights)
sigma* = the G1 value (results/E_G1.json, the bundle's Y0); it is NOT re-fitted for the decision.
Model per set (weighted least squares, scale from the residuals, t with n - 3 degrees of freedom, 95 %):
    log10 k = alpha + beta sigma + dbeta max(0, sigma - sigma*)
Decision (pre-registered in the plan doc, thresholds of wl_common):
    Set 0   CI(dbeta) contains 0 and max_points |hinge - line| <= TAU_S / (RT ln 10)   (straight row)
    Set I   CI(dbeta) excludes 0 and sign(dbeta_I) = -sign(db_barrier of Set I at the precise level, F_G3b.json)
    Set S   CI(dbeta) excludes 0 and sign(dbeta_S) = -sign(dbeta_I)
    Set V   CI(dbeta_V) contains 0, and the line slopes of Set 0 and Set V differ (joint line fit with one residual
            variance: CI(beta_V - beta_0) excludes 0)
Sensitivity (reported, not a decision): sigma* estimated freely per set by Muggeo's iterative segmented regression
(Muggeo 2003, Stat Med 22:3055), start = sigma*, break kept inside the 3rd .. (n-2)th distinct sigma.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402


def tq(df, p=0.975):
    from scipy.stats import t
    return float(t.ppf(p, df))


def wls(A, y, w):
    """-> coef, cov (scale from residuals), resid, df"""
    sw = np.sqrt(w)
    Q, R = np.linalg.qr(A * sw[:, None])
    coef = np.linalg.solve(R, Q.T @ (y * sw))
    r = y - A @ coef
    df = len(y) - A.shape[1]
    s2 = float((w * r ** 2).sum() / df) if df > 0 else float("nan")
    Rinv = np.linalg.inv(R)
    return coef, s2 * Rinv @ Rinv.T, r, df


def design(sig, s, hinge=True):
    return np.c_[np.ones(len(sig)), sig, np.maximum(0.0, sig - s)] if hinge else np.c_[np.ones(len(sig)), sig]


def weights(d):
    if "k_se" in d and d.k_se.notna().all() and (d.k_se > 0).all():
        return 1.0 / (d.k_se / (d.k * math.log(10))) ** 2
    return np.ones(len(d))


def fit_set(d, s):
    sig, y, w = d.sigma.to_numpy(float), np.log10(d.k.to_numpy(float)), np.asarray(weights(d), float)
    c, V, r, df = wls(design(sig, s), y, w)
    cl, Vl, _, dfl = wls(design(sig, s, False), y, w)
    xs = np.unique(sig)
    dev = np.abs(design(xs, s) @ c - design(xs, s, False) @ cl)
    h = tq(df) * math.sqrt(V[2, 2])
    return dict(n=len(y), n_sigma=len(xs), df=df, alpha=c[0], beta=c[1], dbeta=c[2], dbeta_ci=[c[2] - h, c[2] + h],
                line_beta=cl[1], line_beta_se=math.sqrt(Vl[1, 1]), max_dev_log=float(dev.max()),
                weighted=bool(not np.allclose(w, 1.0)), coef=c.tolist(), line_coef=cl.tolist())


def muggeo(d, s0, it=50):
    sig, y, w = d.sigma.to_numpy(float), np.log10(d.k.to_numpy(float)), np.asarray(weights(d), float)
    xs = np.unique(sig)
    lo, hi = xs[2], xs[-3]
    psi = s0
    for _ in range(it):
        A = np.c_[np.ones(len(sig)), sig, np.maximum(0.0, sig - psi), -(sig > psi).astype(float)]
        c, V, _, df = wls(A, y, w)
        if abs(c[2]) < 1e-12:
            return dict(converged=False, why="dbeta 0")
        step = c[3] / c[2]
        psi_new = min(max(psi + step, lo), hi)
        if abs(psi_new - psi) < 1e-7:
            return dict(converged=True, psi=psi_new, psi_se=float(math.sqrt(V[3, 3]) / abs(c[2])), dbeta=c[2])
        psi = psi_new
    return dict(converged=False, psi=psi, why="no convergence in 50 steps")


def evaluate(D, s, db_I_precise):
    sig = W.sigma_table()
    D = D.copy()
    D["sigma"] = D.X.map(sig)
    out, fits = {}, {}
    for st in ("0", "I", "S", "V"):
        d = D[D["set"].astype(str) == st]
        if d.X.nunique() < 9:
            out[st] = dict(passes=False, why=f"{d.X.nunique()} nitrones measured (< 9)")
            continue
        f = fit_set(d, s)
        f["muggeo"] = muggeo(d, s)
        T = float(d.T_K.mean())
        f["T_K"] = T
        fits[st] = f
    if "0" in fits:
        f = fits["0"]
        lim = W.TAU_S / (W.rt(f["T_K"]) * math.log(10))
        f["max_dev_limit_log"] = lim
        ok = f["dbeta_ci"][0] <= 0 <= f["dbeta_ci"][1] and f["max_dev_log"] <= lim
        out["0"] = dict(passes=bool(ok), **f)
    if "I" in fits:
        f = fits["I"]
        excl = not (f["dbeta_ci"][0] <= 0 <= f["dbeta_ci"][1])
        ok = excl and np.sign(f["dbeta"]) == -np.sign(db_I_precise)
        out["I"] = dict(passes=bool(ok), expected_sign=int(-np.sign(db_I_precise)), **f)
    if "S" in fits:
        f = fits["S"]
        excl = not (f["dbeta_ci"][0] <= 0 <= f["dbeta_ci"][1])
        sI = np.sign(fits["I"]["dbeta"]) if "I" in fits else 0
        ok = excl and sI != 0 and np.sign(f["dbeta"]) == -sI
        out["S"] = dict(passes=bool(ok), **f)
    if "V" in fits and "0" in fits:
        f = fits["V"]
        d0, dv = D[D["set"].astype(str) == "0"], D[D["set"].astype(str) == "V"]
        sig_ = np.r_[d0.sigma, dv.sigma].astype(float)
        y = np.log10(np.r_[d0.k, dv.k].astype(float))
        w = np.r_[weights(d0), weights(dv)].astype(float)
        g = np.r_[np.zeros(len(d0)), np.ones(len(dv))]
        A = np.c_[1 - g, g, sig_ * (1 - g), sig_ * g]
        c, V, _, df = wls(A, y, w)
        diff = c[3] - c[2]
        se = math.sqrt(V[3, 3] + V[2, 2] - 2 * V[2, 3])
        h = tq(df) * se
        f["slope_diff"], f["slope_diff_ci"], f["joint_df"] = float(diff), [diff - h, diff + h], df
        ok = (f["dbeta_ci"][0] <= 0 <= f["dbeta_ci"][1]) and not (diff - h <= 0 <= diff + h)
        out["V"] = dict(passes=bool(ok), **f)
    return out


def figure(D, s, res, path):
    """one panel per set: measured log10 k, hinge fit (sigma* fixed) and straight line; title = decision and dbeta."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sig = W.sigma_table()
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, st in zip(axs, ("0", "I", "S", "V")):
        d = D[D["set"].astype(str) == st]
        r = res.get(st, {})
        ttl = f"Set {st}"
        if "dbeta" in r:
            ttl += f": {'pass' if r.get('passes') else 'fail'}, \u0394\u03b2 {r['dbeta']:+.2f}"
        ax.set_title(ttl, loc="left", fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, direction="out")
        ax.axvline(s, color="0.8", lw=0.8)
        if not len(d):
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", fontsize=7)
            continue
        x = d.X.map(sig).to_numpy(float)
        ax.plot(x, np.log10(d.k), "o", ms=3, color="0.2", label="measured")
        if "coef" in r:
            xx = np.linspace(min(x), max(x), 200)
            ax.plot(xx, design(xx, s) @ np.array(r["coef"]), "-", lw=1.2, color="#1f5fa8", label="hinge (\u03c3* fixed)")
            ax.plot(xx, design(xx, s, False) @ np.array(r["line_coef"]), "--", lw=1, color="0.45", label="straight line")
        ax.margins(0.06)
    axs[0].set_ylabel("log$_{10}$ k (M$^{-1}$ s$^{-1}$)", fontsize=8)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.text(0.5, 0.095, "Hammett \u03c3$_p$ of the nitrone substituent X (grey line: \u03c3*)", ha="center", fontsize=8)
    hl = next((a.get_legend_handles_labels() for a in axs if a.get_legend_handles_labels()[0]), ([], []))
    if hl[0]:
        fig.legend(*hl, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=7)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def cmd_fit(data):
    D = pd.read_csv(data)
    need = {"set", "X", "T_K", "k"}
    if not need <= set(D.columns):
        raise SystemExit(f"STOP: {data} needs columns {sorted(need)}")
    bad = sorted(set(D.X) - set(W.X_LABELS))
    if bad or (D.k <= 0).any():
        raise SystemExit(f"STOP: unknown X {bad} or k <= 0")
    plan = W.read_json(W.WP / "plans" / "sets.json")
    s = plan["s_star"]
    dbI = W.read_json(W.RES / "F_G3b.json")["db"]["I"]["barrier"]
    res = evaluate(D, s, dbI)
    out = dict(sigma_star=s, db_barrier_I_precise=dbI, sets=res, all_pass=all(res.get(k, {}).get("passes") for k in "0ISV"),
               data=str(data), data_sha256=W.sha256(data))
    W.write_json(W.RES / "H_experiment.json", out)
    W.guard(W.RES / "H_sets.png")
    figure(D, s, res, W.RES / "H_sets.png")
    print(json.dumps({k: (v.get("passes"), v.get("dbeta"), v.get("dbeta_ci"), v.get("why")) for k, v in res.items()},
                     default=float))
    return 0


def cmd_selftest():
    """rows from barriers: log10 k = log10(kB T / h) - dG / (RT ln 10), dG hinge / straight; noise 0.03 log units."""
    rng = np.random.default_rng(20261219)
    sig = W.sigma_table()
    s = 0.145
    T = W.T_K
    pre = math.log10(W.KB * T / W.H)
    rows = []

    def add(st, b, db, b0=18.0, sd=0.03):
        for x in W.X_LABELS:
            for _ in range(2):
                dg = b0 + b * sig[x] + db * max(0.0, sig[x] - s)
                lk = pre - dg / (W.rt(T) * math.log(10)) + rng.normal(0, sd)
                rows.append({"set": st, "X": x, "T_K": T, "k": 10 ** lk, "k_se": 10 ** lk * math.log(10) * sd})
    add("0", -1.0, 0.0)
    add("I", -1.0, 3.0)            # barrier kink +3 -> dbeta (log k) negative
    add("S", -1.0, -3.0)           # opposite
    add("V", 1.0, 0.0)             # straight, slope changed by 2 kcal/mol per sigma
    D = pd.DataFrame(rows)
    res = evaluate(D, s, db_I_precise=+3.0)
    ok = all(res[k]["passes"] for k in "0ISV")
    # negative controls: Set I with no kink fails; Set 0 with a kink fails
    rows.clear()
    add("I", -1.0, 0.0)
    D2 = pd.concat([D[D["set"] != "I"], pd.DataFrame(rows)])
    r2 = evaluate(D2, s, db_I_precise=+3.0)
    rows.clear()
    add("0", -1.0, 3.0)
    D3 = pd.concat([D[D["set"] != "0"], pd.DataFrame(rows)])
    r3 = evaluate(D3, s, db_I_precise=+3.0)
    neg = (not r2["I"]["passes"]) and (not r3["0"]["passes"])
    mg = res["I"]["muggeo"]
    print(json.dumps({k: (v["passes"], round(v["dbeta"], 3), [round(c, 3) for c in v["dbeta_ci"]]) for k, v in res.items()}))
    print(f"Set V slope difference {res['V']['slope_diff']:.3f} CI {[round(float(c), 3) for c in res['V']['slope_diff_ci']]}; "
          f"Muggeo Set I psi {mg.get('psi')} (true {s}); negative controls fail as they should: {neg}")
    good = ok and neg and mg.get("converged") and abs(mg["psi"] - s) < 0.1
    print("selftest", "PASS" if good else "FAIL")
    return 0 if good else 3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--data", default=str(W.RES / "H_kinetics.csv"))
    a = ap.parse_args()
    sys.exit(cmd_fit(a.data) if a.cmd == "fit" else cmd_selftest() if a.cmd == "selftest" else 2)
`````

### 부록 I. paths for every job — `analysis/wetlab/jobs/wl_env.sh`

`````bash
# analysis/wetlab/jobs/wl_env.sh — WETLAB_SELECT paths, sourced by every job script (no side effects besides exports).
export WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}
export WL=${WL_BASE:-/gpfs/tmp_cpu2/yeseo1ee/wetlab}
export WL_BASE=$WL WG=$WL/g2 WD=$WL/dft WM=$WL/model WP=$WL/precise
export WL_PGS=${WL_PGS:-$WL/pairgnn-share}
export D1X_BASE=$WD D1X_RESULTS=$WD/d1x_results           # analysis/d1x tools: run tree, queue, work, results in $WD
export D1RUN=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run
export D1PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export PGENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WL/logs"
`````

### 부록 J. one python script on a compute node — `analysis/wetlab/jobs/wl_py.slurm`

`````bash
#!/bin/bash
#SBATCH --job-name=wl_py
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_py.slurm — one python script on a compute node.
#   sbatch -p cpu1,cpu2 [-J name] --export=ALL,ENVN=reactot|d1|pairgnn,SDIR=wetlab|d1x,SCRIPT=grid.py,ARGS="build" \
#          analysis/wetlab/jobs/wl_py.slurm
#   ENVN=d1: D1 run venv (autodE, rdkit 2024.03) · reactot: conda reactot (rdkit, pandas, pyarrow, scipy, matplotlib)
#   · pairgnn: $PGENV (pairgnn-share predict.py). SDIR=d1x runs analysis/d1x/<SCRIPT> with D1X_BASE=$WD (wl_env.sh).
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
case "${ENVN:-reactot}" in
  d1) PY=$D1PY ;;
  pairgnn) PY=$PGENV/bin/python ;;
  *) source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot; PY=python ;;
esac
echo "host $(hostname) start $(date) env ${ENVN:-reactot} script ${SDIR:-wetlab}/$SCRIPT args ${ARGS:-} HEAD $(git -C "$WT" rev-parse HEAD)"
# shellcheck disable=SC2086
"$PY" "$WT/analysis/${SDIR:-wetlab}/$SCRIPT" ${ARGS:-}
rc=$?
echo "rc $rc end $(date)"
exit $rc
`````

### 부록 K. G2 search (g2_deploy pool, m_x) — `analysis/wetlab/jobs/wl_g2.slurm`

`````bash
#!/bin/bash
#SBATCH --job-name=wl_g2
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_g2.slurm — Phase B G2 search: copy of analysis/d1x/g2/jobs/g2x.slurm with XG -> $WG and
# DEP_RESULTS -> $WG/results (scratch; nothing written under analysis/d1x). Same D1 run env (autodE 1.4.5, xtb 6.7.1).
#   sbatch -p cpu1,cpu2 --cpus-per-task=64 --mem=240G -J wl_g2_0 analysis/wetlab/jobs/wl_g2.slurm \
#          $WT/analysis/deploy/g2_deploy.py pool $WG/inputs/all_ids.csv 16 4 --manifest $WG/inputs/d1x_g2_manifest.csv \
#          --out $WG --slice 0 6
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
source "$D1RUN/nurion/env.sh"
PY="${D1_PY:?}"
export DEP_SCRATCH=$WG DEP_RESULTS=$WG/results DEP_G2=$WG/g2ref PYTHONUNBUFFERED=1 DEP_JOB_T0=$(date +%s)
mkdir -p "$DEP_RESULTS"
cd "$WT" || exit 2
echo "[wl_g2] host=$(hostname) job=${SLURM_JOB_ID:-?} cpus=${SLURM_CPUS_PER_TASK:-?} git=$(git rev-parse --short HEAD)" \
     "DEP_SCRATCH=$DEP_SCRATCH DEP_G2=$DEP_G2 $($PY -V 2>&1) $(date '+%F %T')"
echo "=== $*"
"$PY" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
`````

### 부록 L. features and tokens (feat_lf, tokens_lf) — `analysis/wetlab/jobs/wl_gx.slurm`

`````bash
#!/bin/bash
#SBATCH --job-name=wl_gx
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_gx.slurm — Phase B F / T (features, tokens): analysis/d1x/g2/jobs/gx.slurm unchanged except the
# log path. Submit from analysis/d1_pair exactly as D1XG2 did, with the WL roots:
#   cd $WT/analysis/d1_pair && sbatch -p cpu1,cpu2 --cpus-per-task=32 --mem=120G -J wl_f \
#     --export=ALL,PYENV=venv5,D1PAIR_PHASE=F,DEP_SCRATCH=$WG,DEP_RESULTS=$WG/results,DEP_G2=$WG/g2ref,<other DEP_* of the
#     D1XG2 F job log> ../wetlab/jobs/wl_gx.slurm ../deploy/feat_lf.py slice 0 1 ::: ../deploy/feat_lf.py merge
# f_preflight.py writes analysis/d1x/g2/results/F_tol/<job>.json (untracked): Phase B moves these to results/B_ftol/.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
if [ "${D1PAIR_PHASE:-G}" = F ] && [ "${PYENV:-reactot}" != venv5 ]; then echo "STOP: D1PAIR_PHASE=F needs PYENV=venv5 (tblite 0.7.0)"; exit 3; fi
source "$SLURM_SUBMIT_DIR/jobs/g_env.sh"
export PYTHONPATH=$(cd "$CODE/../d1x/g2/site_g2r" && pwd):$PYTHONPATH G2R_TOL_PATCH=1
echo "[wl_gx] host=$(hostname) job=${SLURM_JOB_ID:-?} cpus=${SLURM_CPUS_PER_TASK:-?} git=$(git rev-parse --short HEAD)" \
     "PYTHONPATH=$PYTHONPATH DEP_SCRATCH=${DEP_SCRATCH:-} DEP_RESULTS=${DEP_RESULTS:-} DEP_G2=${DEP_G2:-}"
"$PY" ../d1x/g2/f_preflight.py "${SLURM_JOB_NAME:-wl_gx}_${SLURM_JOB_ID:-0}" || exit 3
cmd=()
run() { echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc $(date '+%F %T')"; return $rc; }
for a in "$@"; do
  if [ "$a" = ":::" ]; then run || exit $?; cmd=(); else cmd+=("${a//@I/${SLURM_ARRAY_TASK_ID:-0}}"); fi
done
run; exit $?
`````

### 부록 M. label-level DFT run tree — `analysis/wetlab/jobs/wl_setup.slurm`

`````bash
#!/bin/bash
#SBATCH --job-name=wl_setup
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_setup.slurm — Phase E-1: copy of analysis/d1x/jobs/xrun_setup.slurm for $WD (= D1X_BASE):
# $WD/run = rsync of the D1 run tree + analysis/d1x/runtree_edit.py apply (path edits only, D1X_BASE=$WD),
# D1 dataset files into $WD/scratch/d1 (refs_cr.py), lfs-shim quota baseline, runtree_edit.py check.
# Differences to xrun_setup: start condition = results/E_install.json (instead of D1X S0_start.json); paths from wl_env.sh.
set -euo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
X=$WD; XRUN=$X/run; XS=$X/scratch
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
test -s "$WT/analysis/wetlab/results/E_install.json" || { echo "STOP: E_install.json missing (dft_tasks.py install)"; exit 3; }
mkdir -p "$XRUN" "$XS/jobs" "$XS/queue" "$XS/logs" "$XS/queue/pbslog" "$XS/queue/log" "$X/work" "$D1X_RESULTS"
if [ ! -e "$X/work/xrun_setup.done" ]; then
    keep=$(mktemp -d); cp "$XRUN/d1x_manifest.csv" "$XRUN/d1x_tasks.csv" "$keep"/   # dft_tasks.py install wrote these
    rsync -a --exclude results/ --exclude '.git/' "$D1RUN/" "$XRUN/"
    cp "$keep"/d1x_manifest.csv "$keep"/d1x_tasks.csv "$XRUN"/; rm -rf "$keep"
    "$D1PY" "$WT/analysis/d1x/runtree_edit.py" apply
    date -Is > "$X/work/xrun_setup.done"
fi
mkdir -p "$XS/d1"
git -C "$WT" archive origin/d1-dataset D1_build/dataset | tar -x -C "$XS/d1" --strip-components=2
( cd "$XS/d1" && sha256sum -c SHA256SUMS | tail -3 )
if ! grep -q "src=find_blocks_job_" "$XRUN/ubai/quota_base.txt"; then
    t=$(date +%s)
    read -r kb f < <(find /gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    read -r dkb df < <(find "$X" -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    echo "kb_used=$kb kb_soft=314572800 kb_hard=325058560 f_used=$f f_soft=10240000 t=$t src=find_blocks_job_$SLURM_JOB_ID du_kb=$dkb du_f=$df t_du=$t" > "$XRUN/ubai/quota_base.txt.tmp"
    mv "$XRUN/ubai/quota_base.txt.tmp" "$XRUN/ubai/quota_base.txt"
fi
cat "$XRUN/ubai/quota_base.txt"
"$D1PY" "$WT/analysis/d1x/runtree_edit.py" check
"$D1PY" "$WT/analysis/wetlab/dft_tasks.py" check
echo "end $(date)"
`````

### 부록 N. label-level DFT workers (fill) — `analysis/wetlab/jobs/wl_submit.sh`

`````bash
#!/bin/bash
# analysis/wetlab/jobs/wl_submit.sh — label-level DFT workers (copy of analysis/d1x/jobs/submit.sh 'fill' for $WD).
# COMPUTE node only (sbatch analysis/wetlab/jobs/wl_submit.slurm). Keeps W_RUN workers running and one afterany successor
# per running worker within CAP submitted jobs. Each fill first runs dft_tasks.py check; does nothing while $Q/STOP exists.
# Workers = D1's nurion/worker.pbs of $WD/run with the D1X environment (8 cores, 48 GB, 48 h, PACK verify only),
# with --exclude=$EXCL as D1X fill_excl.slurm (D-27). Unattended refill: wl_cycle.slurm (D1X cycle.slurm, D-29).
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
X=$WD; XRUN=$X/run; Q=$X/scratch/queue
W_RUN=${W_RUN:-10}; CAP=${CAP:-20}; KEEP=1; EXCL=${EXCL:-n116}   # EXCL: nodes whose /tmp < TMP_MIN_GB (D1X D-27)
[ -n "${SLURM_JOB_ID:-}" ] || { echo "wl_submit.sh: compute node only"; exit 2; }
"$D1PY" "$WT/analysis/wetlab/dft_tasks.py" check || exit 3
mkdir -p "$Q/pbslog" "$X/work/M"
LOG=$X/work/M/submissions.tsv

submit_worker() {   # $1 tasks file, $2 dependency job id (optional), $3 generation label
    local dep=() out
    [ -n "${2:-}" ] && dep=(--dependency="afterany:$2")
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C \
          GEN="${3:-x}" SLOTS=1 NC=8 WALL_H=48 SIZE_MIN=0 SIZE_MAX=999 TASKS="$1" MANIFEST="$XRUN/d1x_manifest.csv" \
          PACK="$XRUN/d1x_verify_only.sh" SPEED=4 QUOTA_KB_FRAC=0.9333 TMP_MIN_GB=20 INTERIM_FIRST=50 INTERIM_EVERY=100 \
          sbatch --parsable -J wlw -p cpu1,cpu2 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=48:00:00 \
                 --no-requeue --exclude="$EXCL" --export=ALL "${dep[@]}" -o "$Q/pbslog/%j.OU" "$XRUN/nurion/worker.pbs" 2>&1)
    local rc=$?
    echo -e "$(date -Is)\t${3:-x}\t$1\t${2:-}\t$rc\t$out" >> "$LOG"
    [ $rc -eq 0 ] && echo "${out%%;*}"
}
unfinished() {
    awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
        [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l
}
[ -f "$Q/STOP" ] && { echo "STOP 있음 — 제출하지 않음: $(head -1 "$Q/STOP")"; exit 0; }
left=$(unfinished)
[ "$left" -gt 0 ] || { echo "남은 작업 없음"; exit 0; }
mapfile -t RUN < <(squeue -h -u "$USER" -n wlw -t R -o %A)
mapfile -t PEND < <(squeue -h -u "$USER" -n wlw -t PD -o "%A %E")
n_all=$(squeue -h -u "$USER" | wc -l)
free=$(( CAP - KEEP - n_all ))
imm=0; for p in "${PEND[@]}"; do [[ "$p" == *afterany* ]] || imm=$((imm + 1)); done
echo "남은 작업 $left · 실행 ${#RUN[@]} · 대기 ${#PEND[@]} (의존 없음 $imm) · 전체 $n_all · 여유 $free"
gen=$(date +%m%d%H%M)
need=$(( W_RUN - ${#RUN[@]} - imm )); [ "$need" -gt "$left" ] && need=$left
while [ "$need" -gt 0 ] && [ "$free" -gt 0 ]; do
    j=$(submit_worker "$XRUN/d1x_tasks.csv" "" "$gen") && echo "worker $j"; need=$((need - 1)); free=$((free - 1))
done
for r in "${RUN[@]}"; do
    [ "$free" -gt 0 ] || break
    [ "$left" -gt "${#RUN[@]}" ] || break
    has=0; for p in "${PEND[@]}"; do [[ "$p" == *"afterany:$r"* ]] && has=1; done
    [ $has -eq 1 ] && continue
    j=$(submit_worker "$XRUN/d1x_tasks.csv" "$r" "$gen") && echo "successor $j (after $r)"; free=$((free - 1))
done
`````

### 부록 O. wl_submit.sh on a compute node — `analysis/wetlab/jobs/wl_submit.slurm`

`````bash
#!/bin/bash
#SBATCH --job-name=wl_sub
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_submit.slurm — runs wl_submit.sh on a compute node: sbatch -p cpu1,cpu2 [--export=ALL,W_RUN=10] ...
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}
echo "host $(hostname) start $(date)"
bash "$WT/analysis/wetlab/jobs/wl_submit.sh"
echo "rc $? end $(date)"
`````

### 부록 P. hourly self-renewing refill — `analysis/wetlab/jobs/wl_cycle.slurm`

`````bash
#!/bin/bash
#SBATCH --job-name=wl_cyc
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_cycle.slurm — Phase E refill without a session: copy of analysis/d1x/jobs/cycle.slurm (D1X D-29)
# for $WD. Every run first queues its own next run (--begin=now+1hour), then runs wl_submit.sh (W_RUN workers + one
# afterany successor each, within CAP). A pending cycle starts only when a run slot is free, so it never displaces a worker.
# Stops renewing when no task row is left or when $WD/work/M/CYCLE_STOP exists.
#   sbatch -p cpu1,cpu2 [--export=ALL,W_RUN=10] analysis/wetlab/jobs/wl_cycle.slurm
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
XRUN=$WD/run; Q=$WD/scratch/queue
echo "host $(hostname) start $(date) W_RUN=${W_RUN:-10}"
mkdir -p "$WD/work/M"
left=$(awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
         [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l)
if [ -f "$WD/work/M/CYCLE_STOP" ]; then
    echo "CYCLE_STOP present — not renewing, no fill"; exit 0
fi
if [ "$left" -eq 0 ]; then
    echo "no task row left — cycle ends"; exit 0
fi
nxt=""
for try in 1 2 3; do
    nxt=$(sbatch --parsable -p cpu1,cpu2 --begin=now+1hour --export=ALL "$WT/analysis/wetlab/jobs/wl_cycle.slurm" 2>&1) && break
    echo "renew try $try failed: $nxt"; nxt=""; sleep 60
done
echo "left $left · next cycle ${nxt:-NONE}"
bash "$WT/analysis/wetlab/jobs/wl_submit.sh"
echo "end $(date)"
`````

### 부록 Q. precise-level worker — `analysis/wetlab/jobs/wl_pool.slurm`

`````bash
#!/bin/bash
#SBATCH --job-name=wl_pool
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_pool.slurm — Phase F worker: runs CREST / ORCA calc folders of one task list (precise.py) one
# after another until the list is done or less than MIN_LEFT_H of the 48 h wall is left.
#   sbatch -p cpu1,cpu2 --export=ALL,TASKS=$WP/tasks/probe_crest.txt analysis/wetlab/jobs/wl_pool.slurm
# A calc folder is claimed with mkdir .claim (atomic on GPFS); its run.sh gets the time left minus 10 min; markers:
# .done (rc 0), .fail (rc != 0), .fail_wall (killed by the time limit: precise.py reset restarts it);
# .cost = "cores seconds host". Nothing runs while $WP/STOP exists.
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
TASKS=${TASKS:?TASKS needed}; MIN_LEFT_H=${MIN_LEFT_H:-2}
export NC=${SLURM_CPUS_PER_TASK:-16} WL_ENV=$WL/env/precise_env.sh
T_END=$(( $(date +%s) + 48 * 3600 - 300 ))
echo "[wl_pool] host=$(hostname) job=${SLURM_JOB_ID:-?} cores=$NC tasks=$TASKS start $(date '+%F %T')"
n=0
while read -r d; do
    [ -n "$d" ] || continue
    [ -e "$WP/STOP" ] && { echo "STOP file — stop"; break; }
    left=$(( T_END - $(date +%s) ))
    [ "$left" -gt $(( MIN_LEFT_H * 3600 )) ] || { echo "less than $MIN_LEFT_H h left — stop"; break; }
    [ -e "$d/.done" ] || [ -e "$d/.fail" ] || [ -e "$d/.fail_wall" ] && continue
    mkdir "$d/.claim" 2>/dev/null || continue
    echo "${SLURM_JOB_ID:-?} $(hostname) $(date +%s)" > "$d/.claim/owner"
    t0=$(date +%s)
    timeout --signal=TERM --kill-after=60 $(( left - 600 )) bash "$d/run.sh" < /dev/null > "$d/run.log" 2>&1
    rc=$?
    echo "$NC $(( $(date +%s) - t0 )) $(hostname)" > "$d/.cost"
    if [ $rc -eq 0 ]; then touch "$d/.done"; elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then touch "$d/.fail_wall"; else echo "$rc" > "$d/.fail"; fi
    n=$((n + 1)); echo "$(date '+%F %T') rc=$rc $d"
done < "$TASKS"
echo "[wl_pool] $n calcs, end $(date '+%F %T')"
`````

### 부록 R. decisions fixed before predictions — `analysis/wetlab/DECISIONS.md`

`````markdown
# WETLAB_SELECT — decisions

Fixed on 2026-12-19 (user: "use the recommended options"), committed in Phase A before any model prediction or DFT
value of the nitrone interior grid was read. Rows from D-15 on record what happened during the run (bug fixes, wall-time cuts, user instructions).

| # | decision | value |
|---|---|---|
| D-1 | candidate | one bundle (Y0, YI, solvent 1, solvent 2); 10 nitrones X = p-NMe2, p-OMe, p-Me, H, p-F, p-Cl, p-CO2Me, p-CF3, p-CN, p-NO2 (C-aryl N-methyl); Set 0 = 8A row Y0 in solvent 1, Set I = 8A row YI in solvent 1, Set S = 8B row Y0 in solvent 1, Set V = Set 0 row in solvent 2 |
| D-2 | search space | D1X interior manifest rows of core 8A (p-Y-styrene) and 8B (2-(p-Y-phenyl)norborn-2-ene), X as above, Y = 20 para substituents + Ph: 420 reactions, 2,520 TS rows (8A 4 labels, 8B 8 labels per reaction) |
| D-3 | model | pairgnn-share main 116f38a (rel2), final_seed0..4.pt, unchanged predict.py; per-seed and ensemble predictions |
| D-4 | row shape | hinge vs line fit over the 10 X (Hansch 1991 sigma_p); kink size K = max over the points of |hinge - line|; sigma* from the 5 midpoints -0.085, 0.03, 0.145, 0.34, 0.495, fixed by the Set 0 row |
| D-5 | thresholds (kcal/mol) | TAU_K 0.5 (Set 0 strain and inter kinks), TAU_S 0.25 (straight barrier, Set 0 and Set V), TAU_B 0.5 (Set I and Set S barrier kinks), TAU_V 1.0 per sigma unit (Set V slope difference), F_MIN 0.7 (share of the knob channel), opposite signs of the strain and inter slope changes in Set 0 and of the barrier slope changes of Set I and Set S |
| D-6 | model screen | a bundle passes if it passes in >= 4 of the 5 seed networks; labels that may dominate = within 3.6 kcal/mol (2 x interior barrier MAE 1.818) of the lowest label at some X; ranking by (pass, second-smallest seed margin); 5 Y0 per round, 2 YI per Y0; the model only ranks (model K vs DFT K r 0.46-0.83 on D1 CV) |
| D-7 | label-level DFT (G1, G2) | the D1 / D1X autodE chain unchanged (D1 run tree copy, path edits only, PACK verify only, SPEED 4, 8 cores, 48 GB, 48 h), D1 reference unification (refs_cr.py), 3 channels by gnn3 labels_to_channels; dominant label L* = lowest barrier at the most X, row fails on a pathway switch or with fewer than 9 X |
| D-8 | G1 / G2 | G1 = Set 0 rows of the 5 Y0 of round 1; no pass -> round 2 once; no pass -> STOP. G2 = Set I rows (2 YI) and the Set S row of each G1-passing Y0; a bundle needs every condition of D-5 |
| D-9 | precise level | CREST (GFN2-xTB, ALPB) conformers (TS with forming bonds constrained; nitrone E and Z), wB97X-D3/def2-TZVP SMD OptTS / Opt + Freq, gas SP for dG_solv, DLPNO-CCSD(T)/def2-TZVP TightPNO in the gas phase, quasi-RRHO (omega0 100 cm-1), 1 M standard state, 298.15 K, Boltzmann ensembles over TS conformers and labels within 4.0 kcal/mol of the lowest label-level TS; channels strain, inter, solv and rest (thermal + conformer + mixing) |
| D-10 | solvents | toluene, chloroform, acetonitrile, DMSO, methanol (SMD and ALPB); solvent 1 / 2 = the pair with the largest weakest margin of G3a |
| D-11 | G3 / G4 | G3a: Set 0 in solvent 1 (D-5 conditions), straight barrier in solvent 2, barrier slopes differ by >= TAU_V; G3b: Set I and Set S in solvent 1 at the precise level; G4: row spread of dG++ <= RT ln 288 (half-lives 10 min - 48 h at one temperature), one major regioisomer along each row; reagents, solubility and analytics are the user's check |
| D-12 | stop rule | any gate fails -> STOP and report; no reagents are bought on a failed gate |
| D-13 | experiment test | per set, weighted least squares log10 k = alpha + beta sigma + dbeta max(0, sigma - sigma*), sigma* fixed (not refitted), t with n - 3 degrees of freedom, 95 %; Set 0: CI of dbeta contains 0 and the hinge deviates <= TAU_S / (RT ln 10); Set I: CI excludes 0 and the sign is the one the precise level predicts; Set S: opposite sign to Set I; Set V: straight and the joint slope difference to Set 0 excludes 0; Muggeo break estimate reported only |
| D-14 | nitrone E/Z, norbornene route | the precise level computes both nitrone isomers (reference = lower ensemble G); the configuration of each prepared nitrone is confirmed by NMR (NOE) before kinetics; the 2-aryl-norborn-2-ene synthesis route is not fixed here (no verified primary procedure found) and is part of the user's G4 check |
`````

### 부록 S. checksums — `SHA256SUMS`

`````text
d3734628685895f19d7bcff577964398a2981ff5bf72f47f046ccfd15a1940bf  wl_common.py
47abbfca276b382d1dd0fec648abd7a1e8ab322f29c1c43d2a80f040d8ae135e  grid.py
726153ae7fb3ebcf9d102671fc240598c212d2ed24e4a2cb3158458c51a3cba5  predict_wl.py
c2734d88ffe15759c52a67fa5b29e07072983adf0261cef56e623a227939d35f  score.py
413ea95c4d0f540b345024c45ebefe6bdb120b4054be27871ca39ba6aea2364f  dft_tasks.py
c233567638dd88062bb1031a06f74de279751a375f21e2bb33e00a0e33a62da0  precise.py
4ad05eb18e5ba4ec5bc025e8acc2097ebd4a4412e8e640395a91ae61d98d1c78  test_precise.py
5ed0899358612ef657b2a080a7af89c6da379a340cc07f2f387ea06e23a7dbd0  experiment.py
a52c8c5b3d3b95c96ad96f2951d21e7cc4c32043d3ffb03eff1c87bab82f51e1  jobs/wl_env.sh
d2b1825a1fc19c2e0963fa9524ba3ce41f5cc77710f70958b4f72f65923d665d  jobs/wl_py.slurm
ccda769aacccc4be4ef150736808c15a7c0c805a756a9ccff9bd05e8ee1c0027  jobs/wl_g2.slurm
0628cc88dded384bd628c4e3f60f3045078d66c9f6a6481e437c0ee6a3b6f4c6  jobs/wl_gx.slurm
7e4862b8e9444c1cb433c99fac422f2fbf6ac285d4350ccb9a758736e20c0b9f  jobs/wl_setup.slurm
af6e8773fd4bb62ee8ce02a2aa53d9b5dcf7061a9aee411b3ca3386876fb9b81  jobs/wl_submit.sh
260669adf1e3ec6c8e537396af72a60dc970ab285428f9c68685aabab58b0a76  jobs/wl_submit.slurm
08d6b5c1d79a28b5c0597d5be3caf69188f14e66cd80f8c4a7cedbc1dba6df81  jobs/wl_cycle.slurm
2324a2c148962f376f5e398208441af004e429a92dae37317b8b92c56bdda7f7  jobs/wl_pool.slurm
138437c97e94eae8944a46b180622955ee5701790670817e6cf8e8cb050e122a  DECISIONS.md
`````

