# D1XG2 — D1X 안쪽칸 ok 263행의 G2(xTB) 구조와 토큰 — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(HEAD `3a0dd0e` 또는 그 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XG2.md`로 commit한다.
**새 코드:** `analysis/d1x/g2/` · **결과:** `analysis/d1x/g2/results/`(이하 `results/`) · **scratch:** `$XG=/gpfs/tmp_cpu2/yeseo1ee/d1x/g2`
**읽기만 하는 것 (수정·삭제 금지):** `analysis/d1x/results/prereg_d1x.json`의 sha256 목록에 있는 파일 전부, `analysis/d1x/results/`의 기존 파일, `$XRUN=/gpfs/tmp_cpu2/yeseo1ee/d1x/run`, `$XS=/gpfs/tmp_cpu2/yeseo1ee/d1x/scratch`(queue, 작업 폴더 포함), `$XWORK=/gpfs/tmp_cpu2/yeseo1ee/d1x/work`, D1X ledger `/gpfs/tmp_cpu2/yeseo1ee/d1x/home01/d1_ledger`, D1G2 scratch `$G2=/gpfs/tmp_cpu2/yeseo1ee/d1_g2`, `analysis/d1_g2/`, `analysis/d1_pair/`, `analysis/espley_xtb_repro/`의 코드와 결과, D1 실행 트리, `gnn3/`
**돌고 있는 D1X 8행:** 그대로 둔다. D1X job(worker, successor, cycle)을 취소·수정·재제출하지 않는다. 남는 job 자리만 쓴다.
**순서:** 0 점검 → L 대상과 라벨 구조 → S smoke → G G2 구조 → W-1 commit·push → F 토큰 → W-2 commit·push → **멈춤**

- **대상은 지금 끝난 342행 가운데 DFT ok인 263행뿐이다.** 실패 79행과 아직 도는 8행은 다루지 않는다.
- 이 지시서는 **xTB 계산만** 한다. 학습, 분할, 평가, 결정 기록(DECISIONS.md)은 하지 않는다.
- **D1X 라벨 에너지 값은 보지 않는다.** 코드가 라벨 레코드를 읽어야 하는 곳(L-4)에서는 에너지 키를 읽는 즉시 NaN으로 바꾸고, 어떤 출력·로그·보고에도 에너지 값을 쓰지 않는다. D1X 사전 등록(`PREREG_D1X.md` "라벨 값을 보지 않는다")을 지키기 위해서다.
- 10절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`(`--time=48:00:00`)로 하고, 로그인 노드에서는 제출·조회·git만 한다. 상주 프로세스(nohup, 루프, 폴링)는 두지 않는다. MaxJobs 10, MaxSubmit 20이며 배열 원소 하나가 한 칸이다.

---

## 1. 무엇을, 왜

- D1X 라벨링(`docs/specs/D1X.md`)은 첫 제출 350행 중 342행이 끝났다(사용자 화면, 2026-12-17 07:48 KST: ok 263, TS를 못 찾음 52, stereo 불일치 17, infra_fail 4, 기타 4, TS 검사 탈락 2).
- 모델(pairgnn-share PairGNN)은 반응마다 **G2 토큰**을 입력으로 쓴다. G2는 반응 SMILES에서 xTB만으로 찾은 TS(D1G2.md 2절)이고, 토큰은 그 위에서 계산한 원자·전역 xTB 특징이다. D1X.md는 "g2 입력 생성"을 범위에서 뺐으므로 안쪽칸 반응에는 G2 구조도 토큰도 아직 없다.
- D1G2 코드는 라벨에 두 군데 기대므로 이 지시서는 DFT 결과 폴더를 읽는다(에너지는 빼고):
  - G2 마무리(`g2_autode.finalize`)는 G2 TS의 원자 순서를 **DFT 라벨 TS의 순서**에 맞추고(`remapped`, 안 되면 `.fail_order`), 그 판정에 라벨 TS `ts.xyz`, 기준 구조 `ref_dipole.xyz`·`ref_dipolarophile.xyz`, 분할 `sp/eda.inp`, 라벨 `formed_pairs_ts`를 쓴다.
  - 특징 코드(`xtb_slice.ts_fragments`, `ESPLEY_PARTITION=label`)는 **라벨 분할 A_idx**(eda.inp의 (1) 원자)와 라벨 레코드(`formed_pairs_ts`, 전하, `ts_file` 등)를 쓴다. `xtb_slice.process_one`은 라벨 에너지 키도 읽어 `dft_*` 열로 옮기는데, 이것이 182개 전역 특징이나 토큰에 들어가지 않는지는 F-1이 확인한다.
- 토큰은 반응마다 따로 만들어지고 표준화는 학습 때 한다(`fu2/tokens.py` 머리말: "Numeric standardisation is NOT done here"). 그래서 D1X 토큰을 따로 만들어도 D1 토큰과 같은 척도다.

## 2. 이름

| 이름 | 값 |
|---|---|
| `$XQ` | `$XS/queue` (D1X 작업 대기열; `monitor.py`의 `Q`) |
| `$XL` | `/gpfs/tmp_cpu2/yeseo1ee/d1x/home01/d1_ledger` (`monitor.py`가 `AR.collect`에 주는 ledger) |
| `$PGS` | pairgnn-share checkout, commit `84e9ce4`. 클러스터의 사본을 쓰고, 없으면 `https://github.com/yeseolee-chem/pairgnn-share`를 `$XG/pairgnn-share`에 clone해 `84e9ce4`로 checkout한다. 비교에만 쓰고 고치지 않는다 |
| 행 id | 안쪽칸 반응의 rxn_id = `meta_rxn_id`(3000001…, `x_common.META0` + 행 번호). D1 rxn_id(1000001…)와 겹치지 않는다 |

## 3. Phase 0 — 점검

1. `cd $WT && git fetch origin && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x이고 추적 파일 변경이 없어야 한다. 아니면 STOP.
2. `sample.py check`를 `analysis/d1x/jobs/py.slurm`(ENVN=reactot)으로 한 번 돌린다. exit 0이 아니면 STOP.
3. job 자리: 실행 중 수와 전체(대기 포함) 수를 세어 `free_run = 10 − 실행 중`, `free_submit = 20 − 전체`를 적는다. 모든 제출은 이 안에서 한다. 0이면 보고하고 자리가 날 때 제출한다.

## 4. Phase L — 대상과 라벨 구조

**L-1 행 상태.** `monitor.py`와 같은 방법으로 얻는다: `$XRUN`의 `aggregate_run.collect(cfg, $XRUN/d1x_manifest.csv, $XQ, deep=False, ledger_dir=$XL)`를 `$XRUN/d1x_tasks.csv`의 행에 적용하고, `class ∈ aggregate_run.FINAL`이면 끝난 행이다. 끝난 행 수와 class별 수를 적는다(342, ok 263이어야 한다). 다르면 그 시점 숫자를 보고하고, 그 시점의 ok 행 전부를 대상으로 삼는다(멈추지 않는다).

**L-2 대상 목록** `results/targets_g2.csv`: class = ok인 행. 열은 job_id, meta_rxn_id, dipole, skeleton, core, order_rank(`$XWORK/S/pi_order.csv.gz`), 그리고 `analysis/d1x/results/interior_manifest.csv.gz`의 regio, face, stereo_index. 순서는 쌍극자별 π_d 순서다. 쌍극자별 수를 보고한다.

**L-3 라벨 구조 복사** → `$XG/lab_jobs/<job_id>/`. 행마다 `ts.xyz`, `ts_result.json`, `ref_dipole.xyz`, `ref_dipolarophile.xyz`, `sp/eda.inp`, 그리고 라벨 레코드의 `ts_file`·`rel1_file`·`rel2_file`이 가리키는 파일을 원본 그대로 복사한다.
- 원본 위치는 `aggregate_run.py`가 한 작업의 파일을 찾는 방식 그대로 찾는다(대기열의 작업 폴더, 아니면 ledger 묶음). 행마다 출처를 `results/lab_jobs_source.csv`에 적는다.
- 원본은 읽기만 한다. 파일이 하나라도 없는 행은 목록으로 보고하고 G2 대상에서 뺀다. 10행 넘게 빠지면 STOP.

**L-4 에너지를 가린 라벨 레코드** `$XG/inputs/labels_struct_d1x.json`.
- 라벨 레코드는 D1X가 쓸 집계와 같은 코드로 만든다: `aggregate_run.py --final`을 `collect.py agg`와 같은 인자로 돌리되 `--out $XG/agg`로 보낸다(`$XWORK`에 쓰지 않는다).
- **돌리기 전에** `aggregate_run.py`의 `--final` 경로를 읽고, `--out` 밖(대기열, `$XS`, ledger, `$XRUN`)에 아무것도 쓰지 않는지, 아직 도는 8행의 상태를 바꾸지 않는지 확인한다. 하나라도 아니면 STOP.
- 대상 행의 레코드를 메모리에서 읽고 **에너지 키를 NaN으로 바꾼 뒤** 쓴다. 에너지 키 = 값이 수치이고 이름이 `_eh`, `_kcal`, `_dft`로 끝나는 키 전부와 `collect.LABEL10`. 실제 목록은 D1 `labels_d1_cr2.json`의 키 집합에서 같은 규칙으로 만들어 `results/masked_keys.json`에 적는다. `cr` 필드 안의 에너지(`orig` 등)도 같은 규칙으로 가린다.
- 가린 뒤 `$XG/agg`에 있는 에너지가 든 라벨 파일은 지운다(같은 명령으로 다시 만들 수 있다). 가리기 전 레코드는 출력하지 않는다.
- 검사:
  - (L-4a) 레코드의 rxn_id = `interior_manifest`의 meta_rxn_id. 다르면 STOP.
  - (L-4b) `formed_pairs_ts`가 `$XG/lab_jobs/<job_id>/ts_result.json`의 `formed_pairs_ts`와 같다(`"i-j k-l"` 형식). 다른 행이 있으면 STOP.
  - (L-4c) charge1, charge2, n_f1, n_f2, ts_file, rel1_file, rel2_file이 모든 행에 있다.
  - (L-4d) 저장한 파일의 에너지 키에 NaN이 아닌 값이 하나도 없다.

**L-5 특징 입력.** D1G2 `prep_g.py inputs`와 같은 규칙으로 만든다.
- `$XG/inputs/input_meta_d1x.csv`: rxn_id, A_idx = `sp/eda.inp`에서 (1) 표지 원자, 0부터 센다. `d1_phase_p.parse_eda_inp`로 읽는다.
- `$XG/prof/<meta_rxn_id>` → `$XG/lab_jobs/<job_id>` 심볼릭 링크.
- 게이트(prep_g G-1과 같음): eda.inp 원소 = ts.xyz 원소, 좌표 차 ≤ 1e-6 Å, (1) 수 = n_f1, (2) 수 = n_f2. 어긋난 행은 이유와 함께 보고하고 G2 대상에서 뺀다.

## 5. G2 방법과 wrapper

**방법은 `docs/specs/D1G2.md` 2절과 같다.**
- autodE 1.4.5, `analysis/d1_g2/config_g2.yaml`. hmethod의 ORCA 계산은 모두 `XTB2 ALPB(water)`만 쓰고 CPCM·SMD 블록은 넣지 않는다(`g2_configure`).
- 기준 구조는 `xtb_refine`(`xtb --opt tight --alpb water --gfn 2`, ΔG는 `xtb --ohess --alpb water`)으로 만들고, Coley 규칙과 문턱(RMSD > 0.05 Å, ΔG < −0.239 kcal/mol)은 그대로 둔다.
- `stereo_check.py`, TS gate(`run_ts.analyse`), `retry_infra_once`, finalize(원자 순서 맞춤, TS에서 `XTB2 ALPB(water) Freq`, 허수 진동수 검사)도 그대로 쓴다.
- 반응당 1회만 돈다.

**wrapper `analysis/d1x/g2/g2_x.py`.** `g2_autode.py`를 import만 하고 파일은 고치지 않는다. `cmd_one`과 `cmd_pool`(약 60줄)을 D1X용으로 다시 쓰되, 아래 다섯 가지만 그 프로세스 안에서 바꾼다.

| 바꾸는 것 | D1G2 | D1XG2 |
|---|---|---|
| scratch (`g2_common.G2`, 환경변수 `D1G2_SCRATCH`) | `$G2` | `$XG` → 출력 `$XG/g2_final/<meta_rxn_id>/`, 작업 기록 `$XG/jobs/<job_id>/`, 로그 `$XG/logs/` |
| 매니페스트 `G.MANIFEST` (`pc.load_job`, `stereo_check --manifest`) | D1 `d1_manifest.csv` | `$XRUN/d1x_manifest.csv` (sha256 기록) |
| 대상 행 `G.targets()` | D1 라벨 행 | L-4 레코드(rxn_id = meta_rxn_id; `formed_pairs_ts`, `charge1`, `charge2`만 쓰인다) |
| 라벨 구조 폴더 `G.DP.D1_JOBS` (`finalize`, `lab_A_idx`) | D1 작업 폴더 | `$XG/lab_jobs` |
| TS template 폴더 (`G.G2 / "ts_templates"`) | `$G2/ts_templates` | `$XG/ts_templates` |

- TS template은 시작 전에 `$G2/ts_templates`를 `$XG/ts_templates`로 **한 번 복사**한다. 이유: D1G2는 template이 쌓여 가는 상태에서 돌았으므로, 빈 폴더로 시작하는 것보다 그 상태에 가깝고 결과가 실행 순서에 덜 기대게 된다. 복사한 파일 수와 목록 sha256을 보고서에 적는다. `$G2` 쪽은 읽기만 한다.
- `analysis/d1_g2/jobs/g2.slurm`은 `D1G2_SCRATCH`를 `$G2`로 고정하므로 쓰지 않는다. 그 사본 `analysis/d1x/g2/jobs/g2x.slurm`을 만들어 `D1G2_SCRATCH=$XG`와 `--output` 경로만 바꾼다. 환경은 `G2ENV=d1`(D1 실행 환경)이다.
- `g2_common.assert_path`는 `$G2`(= 이제 `$XG`)와 `analysis/d1_g2/results`에만 쓰기를 허용한다. wrapper는 `analysis/d1_g2/results`에 쓰지 않는다.
- 이미 `.done`이나 `.fail_*`가 있는 행은 건너뛴다. 그래서 48 h에 잘려도 같은 명령을 다시 제출하면 이어서 돈다.

## 6. Phase S — smoke

- 쌍극자마다 π_d 순서 첫 대상 1행씩, 모두 5행을 한 job(20코어, 5행 동시)으로 돌린다.
- 확인:
  - `result.json`에 D1G2와 같은 항목이 있다.
  - `$XG/jobs/<job_id>/inputs.tar.gz`의 모든 ORCA 입력 첫 줄에 `XTB2 ALPB(water)`가 있고, 범함수·기저·`CPCM`·`SMD` 단어가 없다.
  - ok 행의 `ts.xyz` 원자 순서가 `$XG/lab_jobs/<job_id>/ts.xyz`와 같다.
- 같은 이유의 실패가 3건 이상이면 STOP. 통과하면 묻지 않고 G로 간다.

## 7. Phase G — G2 구조

- 나머지 대상을 `targets_g2.csv` 순서로 `g2_x.py pool`로 돌린다. D1G2와 같이 job 하나에 48코어, 반응 12개 동시(반응당 4코어)로 하고, 노드 크기는 `sinfo -p cpu1,cpu2 -o "%.9P %.6t %C"`로 확인한다. job 수는 `free_run` 안에서 1–2개로 한다.
- 비용: D1G2는 9,266행에 3,114.8 코어시간(행당 평균 0.34, 중앙값 0.25; `analysis/d1_g2/results/G_report.json`)이었다. 263행이면 약 90 코어시간이고, 48코어 job 하나로 몇 시간 걸린다.
- 끝나면 `results/G_status.csv`(meta_rxn_id, job_id, dipole, skeleton, g2_status, 이유, remapped, core_h_total)와 `results/G_report.json`을 쓴다. 보고서에는 쌍극자별 G2 ok 비율과 D1G2의 같은 값(G_report `by_dipole`: azide 0.970, azomethine ylide 0.871, carbonyl ylide 0.897, nitrile oxide 0.912, nitrone 0.974)을 나란히 적는다.
- **W-1:** 여기까지를 commit·push한다(9절). F에서 멈추더라도 G 결과는 남는다.

## 8. Phase F — 토큰 (G2 ok 행)

D1G2의 F는 `analysis/d1_g2/phase_fh.py`가 돌렸지만, 그 파일은 결과를 `analysis/d1_g2/results`(경로 고정)에 쓰므로 쓰지 않는다. **같은 자식 명령과 같은 환경을 경로만 바꿔** `analysis/d1x/g2/tokens_x.py`에서 부른다. 자식 명령과 환경 변수는 `phase_fh.py` 머리말의 F 절과 `atoms_env()`에 있는 그대로다.
- 특징: `analysis/d1_pair/jobs/g.slurm`, `PYENV=venv5`. `d1_features.py runroot <G1_ROOT> <out> <ids.csv> i n --labels L --meta M --prof P` → `d1_features.py mergeroot` → X182 parquet. `check_engines`가 tblite·xtb 판을 확인한다.
- 원자 값과 토큰: `fu2/atoms.py root run i n` → `root gate` → `root tokens`. 환경은 `D1PAIR_PHASE=FROOT`, `FU2_ATOM_VERSION=fu2-atoms-3-g2`, `FU2_TOKEN_VERSION=fu2-tokens-3-g2`(D1G2와 같은 판 이름)이고, `FU2_SCR`·`FU2_RES`·`FU2_X182`는 D1G2·D1PAIR 것과 다른 경로로 둔다.

**F-1 재현 검사 (먼저, 에너지를 가린 채로).**
- D1 반응 5개(쌍극자마다 1개)를 고른다. D1G2 G2 ok이고 `$PGS/upstream_data/dataset/T_manifest.csv`에 있는 반응 중 rxn_id가 가장 작은 것이다.
- 입력: `G1_ROOT=$G2/g2_final`(읽기만), `--labels` = D1G2 `$G2/G/labels_d1_g2.json`의 그 5행에 **L-4와 같은 규칙으로 에너지 키를 NaN으로 바꾼 것**, `--meta` = `$G2/G/input_meta_d1_g2.csv`, `--prof` = `$G2/prof`.
- 출력은 모두 `$XG/tokcheck/` 아래로 보낸다.
- 다섯 토큰의 sha256이 `T_manifest.csv`와 모두 같아야 한다. 하나라도 다르면 키별(`Z`, `bin`, `num`, `pos`, `edges`, `etype`, `glob`) 최대 차를 적고 STOP. 이 검사가 통과해야 (a) 이 경로가 D1 토큰을 그대로 재현하고, (b) 라벨 에너지가 토큰에 들어가지 않으며, (c) 5행만 모아도 전역 특징이 바뀌지 않는다는 것이 확인된다.

**F-2 D1X 토큰.**
- 입력: `G1_ROOT=$XG/g2_final`, `--labels $XG/inputs/labels_struct_d1x.json`, `--meta $XG/inputs/input_meta_d1x.csv`, `--prof $XG/prof`, ids = G2 ok인 meta_rxn_id.
- 출력: X182 `$XG/X182_d1x_g2.parquet`, 토큰 `$XG/fu2/tokens/<meta_rxn_id>.npz`, 보고 `results/fu2/`(`Q_manifest.csv`, `Q_report.json`, `T_manifest.csv`, `T_report.json`).
- 게이트(Q, T-a)는 바꾸지 않는다. `T_report`의 `pairs_missing_atoms`는 D1PAIR 쌍 목록 기준이라 D1X에서는 전부 누락으로 나온다. 게이트가 아니므로 보고서에 그 뜻만 적는다.
- `results/F_report.json`: 대상 수, X182 ok 수, Q 통과 수, 토큰 수, 탈락 행과 이유(쌍극자별).

## 9. Phase W — 보고 · commit · push

**`results/REPORT_D1XG2.md`** (한국어, 표 위주):
1. 실행 요약: commit, 기간, job id, 사용 코어시간, template 복사 기록
2. 대상: L-1 class 표, 대상 263(또는 그 시점 수), L-3·L-5에서 빠진 행
3. G2: 쌍극자 × 골격별 ok·실패 수, 실패 이유, remapped 수, D1G2와 비교
4. F-1 결과(5행 sha256 일치 여부), F-2 토큰 수와 탈락
5. 남은 것: 아직 도는 8행과 실패 79행은 이 지시서 범위 밖이라는 것

**commit 범위:** `docs/specs/D1XG2.md`, `analysis/d1x/g2/`(코드, job 파일, `results/`). 구조 파일, npz, `$XG/inputs`는 commit하지 않고 경로와 sha256만 적는다.

**push:** W-1(G 뒤), W-2(F 뒤) 각각 `git push origin d1x`. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP. 마지막으로 push한 HEAD를 보고서에 적어 다시 commit·push한 뒤 **멈춘다.**

## 10. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `sample.py check` 실패 |
| L | 10행 넘게 라벨 구조가 없음; `aggregate_run --final`이 `--out` 밖에 쓰거나 도는 행을 건드림; L-4a, L-4b, L-4d 실패 |
| S | 같은 이유의 실패 3건 이상; ORCA 입력에 `XTB2 ALPB(water)` 말고 다른 방법이 들어감 |
| F | F-1 sha256 불일치; 특징 엔진 판이 다름(`check_engines` exit 3); Q 또는 T-a 게이트 STOP |
| W | fast-forward 불가 |
| 언제든 | D1G2 2절과 다른 방법이 필요해짐; D1X job, 등록 파일, `$G2`, D1 결과를 고쳐야 함; D1X 라벨 에너지를 출력하거나 저장해야 함; force push가 필요함 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다.
