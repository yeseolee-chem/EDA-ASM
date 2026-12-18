# D1XS — D1X 안쪽칸 surrogate 학습·평가 (첫 제출 350행 종료 후, 보충 생략) — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(HEAD `619a12d` 또는 그 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XS.md`로 commit한다.
**새 코드:** `analysis/d1x/surrogate/` · **결과:** `analysis/d1x/surrogate/results/`(이하 `results/`) · **scratch:** `$SS=/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate`
D1X의 `analysis/d1x/results/`와 D1XG2의 `analysis/d1x/g2/results/`는 경로를 다 적는다.
**모델:** pairgnn-share `84e9ce4`(이하 `$PGS`). import만 하고 고치지 않는다.
**읽기만 하는 것 (수정·삭제 금지):** `analysis/d1x/results/prereg_d1x.json`의 sha256 목록에 있는 파일 전부, `$PGS`, D1 데이터와 실행 트리, `$G2R`, `$GR`, `gnn3/`, `analysis/` 아래 D1 단계 코드(`g2r`, `gnn3r2`, `d1_pair`, `deploy`, `espley_xtb_repro`). D1X 코드(`collect.py`, `refs_cr.py`, `report.py`)와 D1XG2 코드는 각 지시서가 정한 출력만 쓴다.
**순서:** 0 점검 → A 결정 기록 commit·push(**D1X 라벨 값을 열기 전**) → G 남은 ok 행의 G2·토큰 → C D1X Phase R·C·W(보충 생략) → Q D1 필터 → P 분할·자격·Add 집합 → L 주 분석 학습 → E 주 분석 평가 commit·push → S 보조 학습 → E2 교차 평가 commit·push → **멈춤**

- 14절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`(`--time=48:00:00`)로 하고, 로그인 노드에서는 제출·조회·git만 한다. 상주 프로세스(nohup, 루프, 폴링)는 두지 않는다. MaxJobs 10, MaxSubmit 20이며 배열 원소 하나가 한 칸이다. 사용자의 다른 잡은 건드리지 않는다.
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.

---

## 1. 무엇을, 왜

- D1X 라벨링(`docs/specs/D1X.md`)의 첫 제출 350행이 모두 끝난 뒤에 돌린다. 2026-12-17 11:21 기준 ok 267행 중 234행이 G2 토큰을 얻었다(`analysis/d1x/g2/results/REPORT_D1XG2.md`; 모델 토큰과 같은 D1-G2R 라벨 없는 경로, F-1 통과).
- **사용자 결정 1 (2026-12-16, 카드):** "사전등록 주분석 + 교차 보조". 주 분석은 PREREG 9-3 분할 그대로(eval 행만 평가, train 행에서만 라벨 추가)다. 보조 분석(교차 평가)은 주 분석 결과를 commit한 뒤에만 학습한다. → D-31
- **사용자 결정 2 (2026-12-17 15:27 KST):** "현재 라벨도 기존 라벨과 같은 똑같은 필터를 씌워야 한다." D1 라벨 9,266행이 모델 데이터 8,591행이 되기까지 거친 필터를 D1X 행에 같은 코드로 적용한다(3절). → D-32
- **사용자 결정 3 (2026-12-17 15:33 KST, 카드):** 사전 등록된 보충(D1X.md 5-3, Phase T)을 하지 않고 첫 제출 350행으로 학습한다. → D-33
- 판정 기준과 수식은 문서 "D1 안쪽칸 surrogate: 개선 판정 기준과 수식"(https://claude.ai/artifact/BTecPRHobEbRTFih2eqZFJ)을 따른다. 여기에는 실행 규칙만 적는다.
- 예상 규모(행 상태만으로 셈, 라벨 값 없음; 11:21의 ok 267행, Q 필터 전): 라벨 추가 후보(train, G2 토큰, 축 앵커 ≥ 1) 약 112행, 주 분석 평가 행(eval, G2 토큰, 축 앵커 2개) 약 98행. Q 필터와 P-4 뒤에는 더 줄어든다. 그래서 λ = 100은 만들어지지 않을 수도 있다(8절 규칙).

## 2. 이름

| 이름 | 값 |
|---|---|
| `$XRUN`, `$XS`, `$XWORK` | `/gpfs/tmp_cpu2/yeseo1ee/d1x/run`, `…/d1x/scratch`, `…/d1x/work` (`analysis/d1x/x_common.py`) |
| `$XG` | `/gpfs/tmp_cpu2/yeseo1ee/d1x/g2` (D1XG2 scratch: G2, X182, 토큰 `$XG/fu2/tokens/<meta_rxn_id>.npz`) |
| `$SS` | `/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate` (새로 만든다) |
| `$PGS` | `$XG/pairgnn-share` (D1XG2가 clone한 GitHub 사본, `84e9ce4`). HEAD가 `84e9ce4`인지 확인한다 |
| `$PGENV`, `$PGTOK` | `/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn`, `/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens` (`$PGS/pipeline/model/jobs/*.slurm`의 값) |
| `$G2R`, `$GR` | `analysis/g2r/g2r_common.py`의 G2R scratch, `analysis/gnn3r2/gr_common.py`의 `GR`(`/gpfs/tmp_cpu2/yeseo1ee/gnn3r2`) |
| 행 i | 안쪽칸 반응. rxn_id = meta_rxn_id(3000001…) |
| 축 앵커 | `anchors_d1x.csv`의 `rxn_XH`(R2 = H), `rxn_HY`(R1 = H). 가산 모델에는 `rxn_HH`도 쓴다 |
| λ, o, σ_o | 추가한 안쪽칸 라벨 수, 순서 번호(1, 2, 3), 순서(D-31 (1)) |
| 방향 | `primary`(train 행을 더하고 eval 행을 평가), `swap`(eval 행을 더하고 train 행을 평가; 보조) |

## 3. D1 라벨 필터와 D1X 적용 (D-32)

D1 라벨은 아래 순서로 걸러졌다: 9,266(cr2) → 9,252(X) → 8,617(사용 가능) → 8,594(계열·P-4) → 8,591(형성 결합 QC). 근거 파일은 `analysis/g2r/results/X_targets.csv`(9,252행), `analysis/gnn3r2/results/B_row_status.csv`(in_dataset 8,594, not_usable 635, p4_dropped 11, singleton 6, no_family 6), `$PGS/pipeline/README.md`(T02735, T06458, T06611 제외 → 8,591)다.

| # | D1에서 | 코드 (그대로 import하거나 같은 식) | D1X 행에 |
|---|---|---|---|
| Q-1 | 라벨 게이트(G1–G3, 보조 게이트), class ok | D1 `aggregate_run.py --final` | D1X C-2(ok 행 전부 통과, 아니면 STOP). 같은 코드다 |
| Q-2 | 기준 구조 통일(cr2) | D1LADDER Phase Q·V | D1X Phase R(`refs_cr.py`, 사전 등록, DECISIONS D-10) |
| Q-3 | `flag_short_forming` 또는 `flag_regio_ambiguous`가 참인 행 제외 | `analysis/g2r/x_targets.py` 2 | 같은 규칙으로 제외 |
| Q-4 | 위생(tolerant: d1, d2 ≥ −0.5, d2 ≤ 50)과 기준 초과분(같은 key 최솟값 대비 > 20 kcal/mol). D1에서는 STOP 조건이었고 걸린 행이 0이었다 | `x_targets.py` 5, X-6 (`D_MIN_TOL`, `D2_MAX`, `EX_MAX`) | 걸린 행을 제외한다(D1 데이터에 그런 행이 없으므로). 초과분의 최솟값은 D1 cr2 행과 D1X 행을 합쳐 key마다 잡는다 |
| Q-5 | 사용 가능 = G2 라벨 없는 경로 `.done`, X182 행, 토큰 | `analysis/g2r/u_usable.py` | D1XG2 산출물(`$XG/g2lf_final`, `$XG/X182_d1x_g2.parquet`, `$XG/fu2/tokens`)로 같은 판정 |
| Q-6 | closure: \|barrier − (strain + inter + solv)\| ≤ 0.1 kcal/mol (D1 전부 통과, 최대 0.098) | `pairgnn.data.read_reactions`의 `CLOSURE_TOL` | 넘는 행 제외(그대로 두면 `Dataset`이 열리지 않는다) |
| Q-7 | 형성 결합 QC: 짧은 형성 결합이 라벨 TS에서 > 3.0 Å이고 입력 TS(토큰 `pos`)에서 < 2.5 Å이면 제외 | `$PGS/pipeline/tables/make_tables.py` `forming_bond_qc` | 라벨 TS = `$XS/geometries/<job_id>/ts.xyz`(collect 출력). 토큰과 원소·원자 순서가 다른 행은 D1에서는 exit 3이었다: D1X에서는 제외하고 보고하며, 5행을 넘으면 STOP |
| Q-8 | 짝 P-4: 구성원–기준 짝의 고리 입체 비교, `v2 == "mismatch"`인 짝을 버림(`ring_fail` 등 나머지는 둠) | `analysis/gnn3r2/pairs_r.py` `p4` = `d1_phase_p.ring_info` / `compare` | 짝 (i, 축 앵커)마다 같은 함수로 비교(a = i, b = 앵커). mismatch인 앵커는 i에게 없는 것으로 친다 |
| Q-9 | 계열에 못 들어간 행(singleton, no_family) 제외 | `pairs_r.py` 행 상태 | P-4를 통과한 축 앵커가 하나도 없는 행은 학습·평가에서 빠진다 |
| Q-10 | 기준 후보가 여럿이면 제외(`H_ambiguous`, 기준 중복 `keep=False`) | `d1_pairs.build` | `anchor_map.py`의 "ambiguous"(앵커 없음). D-31 (3) 규칙 그대로 |

- D1에서 거르지 **않은** 것은 여기서도 거르지 않는다: `flag_async`, `flag_small_extra_imag`, 형제 중복(D1X C-3, 보고만).
- 9-3 분할은 필터 전 ok 행 전부로 이미 정해진다(`split_d1x.csv`). **필터 뒤에 다시 나누지 않는다.** 걸린 행은 자기 쪽(eval 또는 train)에서 빠질 뿐이다.
- 앵커(D1 행)는 모델 데이터 8,591행 안에서만 고르므로(D-31 (3)) 이미 같은 필터를 지났다.

## 4. Phase 0 — 점검

1. `cd $WT && git fetch origin && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x이고 추적 파일 변경이 없어야 한다. 아니면 STOP.
2. `sample.py check`를 `analysis/d1x/jobs/py.slurm`(ENVN=reactot)으로 한 번 돌린다. exit 0이 아니면 STOP.
3. 행 상태: D1XG2 `l_x.py`의 L-1과 같은 방법(`aggregate_run.collect(..., deep=False)`, `class ∈ aggregate_run.FINAL`)으로 첫 제출 350행의 class를 센다. 라벨 값은 읽지 않는다. **진행 중인 행이 하나라도 있으면** 쌍극자별 상태표만 보고하고 여기서 멈춘다(제출 없음, 대기 루프 없음).
4. 보충 생략 기록용 표: 쌍극자마다 ok_d, t_d(41/40/73/73/73), 부족분 max(0, t_d − ok_d), 그리고 D1X.md 5-3 규칙이었다면 냈을 k_d = ⌈(t_d − ok_d) / max(ok 비율, 0.3)⌉. `results/T_skipped.csv`로 쓴다.
5. job 자리: 실행 중 수와 전체 수로 `free_run = 10 − 실행 중`, `free_submit = 20 − 전체`를 적는다. 모든 제출은 이 안에서 한다.

## 5. Phase A — 결정 기록 commit·push (라벨 값을 열기 전)

**이 단계의 push가 끝나기 전에는 어떤 D1X 라벨 값도 열지 않는다.** `collect.py`, `refs_cr.py`도 돌리지 않는다.

1. `analysis/d1x/results/DECISIONS.md` 끝에 `## Phase X (surrogate, docs/specs/D1XS.md)` 머리와 표 머리(`| # | 상황 | 결정 |`)를 쓰고 15절의 **D-31, D-32, D-33**을 그대로 덧붙인다. D-31 이상의 번호가 이미 있으면 STOP. D-33 끝의 "값:" 자리는 4-4의 `T_skipped.csv` 값으로 채운다.
2. `analysis/d1x/surrogate/`에 `anchor_map.py`, `evaluate_d1x.py`, `test_synthetic.py`를 16절에서 글자 그대로 옮긴다. sha256이 16절 값과 같아야 한다(다르면 STOP).
3. `test_synthetic.py`를 py.slurm(ENVN=reactot, `SCRIPT=surrogate/test_synthetic.py`, `ARGS=$SS/synth`)으로 돌린다. 마지막 줄이 `ALL PASS`가 아니면 STOP.
4. `anchor_map.py`를 py.slurm(ENVN=reactot)으로 돌린다. 입력 `--manifest analysis/d1x/results/interior_manifest.csv.gz --plan analysis/d1x/results/S_plan.json --d1 $PGS/upstream_data/cr2/X_targets.csv --dataset $PGS/pipeline/model/data/reactions.csv`, 출력 `--out results/anchors_d1x.csv`.
   - A-1: 출력의 (job_id, order_rank)가 `$XWORK/S/pi_order.csv.gz`와 모두 같다. 다르면 STOP.
   - A-2: 첫 줄 주석을 뺀 본문의 sha256을 적는다. RDKit 2026.09.3으로 만든 본문은 `ce7e42588b853e1997b5346bbc40e9718c792cdb3319d106400fc736c699c581`(첫 제출 350행: 두 축 앵커 223, 하나 이상 280, 세 앵커 197)이다. 다르면 다른 행과 이유를 보고하고 reactot 결과를 쓴다(멈추지 않는다).
5. 이 파일을 `docs/specs/D1XS.md`로 둔다. commit `D1XS A: D-31..D-33 (before any D1X label value is read), surrogate scripts, anchors` → push. push한 commit을 `results/A_commit.txt`에 적어 두고 다음 commit에 넣는다.

## 6. Phase G — 남은 ok 행의 G2·토큰 (라벨 없음)

- 대상: 4-3의 ok 행 중 `analysis/d1x/g2/results/targets_g2.csv`(267행)에 없는 행.
- 방법: `REPORT_D1XG2.md` X-8의 순서 그대로 같은 명령을 다시 낸다: `l_x.py run` → `g2_deploy.py pool`(`jobs/g2x.slurm`) → `g_x.py report` → `m_x.py run` → `feat_lf` / `tokens_lf`(`jobs/gx.slurm`) → `report_x.py`. 이미 `.done`/`.fail_*`인 행은 건너뛴다.
- 검사 G-1: 앞서 만든 234개 토큰의 sha256이 바뀌지 않는다(`analysis/d1x/g2/results/artifacts.json`의 목록 sha256 `15ea76d9…`와 행별 값). 바뀌면 STOP.
- commit `D1XS G: G2 / tokens for the ok rows finished after 12-17 11:21` → push.

## 7. Phase C — D1X Phase R·C·W (보충 생략)

- `docs/specs/D1X.md` 8–10절을 그대로 한다: `collect.py agg`(ENVN=d1) → `refs_cr.py run`(ENVN=reactot) → `collect.py final`(reactot) → Phase W 보고서·commit·push. 결과 폴더는 원래의 `analysis/d1x/results/`다. D1X.md의 STOP 조건이 그대로 적용된다.
- Phase T는 D-33에 따라 하지 않는다. `RUN_REPORT_D1X.md` 3절(표본)에 `T_skipped.csv`의 표와 "D-33: 보충 생략"을 적는다.
- 이 단계부터 라벨 값을 읽는다.

## 8. Phase Q — D1 필터 (`surrogate/filters_x.py`)

새 스크립트 `analysis/d1x/surrogate/filters_x.py`가 3절의 Q-3–Q-9를 적용한다. 판정 코드는 D1 코드를 import해서 쓰고, 상수(`D_MIN_TOL`, `D2_MAX`, `EX_MAX`, `QC_LABEL_MIN`, `QC_INPUT_MAX`, `CLOSURE_TOL`)는 그 모듈에서 읽는다. 숫자를 새로 적지 않는다.

**먼저 D1에서 같은 결과가 나오는지 확인한다(QV, 하나라도 어긋나면 STOP).**
- QV-1: Q-3 + Q-4를 D1 cr2 9,266행에 적용 → 남은 job_id가 `analysis/g2r/results/X_targets.csv` 9,252행과 같다.
- QV-2: Q-7을 D1 8,594행(`$PGS/upstream_data/dataset/reactions.csv`)에 적용 → 제외가 정확히 T02735, T06458, T06611이다. 라벨 TS는 pairgnn-share labels 단계의 `geometries/<job_id>/ts.xyz`, 토큰은 `$PGTOK`이다. 라벨 TS 파일을 찾을 수 없으면 QV-2만 건너뛰고 이유를 적는다(STOP 아님).
- QV-3: `analysis/gnn3r2/results/F_pairs_r.csv`에서 `numpy.random.default_rng(20261217)`로 고른 50짝의 `p4_v2`를 같은 코드로 다시 내어 모두 같다. D1 행의 고리 기술은 `$GR/B/p4_cache.pkl`을 쓴다(없으면 `d1pair_common.D1_JOBS`에서 다시 만든다. 둘 다 없으면 STOP).

**D1X에 적용.** 대상은 `analysis/d1x/results/labels_d1x.json`의 ok 행 전부(eval, train 모두)다.
- Q-8의 i 쪽 고리 기술은 `d1_phase_p.ring_info`를 그대로 쓰되, 그 프로세스 안에서만 `d1pair_common.D1_JOBS`를 D1X 작업 폴더(`$XS/jobs`; `ts.xyz`와 `sp/eda.inp`만 읽음)로 바꾼다. 라벨 레코드는 `labels_d1x.json`의 것이다.
- 출력:
  - `results/Q_rows.csv`: job_id, meta_rxn_id, dipole, core, split, Q-3 … Q-7 통과 여부, 처음 걸린 필터, n_axis_anchors(원래), n_axis_anchors_p4
  - `results/Q_p4.csv`: job_id, anchor(XH / HY), rxn_anchor, p4_status, p4_v2
  - `results/anchors_d1x_p4.csv`: `anchors_d1x.csv`에서 P-4 mismatch인 `rxn_XH`·`rxn_HY`를 비우고 `status_*`를 `p4_mismatch`로 바꾼 것(그 밖은 그대로)
  - `results/labels_d1x_3ch_f.parquet`: `analysis/d1x/results/labels_d1x_3ch.parquet`에서 Q-3 – Q-7을 모두 통과한 행만(열 그대로)
  - `results/Q_report.json`과 깔때기 표(쌍극자 × split × 단계별 남은 행 수, D1의 `U_funnel.csv` 형식)
- commit `D1XS Q: D1 filters on the D1X labels (QV checks)` → push.

## 9. Phase P — 자격 행과 Add 집합 (D-31 (1), (2))

1. **자격 행(primary)** = split이 train이고, `labels_d1x_3ch_f.parquet`에 있고(Q-3–Q-7 통과, 토큰 있음), P-4를 통과한 축 앵커가 하나 이상인 행. **자격 행(swap)** = 같은 조건에서 split이 eval인 행.
2. 순서 σ_o(o = 1, 2, 3): `anchors_d1x.csv`의 752행 job_id를 정렬하고 `numpy.random.default_rng(20261216 + o).permutation`으로 섞는다. 출력 `results/sigma_order.csv`(o, rank, job_id).
3. 방향마다 n = 자격 행 수. Add_50,o = σ_o 순서로 본 자격 행의 앞 50개. **n > 100이면** Add_100,o = 앞 100개(Add_50,o를 포함). Add_최대 = 자격 행 전부(o와 무관하게 같은 집합, seed만 다름). n ≤ 100이면 λ = 100은 만들지 않고, n < 50이면 그 방향은 λ = 최대만 만든다. n < 20이면 STOP.
4. 평가 행 수도 함께 센다: primary = split eval이고 `labels_d1x_3ch_f`에 있으며 P-4를 통과한 축 앵커가 2개인 행(민감도: 1개 이상), 가산 비교 = 그중 `rxn_HH`도 있는 행. swap은 eval과 train을 바꾼 것.
5. 출력 `results/add_sets.csv`(direction, lam, o, job_id), `results/P_counts.csv`(쌍극자별 자격 행·평가 행 수) → commit `D1XS P: eligible rows and Add sets` → push.

## 10. Phase L — 주 분석 학습 (`surrogate/train_x.py`)

**데이터 폴더.** 앙상블(방향, λ, o)마다 `$SS/data/<방향>_lam<λ>_o<o>/`를 만든다.
- `reactions.csv` = `$PGS/pipeline/model/data/reactions.csv` 8,591행(바이트 그대로) + Add 행. Add 행은 rxn_id = meta_rxn_id, job_id = TX…, core = `<dipole>/<skeleton>`, fold = `cores.csv`에서 그 core의 fold, 라벨 10열은 `analysis/d1x/results/labels_d1x.json`에서 `make_tables.LABEL_SOURCE` 대응(d1←`d1_kcal`, d2←`d2_kcal`, elst←`elst_dft`, pauli←`pauli_dft`, oi←`oi_dft`, disp←`disp_dft`, ghost←`bsse_shift_kcal`, cpcm←`cpcm_dft`, cds←`cds_dft`, barrier←`barrier_kcal`)으로 넣는다. 다른 열은 넣지 않는다.
- `families.csv` = 기존 182계열(바이트 그대로) + Add 행 i마다 **두 구성원 계열** `x:<meta_rxn_id>:XH` = {i, rxn_XH(i)}, `x:<meta_rxn_id>:HY` = {i, rxn_HY(i)}. P-4를 통과한 앵커만 쓴다(D-31 (1)). 안쪽칸 행끼리는 같은 계열에 넣지 않는다.
- `cores.csv`, `global_features.csv`는 그대로 복사한다. `tokens.csv` = 기존 행 + Add 행(rxn_id, n_atoms, sha256; D1XG2 `T_manifest.csv` 값).
- 토큰 폴더 `$SS/tokens_all/` = `$PGTOK/*.npz`와 `$XG/fu2/tokens/*.npz`의 symlink. D1 토큰 8,617개의 sha256이 `$PGS/upstream_data/dataset/T_manifest.csv`와 같은지 한 번 확인한다(다르면 STOP).

**검사 L-1 (하나라도 어긋나면 STOP).**
- (a) Add 행의 3채널: `pairgnn.channels.to_channels`로 만든 값과 `analysis/d1x/results/labels_d1x_3ch.parquet` 값의 최대 \|차\| ≤ 1e-9
- (b) `Dataset(data_dir, $SS/tokens_all)`가 오류 없이 열린다(closure, 계열 = 반응, 토큰 원자 수)
- (c) 전체 짝 수 = 277,182 + (Add 행의 P-4 통과 축 앵커 수의 합)

**λ = 0 모델.** pairgnn-share 최종 모델 5개(`final_seed0–4.pt`, seed 20261019–20261023)를 클러스터에서 찾는다(예: `$PAIRGNN_SCRATCH/final`, 기본 `/gpfs/tmp_cpu2/yeseo1ee/pairgnn_v2/final`). 같은 폴더의 `final.json`이 `$PGS/pipeline/results/model_final/final.json`과 setting, seed, `target_scale`이 같아야 한다. 찾지 못하면 같은 함수·setting·seed로 `$PGS/pipeline/model/data`와 `$PGTOK`에서 다시 학습하고(약 1.5 GPU-h) 그 사실을 보고서에 적는다(STOP 아님).

**학습.**
- `pairgnn.training.train_final(Dataset(data_dir, $SS/tokens_all), setting, out_dir, seeds=[s])`를 seed마다 따로 부른다. setting은 `$PGS/pipeline/results/model_final/final.json`의 `setting`(4 × 128, 86 epoch)이다. 손실, 짝 추출, 표준화, 학습률은 바꾸지 않는다.
- seed s = 20261216 + 100·o + m(m = 0…4). 출력 `$SS/models/<방향>_lam<λ>_o<o>/seed<m>/final_seed0.pt`. 이미 `.pt`와 `.json`이 있으면 건너뛴다.
- 이 단계는 `primary`만: λ ∈ {50, 100(만들었으면), 최대} × o = 1, 2, 3. 최대 9앙상블, 45번 학습이다. 최종 모델은 RTX 3090에서 seed당 약 1,060 s였으므로 약 13 GPU-h다.
- 제출: 환경은 `$PGENV`(`$PGS/pipeline/model/jobs/run.slurm`과 같은 머리말의 새 job 파일 `surrogate/jobs/train_x.slurm`). GPU 파티션은 `sinfo -p gpu3,gpu4,gpu5 -o "%.9P %.6t %.10G %C"`로 고른다. `free_run`이 적으므로 한 job에 GPU를 여러 개 받아 seed를 동시에 돌리는 것을 먼저 고려한다.
- `train_final`의 antisymmetry 검사가 실패하면 STOP.
- 출력 `results/L_runs.csv`(direction, lam, o, m, seed, n_reactions, n_pairs, seconds, pt sha256, 데이터 폴더 파일 sha256) → commit `D1XS L: primary ensembles` → push.

## 11. Phase E — 주 분석 평가

1. 짝 파일: `evaluate_d1x.py pairs --labels results/labels_d1x_3ch_f.parquet --anchors results/anchors_d1x_p4.csv --out $SS/pairs_d1x.csv`.
2. 예측(GPU job): 앙상블마다 `$PGS/pipeline/model/scripts/predict.py --models '<앙상블 폴더>/seed*/final_seed0.pt' --tokens $SS/tokens_all --pairs $SS/pairs_d1x.csv --out $SS/pred/<이름>.csv`. λ = 0은 `--models '<λ = 0 폴더>/final_seed*.pt'`.
3. `$SS/runs_primary.csv`(analysis, lam, rep, pred): λ = 0은 `both`, rep 1. primary 앙상블은 `primary`, lam `50`/`100`/`max`, rep = o.
4. `evaluate_d1x.py evaluate --labels results/labels_d1x_3ch_f.parquet --anchors results/anchors_d1x_p4.csv --axis $PGS/pipeline/model/data/reactions.csv --runs $SS/runs_primary.csv --out results/primary`(기본 `--min-anchors 2 --B 10000 --seed 20261216`). 민감도: 같은 명령에 `--min-anchors 1 --out results/primary_min1`.
5. `results/primary/summary.json`, `per_reaction_AE.csv`와 min1의 같은 파일 sha256을 `results/E_sha256.txt`에 적는다.
6. 보고서 `results/REPORT_D1XS.md`(한국어, 표 위주):
   - 행 깔때기(350 → ok → Q 필터 → 자격·평가 행, 쌍극자별)와 보충 생략 표(D-33)
   - λ별 barrier·채널 MAE, λ = 0 대 가산 모델, λ = 최대 대 λ = 0(구간, 판정, σ_seed), Page 검정, conformal 반폭, 민감도
   - 새 짝이 전체 짝에서 차지하는 비율(균일 짝 추출이므로 한 epoch에서 안쪽칸 짝이 뽑히는 기대 비율과 같다)
   - 한계: 결측이 무작위가 아닐 가능성(쌍극자별 ok 비율), 쌍극자 치우침, 보충 생략
7. commit `D1XS E: primary analysis (summary sha256 in E_sha256.txt)` → push. **이 push 뒤에만** S를 시작한다.

## 12. Phase S — 보조 학습 (교차 평가용, D-31 (2))

- L과 같은 방법·seed 규칙으로 방향 `swap`(Add = 9절의 swap 자격 행)의 λ ∈ {50, 100(만들었으면), 최대} × o = 1, 2, 3을 학습한다. 약 13 GPU-h.
- 주 분석의 어떤 선택(설정, epoch, 앵커, 필터, 판정 규칙)도 바꾸지 않는다.
- `results/L_runs.csv`에 행을 더하고 commit `D1XS S: swap ensembles` → push.

## 13. Phase E2 — 교차 평가

1. swap 앙상블을 11-2와 같이 예측한다.
2. `$SS/runs_all.csv` = `runs_primary.csv` + swap 행(analysis `swap`). `evaluate_d1x.py evaluate`를 11-4와 같은 인자로 `--runs $SS/runs_all.csv --out results/crossfit`(+ `--min-anchors 1 --out results/crossfit_min1`)로 돌린다. crossfit은 두 방향에 모두 있는 λ만 합친다(스크립트 규칙).
3. **E2-1:** `results/crossfit/summary.json`의 `primary` 블록이 `results/primary/summary.json`의 `primary` 블록과 같다. 다르면 STOP.
4. `REPORT_D1XS.md`에 "교차 평가(보조)" 절을 더한다: swap과 crossfit의 같은 표, 그리고 주 분석 결론은 바뀌지 않는다는 문장. sha256을 `E_sha256.txt`에 더한다.
5. commit `D1XS E2: secondary cross-fitted analysis` → push. **여기서 멈춘다.**

## 14. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `sample.py check` 실패 (진행 중 행이 있으면 STOP이 아니라 보고 후 종료) |
| A | D-31 이상 번호가 이미 있음, 스크립트 sha256 불일치, `test_synthetic.py` 실패, A-1 실패 |
| G | G-1 실패, D1XG2 명령이 같은 방법을 유지할 수 없음 |
| C | D1X.md의 STOP |
| Q | QV-1, QV-3 실패(QV-2는 입력이 없을 때만 건너뜀), Q-7 원자 순서 불일치가 5행 초과 |
| P | 한 방향의 자격 행 < 20 |
| L | L-1 실패, D1 토큰 sha256 불일치, antisymmetry 실패 |
| E2 | E2-1 실패 |
| 언제든 | pairgnn 코드·설정·손실·짝 추출을 바꾸고 싶어짐; 필터를 3절과 다르게 하고 싶어짐; 분할을 다시 하게 됨; 주 분석의 eval 행을 primary 학습·튜닝·선택에 쓰게 됨; 등록 파일이나 D1 결과를 고쳐야 함; force push가 필요함; fast-forward 불가 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다.

## 15. DECISIONS.md에 덧붙일 줄

| # | 상황 | 결정 |
|---|---|---|
| D-31 | 사용자 결정(2026-12-16, 카드 "사전등록 주분석 + 교차 보조"; 라벨 값을 보기 전). 첫 제출로 ok가 목표 300에 못 미쳐 평가를 보강하려 한다. 9-3은 "평가용 행은 앞으로 학습·튜닝·모델 선택에 쓰지 않는다"이고, 9-4는 regio·입체 대응을 다음 지시서로 미뤘다. 실행 지시서 `docs/specs/D1XS.md`. | (1) **주 분석은 9-3 그대로다.** `split_d1x.csv`의 eval 행만 평가한다. 추가 라벨 수 λ ∈ {0, 50, 100, 최대}이고, Add는 train 행에서만 고른다. 순서 o = 1, 2, 3에 대해 σ_o = π 상한 752행의 job_id를 정렬해 `numpy.random.default_rng(20261216 + o).permutation`으로 섞은 순서다. 자격 행 = train, D-32 필터 통과, G2 토큰 있음, P-4를 통과한 축 앵커 ≥ 1. Add_λ,o = σ_o 순서로 본 자격 행의 앞 λ개(Add_50 ⊂ Add_100), Add_최대 = 자격 행 전부다. 자격 행이 100개 이하이면 λ = 100은 만들지 않는다. 앙상블 seed는 20261216 + 100·o + m(m = 0…4)이다. 설정·손실·짝 추출·표준화는 pairgnn-share 84e9ce4 최종 모델 그대로다(4 × 128, 86 epoch). λ = 0은 그 최종 모델 5개다. Add 행 i는 두 구성원 계열 {i, rxn_XH(i)}, {i, rxn_HY(i)}로만 들어간다(P-4를 통과한 앵커만; 안쪽칸 행끼리는 짝을 만들지 않음). 토큰은 D1XG2의 라벨 없는 경로(모델 토큰과 같은 경로, F-1 통과)로 만든 것이다. (2) **보조 분석(교차 평가).** eval 행에서 같은 규칙으로 Add를 뽑아 학습한 앙상블로 train 행을 평가하고, 두 방향을 합쳐 "교차 평가(보조)"로 따로 보고한다. 보조 앙상블은 주 분석 결과(`summary.json`)를 sha256과 함께 commit·push한 뒤에만 학습한다. 주 분석의 어떤 선택도 보조 결과로 바꾸지 않는다. 9-3 문장의 예외는 이 보조 분석 하나뿐이다. (3) **앵커 규칙(9-4가 미룬 대응).** 안쪽칸 행 i = (X, Y)의 앵커는 같은 core의 D1 셀 (X, H), (H, Y), (H, H) 반응 중, 생성물이 i의 생성물에서 Y(또는 X, 둘 다)를 H로 바꾼 것과 같고 남은 입체중심이 모두 같은 반응이다. RDKit `HasSubstructMatch(useChirality=True)`를 쓰고 거울상을 허용한다(D1·D1X 모두 거울상을 한 행으로 접음). 후보가 여럿이면 i와 regio 번호가 같은 하나를 쓴다(그런 후보가 정확히 하나일 때). 모델 데이터(pairgnn-share `reactions.csv`, 8,591)의 반응만 앵커가 된다. 코드 `surrogate/anchor_map.py`, 결과는 reactot로 돌린 `surrogate/results/anchors_d1x.csv`(π 상한 752행, 라벨을 읽지 않음). (4) **평가 대상.** 주: P-4를 통과한 축 앵커가 2개이고 D-32 필터를 통과한 eval 행. 민감도: 축 앵커 1개 이상(`--min-anchors 1`). 가산 모델 비교: 그중 HH 앵커도 있는 행. (5) **판정.** 1차 지표는 barrier, 반응 단위 짝 비교다. 개선 ⟺ core cluster bootstrap 95 % 상한 < 0 그리고 \|ΔMAE\| ≥ 2σ_seed. σ_seed = max(0.022, λ = 최대 세 앙상블 MAE의 SD × √2). 채널은 Holm(3개), λ 추세는 Page 검정, 90 % split-conformal 반폭을 보고한다. 코드 `surrogate/evaluate_d1x.py`(가짜 데이터 시험 `surrogate/test_synthetic.py` 통과). |
| D-32 | 사용자 지시(2026-12-17 15:27 KST, 라벨 값을 보기 전): "현재 라벨도 기존 라벨과 같은 똑같은 필터를 씌워야 함". D1 라벨은 9,266(cr2) → 9,252(G2R X: 플래그) → 8,617(사용 가능: G2·X182·토큰) → 8,594(GNN3R2 B: P-4 11, singleton 6, no_family 6) → 8,591(형성 결합 QC: T02735, T06458, T06611)로 걸러졌다. | D1X ok 행에 `docs/specs/D1XS.md` 3절 Q-1–Q-10을 D1 코드로 적용한다: 라벨 게이트(D1X C-2), 기준 구조 통일(Phase R), `flag_short_forming`·`flag_regio_ambiguous` 제외, 위생(d1, d2 ≥ −0.5, d2 ≤ 50)·기준 초과분(> 20 kcal/mol) 제외(D1에서는 STOP 조건, 해당 0행), G2 사용 가능 판정, closure ≤ 0.1 kcal/mol, 형성 결합 QC(라벨 TS > 3.0 Å이고 입력 TS < 2.5 Å이면 제외), 짝 (i, 축 앵커)의 P-4(`v2 == mismatch`인 짝 버림), P-4를 통과한 앵커가 없으면 제외, 앵커 후보 중복은 앵커 없음. D1에서 거르지 않은 `flag_async`, `flag_small_extra_imag`, 형제 중복은 거르지 않는다. 9-3 분할은 필터 전 ok 행으로 정해진 것을 그대로 쓰고 다시 나누지 않는다. 필터 코드는 먼저 D1에서 같은 결과(9,252행, QC 제외 3행, P-4 50짝)를 내야 쓴다. |
| D-33 | 사용자 결정(2026-12-17 15:33 KST, 카드 "보충 생략, 바로 학습"; 라벨 값을 보기 전). 첫 제출 350행이 끝났고, 5-3절대로라면 ok_d < t_d인 쌍극자에 보충을 내야 한다. | 보충(Phase T)을 하지 않는다. 표본은 첫 제출 350행뿐이고 순서는 M → R → C → W다. 쌍극자별 ok_d, t_d, 부족분, 5-3 규칙이었다면 냈을 k_d는 `surrogate/results/T_skipped.csv`와 아래 표에 남긴다. 나중에 보충을 하면 같은 π_d 순서의 다음 행부터, 같은 9-3 규칙으로 이어 붙이고 새 결정 행으로 적는다. 값: `<쌍극자> ok_d / t_d (부족분, k_d)`를 쌍극자 다섯 개에 대해 쉼표로 이어 적는다. |

## 16. 스크립트 (글자 그대로 쓴다)

| 파일 | sha256 |
|---|---|
| `analysis/d1x/surrogate/anchor_map.py` | `bdbfb88a3596d53da5ce02e49e0edcaefdfcddf727863d4ed723568c2e213fcb` |
| `analysis/d1x/surrogate/evaluate_d1x.py` | `c37c50e75b7d30f01978c2c8e4d355be99998923e4056ccdca519a99d3f5dbd2` |
| `analysis/d1x/surrogate/test_synthetic.py` | `3d02df064d7a6e7be9e02e75caa4bf618b1fed8f9920e527dbddf6620b111f92` |

각 코드 블록에서 여는 줄(```python)과 닫는 줄(```)을 뺀 내용이 파일 전체다. 파일은 줄바꿈 하나로 끝난다.


### `analysis/d1x/surrogate/anchor_map.py`

```python
#!/usr/bin/env python3
"""anchor_map.py - same-stereo axis anchors (XH, HY, HH) for the D1X interior rows.

    python anchor_map.py --manifest interior_manifest.csv.gz --plan S_plan.json \
        --d1 X_targets.csv --dataset reactions.csv --out anchors_d1x.csv

Rows: per dipole the first cap_d rows of the pre-registered order pi_d (PREREG_D1X 1: interior rows of the dipole in
job_id order, numpy.random.default_rng([seed, d_index]).permutation). The first n_d of them are the first submission.

Rule. Interior row i = (X, Y) of a core. Its anchors are D1 reactions of the cells (X, H), (H, Y) and (H, H) of the same
core whose product is the interior product with Y (resp. X, both) replaced by H and every remaining stereocentre kept:
  - candidate j matches i if the interior product contains j's product as a substructure with chirality
    (RDKit HasSubstructMatch(useChirality=True)); the mirror image of j's product is allowed, because D1 and D1X rows
    are mirror-folded (enumerate_interior.py: key = min(SMILES, mirror SMILES));
  - one match: that is the anchor ("unique");
  - several matches: keep the candidate with i's regio index if exactly one has it ("regio tie-break"), else "ambiguous";
  - no match although the cell has D1 rows: "no stereo match"; cell absent: "no D1 row";
  - only D1 reactions of the model dataset count (pairgnn-share pipeline/model/data/reactions.csv), otherwise
    "not in dataset" (the label exists but the reaction has no training row / token in the model data).
No D1X label is read. The map depends only on structures and the pre-registered order, so it can be fixed (sha256)
before any label value is looked at.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")
DIPOLE_INDEX = {"nitrile oxide": 0, "azide": 1, "azomethine ylide": 2, "nitrone": 3, "carbonyl ylide": 4}
TS_ID = re.compile(r"^(?P<cell>.+)_(?P<r>r\d)(?:_(?P<face>exo|endo))?_(?P<s>s\d+)$")
ANCHORS = ("XH", "HY", "HH")


def mirror(m: Chem.Mol) -> Chem.Mol:
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return m


def preregistered_rows(manifest: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """Rows 1..cap_d of pi_d for every dipole, with order_rank and first_submit."""
    seed, keep = int(plan["seed"]), []
    for d, di in DIPOLE_INDEX.items():
        ids = sorted(manifest.loc[manifest.dipole == d, "job_id"])
        perm = np.random.default_rng([seed, di]).permutation(len(ids))
        for k, p in enumerate(perm[: int(plan["cap_d"][d])]):
            keep.append((ids[p], k + 1, k < int(plan["n_d"][d])))
    order = pd.DataFrame(keep, columns=["job_id", "order_rank", "first_submit"])
    return manifest.merge(order, on="job_id")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="analysis/d1x/results/interior_manifest.csv.gz")
    ap.add_argument("--plan", type=Path, required=True, help="analysis/d1x/results/S_plan.json (seed, n_d, cap_d)")
    ap.add_argument("--d1", type=Path, required=True, help="D1 cr2 X_targets.csv (job_id, rxn_id, ts_id, product_smiles)")
    ap.add_argument("--dataset", type=Path, required=True, help="pairgnn-share pipeline/model/data/reactions.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    plan = json.loads(a.plan.read_text())
    manifest = pd.read_csv(a.manifest, low_memory=False)
    rows = preregistered_rows(manifest, plan)
    d1 = pd.read_csv(a.d1)
    d1["cell"] = [TS_ID.match(t)["cell"] for t in d1.ts_id]
    d1["r"] = [TS_ID.match(t)["r"] for t in d1.ts_id]
    d1["in_dataset"] = d1.rxn_id.isin(set(pd.read_csv(a.dataset, usecols=["rxn_id"]).rxn_id))
    by_cell = {c: g for c, g in d1.groupby("cell")}
    mols: dict[str, Chem.Mol] = {}

    def mol(s: str) -> Chem.Mol:
        if s not in mols:
            mols[s] = Chem.MolFromSmiles(s)
        return mols[s]

    def anchor(target: str, cell: str, regio: str):
        g = by_cell.get(cell)
        if g is None:
            return "no D1 row", None
        g = g[g.in_dataset]
        if not len(g):
            return "not in dataset", None
        t = mol(target)
        hits = [(int(rid), r) for rid, r, ps in zip(g.rxn_id, g.r, g.product_smiles)
                if t.HasSubstructMatch(mol(ps), useChirality=True)
                or t.HasSubstructMatch(mirror(mol(ps)), useChirality=True)]
        if len(hits) == 1:
            return "unique", hits[0][0]
        if not hits:
            return "no stereo match", None
        same = [rid for rid, r in hits if r == regio]
        return ("regio tie-break", same[0]) if len(same) == 1 else ("ambiguous", None)

    out = []
    for r in rows.itertuples():
        regio = TS_ID.match(r.ts_id)["r"]
        rec = dict(job_id=r.job_id, meta_rxn_id=int(r.meta_rxn_id), dipole=r.dipole, core=f"{r.dipole}/{r.skeleton}",
                   order_rank=int(r.order_rank), first_submit=bool(r.first_submit), ts_id=r.ts_id)
        for v in ANCHORS:
            status, rid = anchor(r.product_smiles, getattr(r, f"d1_cell_{v}"), regio)
            rec[f"status_{v}"], rec[f"rxn_{v}"] = status, rid
        out.append(rec)
    res = pd.DataFrame(out).sort_values(["dipole", "order_rank"])
    for v in ANCHORS:
        res[f"rxn_{v}"] = res[f"rxn_{v}"].astype("Int64")
    usable = res[[f"rxn_{v}" for v in ANCHORS]].notna()
    res["n_axis_anchors"] = usable[["rxn_XH", "rxn_HY"]].sum(axis=1)
    res["additive_ok"] = usable.all(axis=1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    note = (f"# anchor_map.py, rdkit {rdBase.rdkitVersion}; rule in the script docstring; no D1X label read; "
            f"inputs sha256: manifest {hashlib.sha256(a.manifest.read_bytes()).hexdigest()[:16]}, "
            f"d1 {hashlib.sha256(a.d1.read_bytes()).hexdigest()[:16]}, "
            f"dataset {hashlib.sha256(a.dataset.read_bytes()).hexdigest()[:16]}\n")
    a.out.write_text(note + res.to_csv(index=False))
    first = res[res.first_submit]
    summary = first.groupby("dipole").agg(rows=("job_id", "size"), two_anchors=("n_axis_anchors", lambda s: int((s == 2).sum())),
                                          one_or_more=("n_axis_anchors", lambda s: int((s >= 1).sum())),
                                          additive_ok=("additive_ok", "sum"))
    print(summary.to_string())
    print("first submit:", summary.sum().to_dict(), "| all", len(res), "rows:",
          dict(two_anchors=int((res.n_axis_anchors == 2).sum()), one_or_more=int((res.n_axis_anchors >= 1).sum()),
               additive_ok=int(res.additive_ok.sum())))
    print("sha256", hashlib.sha256(a.out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
```


### `analysis/d1x/surrogate/evaluate_d1x.py`

```python
#!/usr/bin/env python3
"""evaluate_d1x.py - fixed-anchor surrogate evaluation on the D1X interior labels.

  python evaluate_d1x.py pairs    --labels labels_d1x_3ch.parquet --anchors anchors_d1x.csv --out pairs_d1x.csv
  python evaluate_d1x.py evaluate --labels labels_d1x_3ch.parquet --anchors anchors_d1x.csv \
                                  --axis reactions.csv --runs runs.csv --out DIR

pairs: one row per (interior reaction i, axis anchor j), j in {XH, HY} from anchor_map.py, for predict.py
       (pair_id, i_rxn = meta_rxn_id of i, j_rxn = rxn_id of j, anchor). The same file serves every model.

evaluate: runs.csv lists the predict.py outputs, one per trained ensemble, with the columns
    analysis  primary | swap | both   (which test half the ensemble may be scored on; lam 0 is trained on the axis
                                        only, so it is "both")
    lam       0, 50, 100, ..., or max (number of interior labels added to training)
    rep       repeat (ordering) number; at lam = max every repeat has the same training data, so their spread is
              pure seed noise
    pred      path of the predict.py csv (pair_id, i_rxn, j_rxn, strain, inter, solv, barrier, ...)
  Test rows: primary = split "eval" (pre-registered, PREREG_D1X 2); swap = split "train" scored by ensembles trained
  on the eval half (secondary cross-fitted analysis); crossfit = both, each row scored once by ensembles that never
  saw it. The primary analysis never reads a swap ensemble.

Surrogate value (doc S8, fixed anchors): e^_i = mean_j (e_j + y^_ij), j over the axis anchors of i; barrier = sum of
the three channels. Additive (doc S9): e^add_i = e_XH + e_HY - e_HH. AE = |prediction - DFT label|, per reaction,
averaged over repeats. Every comparison is paired by reaction; intervals and p values come from a core-cluster
bootstrap (resample cores with replacement, statistic = mean over the rows of the drawn cores; p = 2 min(P*(d <= 0),
P*(d >= 0)) by inverting the percentile interval). Channels are Holm-adjusted (three tests). Trend over lam: Page's L
test with reactions as blocks (scipy.stats.page_trend_test). Improvement (doc S11): bootstrap upper bound < 0 and
|dMAE| >= 2 sigma_seed, sigma_seed = the larger of --sigma-seed and the
repeat-based estimate. Split-conformal half-width: AE_(ceil((n + 1)(1 - alpha))).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import page_trend_test

CHANNELS = ("strain", "inter", "solv")
TARGETS = CHANNELS + ("barrier",)
CHANNEL_TERMS = {"strain": ("d1", "d2"), "inter": ("elst", "pauli", "oi", "disp", "ghost"), "solv": ("cpcm", "cds")}
AXIS_ANCHORS = ("XH", "HY")


# ------------------------------------------------------------------ inputs
def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, comment="#")


def read_anchors(path: Path) -> pd.DataFrame:
    a = pd.read_csv(path, comment="#")
    for v in ("XH", "HY", "HH"):
        a[f"rxn_{v}"] = a[f"rxn_{v}"].astype("Int64")
    return a.set_index("job_id")


def axis_channels(path: Path) -> pd.DataFrame:
    """rxn_id -> strain, inter, solv, barrier of the D1 axis reactions (pairgnn-share reactions.csv)."""
    t = pd.read_csv(path).set_index("rxn_id")
    for c, terms in CHANNEL_TERMS.items():
        t[c] = t[list(terms)].sum(axis=1)
    return t[list(TARGETS)]


def lam_key(v) -> float:
    return math.inf if str(v) == "max" else float(v)


# ------------------------------------------------------------------ statistics
def cluster_boot(d: np.ndarray, cores: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """Means of d over B core-cluster bootstrap draws."""
    codes, inv = np.unique(cores, return_inverse=True)
    s, n = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    idx = rng.integers(0, len(codes), size=(B, len(codes)))
    return s[idx].sum(axis=1) / n[idx].sum(axis=1)


def paired(d: np.ndarray, cores: np.ndarray, B: int, seed: int, alpha: float) -> dict:
    boot = cluster_boot(d, cores, B, np.random.default_rng(seed))
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return dict(n=int(len(d)), n_cores=int(len(np.unique(cores))), dMAE=float(d.mean()), ci_lo=float(lo),
                ci_hi=float(hi), p=float(max(p, 1.0 / B)))


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for k, key in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - k) * ps[key]))
        out[key] = run
    return out


def conformal(ae: np.ndarray, alpha: float) -> float:
    k = math.ceil((len(ae) + 1) * (1 - alpha))
    return float(np.sort(ae)[k - 1]) if k <= len(ae) else math.inf


# ------------------------------------------------------------------ pairs
def cmd_pairs(a) -> int:
    lab, anc = read_table(a.labels), read_anchors(a.anchors)
    rows = []
    for job, mid in zip(lab.job_id, lab.meta_rxn_id):
        if job not in anc.index:
            raise SystemExit(f"{job} is not in the anchor map")
        for v in AXIS_ANCHORS:
            j = anc.at[job, f"rxn_{v}"]
            if pd.notna(j):
                rows.append(dict(i_rxn=int(mid), j_rxn=int(j), anchor=v, job_id=job))
    p = pd.DataFrame(rows)
    p.insert(0, "pair_id", np.arange(1, len(p) + 1))
    p.to_csv(a.out, index=False)
    print(f"{len(p)} pairs for {p.job_id.nunique()} of {len(lab)} labelled interior reactions -> {a.out}")
    return 0


# ------------------------------------------------------------------ evaluate
def surrogate_errors(lab: pd.DataFrame, anc: pd.DataFrame, axis: pd.DataFrame, pred: pd.DataFrame,
                     min_anchors: int) -> pd.DataFrame:
    """Per test reaction: AE of the fixed-anchor surrogate for each target (NaN if fewer anchors than min_anchors)."""
    yhat = {}
    for i, j, *vals in pred[["i_rxn", "j_rxn", *CHANNELS]].itertuples(index=False):
        yhat[(int(i), int(j))] = np.array(vals, float)
        yhat.setdefault((int(j), int(i)), -np.array(vals, float))
    out = []
    for r in lab.itertuples():
        est = []
        for v in AXIS_ANCHORS:
            j = anc.at[r.job_id, f"rxn_{v}"]
            if pd.notna(j) and (int(r.meta_rxn_id), int(j)) in yhat:
                est.append(axis.loc[int(j), list(CHANNELS)].to_numpy(float) + yhat[(int(r.meta_rxn_id), int(j))])
        rec = dict(job_id=r.job_id, n_anchors=len(est))
        e = np.mean(est, axis=0) if len(est) >= min_anchors and est else None
        for k, c in enumerate(CHANNELS):
            rec[c] = abs(e[k] - getattr(r, c)) if e is not None else np.nan
        rec["barrier"] = abs(e.sum() - r.barrier) if e is not None else np.nan
        out.append(rec)
    return pd.DataFrame(out).set_index("job_id")


def additive_errors(lab: pd.DataFrame, anc: pd.DataFrame, axis: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in lab.itertuples():
        js = [anc.at[r.job_id, f"rxn_{v}"] for v in ("XH", "HY", "HH")]
        rec = dict(job_id=r.job_id)
        if all(pd.notna(j) for j in js):
            e = axis.loc[int(js[0])] + axis.loc[int(js[1])] - axis.loc[int(js[2])]
            for c in CHANNELS:
                rec[c] = abs(e[c] - getattr(r, c))
            rec["barrier"] = abs(sum(e[c] for c in CHANNELS) - r.barrier)
        out.append(rec)
    return pd.DataFrame(out).set_index("job_id").reindex(columns=list(TARGETS))


def analyse(name: str, ae: dict, add: pd.DataFrame, cores: pd.Series, a) -> dict:
    """ae: {lam: {rep: DataFrame[job_id x targets]}} for one set of test rows."""
    lams = sorted(ae, key=lam_key)
    if not lams or str(lams[0]) != "0":
        raise SystemExit(f"{name}: lam 0 is missing")
    mean_ae = {lam: sum(ae[lam].values()) / len(ae[lam]) for lam in lams}
    rows = mean_ae[lams[0]].dropna().index
    for lam in lams[1:]:
        rows = rows.intersection(mean_ae[lam].dropna().index)
    core = cores.loc[rows].to_numpy()
    res = dict(analysis=name, n_rows=int(len(rows)), n_cores=int(len(np.unique(core))), lams=[str(x) for x in lams],
               MAE={str(lam): {t: float(mean_ae[lam].loc[rows, t].mean()) for t in TARGETS} for lam in lams})
    # sigma_seed from the repeats at the largest lam (identical training data, so only seeds differ)
    top = lams[-1]
    reps = [ae[top][r].loc[rows, "barrier"].mean() for r in sorted(ae[top])]
    res["sigma_seed"] = dict(given=a.sigma_seed, from_repeats=float(np.std(reps, ddof=1) * math.sqrt(2)) if len(reps) >= 2 else None,
                             n_repeats=len(reps))
    est = res["sigma_seed"]["from_repeats"]
    sig = max(a.sigma_seed, est) if est is not None else a.sigma_seed   # the larger one: the size rule stays conservative
    # (1) lam 0 surrogate vs additive, rows where the additive model exists
    radd = rows.intersection(add.dropna().index)
    t1 = {t: paired((mean_ae[lams[0]].loc[radd, t] - add.loc[radd, t]).to_numpy(), cores.loc[radd].to_numpy(),
                    a.B, a.seed, a.alpha) for t in TARGETS}
    for t in TARGETS:
        t1[t]["MAE_surrogate"] = float(mean_ae[lams[0]].loc[radd, t].mean())
        t1[t]["MAE_additive"] = float(add.loc[radd, t].mean())
    adj = holm({c: t1[c]["p"] for c in CHANNELS})
    for c in CHANNELS:
        t1[c]["p_holm"] = adj[c]
    res["lam0_vs_additive"] = t1
    # (2) every lam > 0 vs lam 0; the decision uses the largest lam
    res["vs_lam0"] = {}
    for lam in lams[1:]:
        cmp_ = {t: paired((mean_ae[lam].loc[rows, t] - mean_ae[lams[0]].loc[rows, t]).to_numpy(), core, a.B, a.seed, a.alpha)
                for t in TARGETS}
        adj = holm({c: cmp_[c]["p"] for c in CHANNELS})
        for c in CHANNELS:
            cmp_[c]["p_holm"] = adj[c]
        res["vs_lam0"][str(lam)] = cmp_
    if len(lams) > 1:
        b = res["vs_lam0"][str(top)]["barrier"]
        res["decision"] = dict(lam=str(top), sigma_seed_used=sig, ci_upper_below_0=b["ci_hi"] < 0,
                               size_at_least_2_sigma_seed=abs(b["dMAE"]) >= 2 * sig,
                               improved=bool(b["ci_hi"] < 0 and abs(b["dMAE"]) >= 2 * sig))
    # (3) Page trend: columns in the order of increasing expected AE (largest lam first)
    if len(lams) >= 3:
        data = np.column_stack([mean_ae[lam].loc[rows, "barrier"].to_numpy() for lam in reversed(lams)])
        pt = page_trend_test(data)
        res["page_trend_barrier"] = dict(L=float(pt.statistic), p=float(pt.pvalue), method=pt.method,
                                         columns=[str(x) for x in reversed(lams)])
    # (4) split-conformal half-width of the barrier
    res["conformal_halfwidth_barrier"] = {str(lam): conformal(mean_ae[lam].loc[rows, "barrier"].to_numpy(), a.conf_alpha)
                                          for lam in (lams[0], top)}
    return res


def cmd_evaluate(a) -> int:
    lab, anc, axis = read_table(a.labels), read_anchors(a.anchors), axis_channels(a.axis)
    runs = pd.read_csv(a.runs)
    runs["lam"] = runs["lam"].astype(str)
    cores = lab.set_index("job_id")["core"]
    add = additive_errors(lab, anc, axis)
    halves = {"primary": lab[lab.split == "eval"], "swap": lab[lab.split == "train"]}
    per = {h: {} for h in halves}
    for r in runs.itertuples():
        pred = pd.read_csv(r.pred)
        for h, sub in halves.items():
            if r.analysis in (h, "both"):
                per[h].setdefault(r.lam, {})[int(r.rep)] = surrogate_errors(sub, anc, axis, pred, a.min_anchors)
    out = {"settings": dict(B=a.B, seed=a.seed, alpha=a.alpha, conformal_alpha=a.conf_alpha, min_anchors=a.min_anchors,
                            sigma_seed_given=a.sigma_seed),
           "n_labels": int(len(lab)), "n_eval": int(len(halves["primary"])), "n_train": int(len(halves["swap"]))}
    out["primary"] = analyse("primary", per["primary"], add, cores, a)
    if any(lam != "0" for lam in per["swap"]):
        out["swap"] = analyse("swap", per["swap"], add, cores, a)
        both = {}
        for lam in set(per["primary"]) & set(per["swap"]):          # the same lam labels in both directions
            reps = sorted(set(per["primary"][lam]) & set(per["swap"][lam]))
            both[lam] = {k: pd.concat([per["primary"][lam][k], per["swap"][lam][k]]) for k in reps}
        out["crossfit"] = analyse("crossfit", both, add, cores, a)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    rowtab = []
    for h in per:
        for lam, reps in per[h].items():
            m = sum(reps.values()) / len(reps)
            m = m.assign(half=h, lam=lam).reset_index()
            rowtab.append(m)
    pd.concat(rowtab).merge(add.add_prefix("additive_"), left_on="job_id", right_index=True, how="left") \
        .to_csv(a.out / "per_reaction_AE.csv", index=False)
    print(json.dumps({k: out[k] for k in ("n_labels", "n_eval", "n_train")}))
    for name in ("primary", "swap", "crossfit"):
        if name in out:
            r = out[name]
            line = f"{name}: rows {r['n_rows']}, cores {r['n_cores']}, barrier MAE " + \
                   ", ".join(f"lam {k} {v['barrier']:.3f}" for k, v in r["MAE"].items())
            print(line)
            t = r["lam0_vs_additive"]["barrier"]
            print(f"  lam0 - additive (n {t['n']}): {t['dMAE']:+.3f} [{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}] p {t['p']:.4f}")
            if "decision" in r:
                d = r["vs_lam0"][r["decision"]["lam"]]["barrier"]
                print(f"  lam {r['decision']['lam']} - lam 0: {d['dMAE']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] "
                      f"improved={r['decision']['improved']} (sigma_seed {r['decision']['sigma_seed_used']:.3f})")
            if "page_trend_barrier" in r:
                print(f"  Page L {r['page_trend_barrier']['L']:.0f} p {r['page_trend_barrier']['p']:.4g}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--anchors", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--labels", type=Path, required=True, help="labels_d1x_3ch.parquet (job_id, meta_rxn_id, core, channels, split)")
    e.add_argument("--anchors", type=Path, required=True, help="anchors_d1x.csv from anchor_map.py")
    e.add_argument("--axis", type=Path, required=True, help="pairgnn-share pipeline/model/data/reactions.csv")
    e.add_argument("--runs", type=Path, required=True, help="csv: analysis, lam, rep, pred")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--B", type=int, default=10000)
    e.add_argument("--seed", type=int, default=20261216)
    e.add_argument("--alpha", type=float, default=0.05)
    e.add_argument("--conf-alpha", type=float, default=0.10)
    e.add_argument("--min-anchors", type=int, default=2, help="2 = both axis anchors (primary); 1 = sensitivity run")
    e.add_argument("--sigma-seed", type=float, default=0.022, help="used when fewer than 2 repeats exist at the largest lam")
    a = ap.parse_args()
    return cmd_pairs(a) if a.cmd == "pairs" else cmd_evaluate(a)


if __name__ == "__main__":
    sys.exit(main())
```


### `analysis/d1x/surrogate/test_synthetic.py`

```python
#!/usr/bin/env python3
"""test_synthetic.py - checks evaluate_d1x.py on made-up data whose answer is known.

    python test_synthetic.py WORKDIR

Truth: e_XY = e_X0 + e_0Y - e_00 + NA (NA ~ N(0, 0.8) per channel). Pair predictions y^_ij = (e_i - e_j) + noise with
noise SD 0.9 (lam 0), 0.8 (50), 0.7 (100), 0.6 (max), so the surrogate must beat the additive model, every lam must
beat lam 0, and Page's test must find the trend. Exits 1 if any of these fails.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/d1x_synth")
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
n_jobs, n_cores = 240, 20
labels9 = ["d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds"]

axis, anc, lab = [], [], []
rid = 1000000
for k in range(n_jobs):
    core = f"dip/{k % n_cores}"
    e = {}
    for v in ("XH", "HY", "HH"):
        rid += 1
        ch = rng.normal([12, -8, 3], [3, 3, 1])
        e[v] = ch
        row = dict(rxn_id=rid, **{c: 0.0 for c in labels9})
        row.update(d1=ch[0], elst=ch[1], cpcm=ch[2], barrier=ch.sum())
        axis.append(row)
        e[v + "_id"] = rid
    truth = e["XH"] + e["HY"] - e["HH"] + rng.normal(0, 0.8, 3)
    job = f"TX{k:06d}"
    anc.append(dict(job_id=job, meta_rxn_id=3000000 + k, dipole="dip", core=core, order_rank=k + 1, first_submit=True,
                    ts_id="x", status_XH="unique", rxn_XH=e["XH_id"], status_HY="unique", rxn_HY=e["HY_id"],
                    status_HH="unique", rxn_HH=e["HH_id"], n_axis_anchors=2, additive_ok=True))
    lab.append(dict(job_id=job, meta_rxn_id=3000000 + k, core=core, strain=truth[0], inter=truth[1], solv=truth[2],
                    barrier=truth.sum(), split="eval" if k % 2 == 0 else "train",
                    _XH=e["XH"], _HY=e["HY"]))
pd.DataFrame(axis).to_csv(work / "reactions.csv", index=False)
pd.DataFrame(anc).to_csv(work / "anchors.csv", index=False)
L = pd.DataFrame(lab)
L.drop(columns=["_XH", "_HY"]).to_parquet(work / "labels.parquet", index=False)

subprocess.run([sys.executable, str(here / "evaluate_d1x.py"), "pairs", "--labels", str(work / "labels.parquet"),
                "--anchors", str(work / "anchors.csv"), "--out", str(work / "pairs.csv")], check=True)
pairs = pd.read_csv(work / "pairs.csv")
assert len(pairs) == 2 * n_jobs, len(pairs)

truth = L.set_index("meta_rxn_id")
axis_ch = pd.DataFrame(axis).set_index("rxn_id")
noise = {"0": 0.9, "50": 0.8, "100": 0.7, "max": 0.6}
runs = []
for lam, sd in noise.items():
    for analysis in (["both"] if lam == "0" else ["primary", "swap"]):
        for rep in (1, 2, 3):
            p = pairs.copy()
            ei = truth.loc[p.i_rxn, ["strain", "inter", "solv"]].to_numpy()
            ej = axis_ch.loc[p.j_rxn, ["d1", "elst", "cpcm"]].to_numpy()
            y = ei - ej + rng.normal(0, sd, ei.shape)
            p["strain"], p["inter"], p["solv"] = y.T
            p["barrier"] = y.sum(1)
            f = work / f"pred_{analysis}_{lam}_{rep}.csv"
            p.to_csv(f, index=False)
            runs.append(dict(analysis=analysis, lam=lam, rep=rep, pred=str(f)))
pd.DataFrame(runs).to_csv(work / "runs.csv", index=False)
subprocess.run([sys.executable, str(here / "evaluate_d1x.py"), "evaluate", "--labels", str(work / "labels.parquet"),
                "--anchors", str(work / "anchors.csv"), "--axis", str(work / "reactions.csv"), "--runs", str(work / "runs.csv"),
                "--out", str(work / "out"), "--B", "4000"], check=True)
s = json.loads((work / "out" / "summary.json").read_text())
ok = True
for name in ("primary", "crossfit"):
    r = s[name]
    checks = {
        "rows": r["n_rows"] == (120 if name == "primary" else 240),
        "lam0 beats additive": r["lam0_vs_additive"]["barrier"]["ci_hi"] < 0,
        "max beats lam0": r["decision"]["improved"],
        "Page trend": r["page_trend_barrier"]["p"] < 0.05,
        "MAE falls with lam": r["MAE"]["0"]["barrier"] > r["MAE"]["50"]["barrier"] > r["MAE"]["100"]["barrier"] > r["MAE"]["max"]["barrier"],
    }
    print(name, checks)
    ok &= all(checks.values())
print("ALL PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
```
