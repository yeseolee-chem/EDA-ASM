# pairgnn — 같은 계열 두 반응의 채널별 장벽 차이를 예측하는 pair GNN

발표 자료 *Research Progress* (2026-12-04)의 모델 코드입니다. 같은 계열 Φ 안의 두 반응 i, j에 대해

    y_ij = e_i − e_j ∈ R³   (strain, inter, solv; kcal/mol),    ŷ^bar_ij = Σ_c ŷ_ij,c

를 예측합니다. 모듈과 이름을 발표의 Part 1(입력) → Part 2(모델) → Part 3(타깃 + 학습) 순서와 기호에 맞추었습니다.
데이터는 D1 쌍극자 고리화 반응 8,594개, 계열 182개, 짝 277,374개입니다. Ablation(Part 5)은 이 폴더에 없습니다
(`analysis/abl3/`).

## 폴더

```
pairgnn/
  pairgnn/
    constants.py     발표 기호 이름으로 적은 상수 (원자 29칸, 전역 182칸, grid, lr, batch, seed, …)
    channels.py      ε_i (DFT 9항) → e_i (3채널): 행렬 M                                     slide 20
    data.py          토큰 파일 → X_i, T_i, D_i, g_i / 계열·core·fold / 짝 P / 표준화 N      slides 7, 10–15, 22
    model.py         Init_θ, MP_θ^(ℓ), Read_θ, Π_θ, R                                        slides 16–19
    training.py      손실 L, fit 한 번, fold 하나의 CV, 최종 네트워크                        slides 21–22
  scripts/
    build_tables.py  data/ 의 표를 이전 실험 파일에서 만든다 (한 번 실행, 재현용)
    train_cv.py      fold k의 CV: grid 탐색 → seed 5개 → test 짝 예측
    train_final.py   반응 8,594개 전체로 최종 네트워크 5개
    evaluate.py      CV 예측의 MAE, r, core bootstrap 95 % 구간
    predict.py       저장한 네트워크로 새 짝 예측
  tests/test_pairgnn.py   CPU 단위 테스트 (반대칭, 손실, 짝 구성, fold 분할, 표준화)
  jobs/run.slurm          env_d1fu2로 스크립트 실행 (GPU/CPU)
  jobs/check.slurm        컴파일 + 표 재생성 확인 + 테스트 + 작은 학습
  data/                   반응·계열·core·짝 표 (아래)
```

## 데이터 (`data/`)

| 파일 | 내용 |
|---|---|
| `reactions.csv` | 반응 8,594개: `rxn_id`, `job_id`, `core`(쌍극자/골격), `fold`(0–4, −1 = test에 들어가지 않는 core), ε_i 9항 `d1 d2 elst pauli oi disp ghost cpcm cds`, `barrier`(ΔE‡). kcal/mol, B3LYP-D3(BJ)/def2-TZVP SMD(water) |
| `families.csv` | 계열 Φ 182개의 구성원 (`family`, `rxn_id`). 계열 키 = 쌍극자/골격/series/cfg/orient/face/c3. R1 = R2 = H인 반응은 R1 계열과 R2 계열 양쪽에 들어간다(33개) |
| `cores.csv` | core 50개: `fold`, 반응 수, `val_f0 … val_f4`(fold k를 학습할 때 inner 검증 core인지) |
| `reference_pairs.csv` | 이전 데이터셋의 기준 짝(H·Ph·anchor) 8,344개와 `in_P_main`. 평가 부분집합에만 쓴다. 학습에는 쓰지 않는다 |
| `tokens.csv` | 토큰 파일 8,594개의 원자 수와 sha256 |
| `global_features.csv` | 전역 특징 182개의 이름 (E73, B1–B6 순서) |

토큰 파일 `<rxn_id>.npz`(기본 위치 `/gpfs/tmp_cpu2/yeseo1ee/g2r/lf/fu2_lf/tokens`, 환경 변수 `PAIRGNN_TOKENS`)는
xTB 계산의 결과물이다: `Z`, `bin`(β_u 6개), `num`(ζ_u 14개), `pos`(R‡), `edges`·`etype`(공유 1 / 형성 2), `glob`(g_i
182개). 이 파일을 만드는 파이프라인(autodE TS 탐색, 원자·전역 특징)은 `analysis/deploy/`에 있다.

## 발표 ↔ 코드

### Part 1 입력 (slides 10–15)

| 발표 | 코드 |
|---|---|
| S_i → C_i (autodE 1.4.5 + GFN2-xTB), C_i → U_i (원자·전역 특징) | 이 패키지 밖. 결과가 토큰 파일 |
| a_u = [onehot_9(Z_u) ‖ β_u ‖ ζ_u] ∈ R²⁹ | `Reactions.onehot / flags / numeric`; 칸 순서 `constants.ELEMENTS / FLAG_COLUMNS / NUMERIC_COLUMNS` |
| t_uv (결합 없음 / 공유 / 형성) | `Reactions.edge_types` (0 / 1 / 2) |
| d_uv = √(‖R_u − R_v‖² + 10⁻¹²) | `model.distances` |
| g_i ∈ R¹⁸² | `Reactions.globals` |
| N: z-score (ζ 14칸은 학습 반응의 원자, g 182칸은 학습 반응) | `data.Scaler.fit`, `Scaler.tensors` → X_i, x^g_i |

### Part 2 모델 (slides 16–19)

| 발표 | 코드 |
|---|---|
| h_u^(0) = SiLU(W_0 x_u + c_0) | `PairGNN.init` |
| φ(d): RBF 32개, 0–4 Å, γ = Δ_d⁻² | `model.radial_basis` |
| ξ_uv = W_t t_uv + MLP_e(φ(d_uv)) | `MessagePassing.bond_type`, `.bond_distance` |
| m_u = Σ_{v 결합} [W_o Dropout(SiLU(W_h h_v + c_h + W_e ξ_uv)) + c_o] | `MessagePassing.w_h`, `.w_e`, `.w_o` |
| h_u^(ℓ+1) = LN(h_u + MLP_u([h_u ‖ m_u])) | `MessagePassing.update`, `.norm` |
| α_u (AttentionPool), r_i = [Σ h ‖ Σ α h ‖ W_g x^g + c_g] ∈ R^{3W} | `PairGNN.attention`, `.global_linear`, `PairGNN.encode` |
| Ψ_θ: 6W → 2W → 2W → 3 (SiLU, dropout 0.1) | `PairGNN.head` |
| z_ij = ½ [Ψ(r_i ‖ r_j) − Ψ(r_j ‖ r_i)] | `PairGNN.pair` |
| ŷ_ij = s ⊙ z_ij, ŷ^bar = Σ_c ŷ_c | `model.scale_to_kcal`; 많은 짝의 예측은 `model.predict` (반응 벡터는 반응마다 한 번만 계산) |

### Part 3 타깃 + 학습 (slides 20–22)

| 발표 | 코드 |
|---|---|
| ε_i ∈ R⁹ → e_i = M ε_i | `channels.channel_matrix`, `channels.to_channels` (`data.read_reactions`가 적용) |
| P = {(i, j) : i < j, Φ(i) = Φ(j)} | `data.within_family_pairs`, `Dataset.pairs` |
| y_ij = e_i − e_j, y^bar_ij = ΔE‡_i − ΔE‡_j | `data.pair_targets` |
| s_c, s_bar = 학습 짝 P_tr의 표준편차 | `Scaler.fit` (`target_scale`) |
| L = 1/(4\|B\|) Σ [Σ_c \|ŷ_c − y_c\|/s_c + \|ŷ^bar − y^bar\|/s_bar] | `training.loss_fn` |
| AdamW lr 10⁻³, weight decay 10⁻⁴, batch 64, dropout 0.1, patience 30 | `constants`, `training.fit` |
| core 단위 5-fold, grid L × W ∈ {4, 6} × {64, 128}, seed 20261019 + {0, …, 4}, 예측 = 5개 평균 | `training.run_fold`, `scripts/train_cv.py` |


## 실행 (모두 sbatch, 저장소 루트에서)

```bash
# 코드 점검: 컴파일, data/ 표 재생성 확인, 단위 테스트, 작은 학습 (CPU, 몇 분)
sbatch -p cpu1,cpu2 pairgnn/jobs/check.slurm
# CV: fold 하나에 GPU 한 장, 2–4 시간 (RTX 3090 기준). 48 h에 걸리면 같은 명령을 다시 내면 이어서 한다
sbatch -p gpu1 --gres=gpu:1 --array=0-4 -J pg_cv pairgnn/jobs/run.slurm pairgnn/scripts/train_cv.py --array
# 점수 (CPU)
sbatch -p cpu1,cpu2 -J pg_eval pairgnn/jobs/run.slurm pairgnn/scripts/evaluate.py
# 최종 네트워크 5개 (GPU)
sbatch -p gpu1 --gres=gpu:1 -J pg_final pairgnn/jobs/run.slurm pairgnn/scripts/train_final.py
# 새 짝 예측 (pairs.csv: pair_id, i_rxn, j_rxn; 두 반응 모두 토큰 파일이 있어야 한다)
sbatch -p cpu1,cpu2 -J pg_pred pairgnn/jobs/run.slurm pairgnn/scripts/predict.py \
    --models '/gpfs/tmp_cpu2/yeseo1ee/pairgnn/final/final_seed*.pt' --pairs pairs.csv --out predictions.csv
```

출력은 `$PAIRGNN_SCRATCH`(기본 `/gpfs/tmp_cpu2/yeseo1ee/pairgnn`)의 `cv/`, `final/`에 쓴다. fold k의 CV는
`fold<k>.json`(고른 칸과 epoch, 튜닝 곡선), `fold<k>.parquet`(test 짝 예측: `i_rxn, j_rxn, core, fold, y_*, yhat_*, sd_*`),
`fold<k>_seed<m>.pt`(네트워크 5개)를 남긴다. 환경은 `env_d1fu2`(python 3.11, torch 2.2.1 + CUDA 11.8).

## 결과 (발표의 수치: `analysis/abl3`의 B0 unit, core 5-fold CV, kcal/mol)

| 집합 | n | strain | inter | solv | barrier |
|---|---|---|---|---|---|
| 계열 안 모든 test 짝 (MAE [95 % CI]) | 275,455 | 0.954 [0.851, 1.053] | 0.862 [0.767, 0.960] | 0.701 [0.615, 0.785] | 0.921 [0.809, 1.029] |
| 같은 집합, 0 예측의 MAE | 275,455 | 2.057 | 1.484 | 1.080 | 1.960 |
| 기준 짝 (H·Ph·anchor) | 8,175 | 0.854 | 0.638 | 0.495 | 0.784 |
| P_main (H 기준 짝) | 6,978 | 0.838 | 0.642 | 0.505 | 0.757 |

fold별로 고른 칸과 epoch: f0 6×64 (63), f1 6×64 (165), f2 6×64 (77), f3 4×128 (84), f4 6×128 (96). 같은 표를
`scripts/evaluate.py`가 이 코드의 CV 출력에서 만든다.

## 이전 코드와의 관계

- `gnn3/`: 이전 모델(GNN3R2: 기준 짝으로 학습, 출력 4개 + 항등 벌점)의 패키지. `analysis/gnn3r2`, `imp3`, `abl3`,
  `espb`, `espf`가 import하므로 그대로 둔다.
- `analysis/abl3/`: B0와 ablation arm 11개의 코드·결과. 이 패키지는 그 B0에서 순서 뒤집기만 뺀 것이다.
  `data/`의 표는 `scripts/build_tables.py`가 `analysis/gnn3r2`, `analysis/espb`, `analysis/g2r`의 결과 파일에서 만들고,
  fold별 짝 집합이 abl3의 pool 표와 같음을 확인했다.
