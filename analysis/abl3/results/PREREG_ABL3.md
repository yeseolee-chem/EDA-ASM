# ABL3 사전 등록 (Phase G)

- 지시서: `docs/specs/ABL3.md` · 작성 2026-12-01 05:33:10 · 학습(R0 · B0 · arm 11개) 제출 전에 commit한다.
- `train_unit.py`는 이 파일과 `prereg_abl3.json`이 HEAD에 commit되어 있고, json에 적힌 sha256이 현재 파일과 같을 때만 돈다(`prereg.gate`). 사전 등록 뒤 코드를 고치면 다시 등록하고 `DECISIONS.md`에 적는다.

## 1. 사용자 결정 (0-1), arm (0-2), 하지 않는 것 (0-5)

1. 기준 반응을 두지 않는다: 같은 계열 안의 모든 반응이 서로 짝이 되어 학습한다(반응 8,594개 모두).
2. 출력은 3개(strain, inter, solv); barrier = 세 출력의 합. 네 번째 출력과 L_id는 없다.
3. loss는 B안: 세 채널의 L1 + 합(= barrier)의 L1.
4. 이 모델(B0)을 기준으로 ablation을 모두 한다.

| 묶음 | arm | B0에서 바꾸는 것 하나 |
|---|---|---|
| 기준 | B0 | — (계열 안 모든 짝 + 3출력 + B안 loss + GNN3 구조) |
| 기준 | B0S | seed만 +1000 |
| S | G | 원자 정보를 뺌: 전역 특성 182개만 |
| S | A0G | message passing 층 0개 |
| S | A | 전역 특성 182개를 뺌 |
| H | NOFLIP | 학습 때 짝 순서를 뒤집지 않음 |
| H | PLAIN | 반대칭 식을 뺌(뒤집기 없음) |
| H | PLAINFLIP | 반대칭 식을 뺌 + 순서 뒤집기 |
| H | DIFF | 반응별 점수의 차로 짝을 냄(뒤집기 없음) |
| P | REF | 학습 짝 = 기준 짝(H·Ph·anchor)만 |
| Y | Y4 | 출력 4개 + L_id (예전 방식) |
| Y | Y3 | loss에서 합(barrier) 항을 뺌(A안) |

참고 행: GNN3R2(기준 짝 + 4출력)의 CV 예측을 표에 함께 싣는다(재학습 없음).

| 하지 않는 것 | 이유 |
|---|---|
| 새 DFT · xTB 계산 | 필요 없다 |
| 두 가지 이상을 함께 바꾼 arm | 한 번에 하나만 바꾼다 |
| grid · 최적화 규칙 변경 | GNN3R2와 같게 둔다(gnn3/gnn3/constants.py); G · A0G만 폭 2칸 |
| 골격(core) 전체를 한 묶음으로 하는 짝 | 계열 안에서만 만든다 |
| core 분할 변경 | GNN3R2 5-fold 그대로 |
| ESPB baseline 다시 학습 | 범위 밖 |
| IMP3 코드 · 결과 수정, 이전 결과 삭제 | IMP3는 사전 등록된 실험 |

## 2. 학습 규칙 (3), 모델 (4), pool (5)

- GNN3R2와 같게: g2r 토큰(29) + 전역 특성 182, core 5-fold `T1__f<k>.json`(어느 반응이 학습 · 검증 · test인지 읽는 데만), AdamW lr 1e-3 · wd 1e-4 · cosine T_max 300 · dropout 0.1 · batch 64, grid L ∈ {4, 6} × W ∈ {64, 128}(G · A0G는 W 2칸), inner 검증 early stopping(patience 30, 동률은 앞 칸, 발산 칸은 IMP3 DEC-18), 최종 seed 5개 best_epoch 학습 · 예측 = 평균, 특징 표준화 = 그 fit의 학습 반응.
- B0: 학습 짝 = 그 fit의 학습 반응으로 만든 계열 안 모든 짝(pool); epoch마다 학습 반응 수만큼 뽑음(5-3); 타깃 4열 = strain, inter, solv, 합; 타깃 scale = pool 열별 std(ddof 0, 평균 빼지 않음); 출력 3개 + `SumBarrier`; loss = `identity_penalty_loss`(벌점 0); 검증 = V_fam(inner 검증 반응의 계열 안 모든 짝), 지표 = 4열 표준화 MAE 평균; 순서 뒤집기 있음.
- `ab_training.py` = `analysis/imp3/im_training.py` 사본 + U-1 … U-9:

  - U-1: `train_one_fit(..., loss_fn=identity_penalty_loss)`
  - U-2: `train_one_fit(..., swap=True)`; False면 `rng.permutation` · `rng.random`을 같은 순서로 부르되 뽑은 값을 쓰지 않는다
  - U-3: `run_unit(..., require_antisymmetry=True)`; False면 M-1 값만 기록(PLAIN, PLAINFLIP)
  - U-4: 모델을 만든 직후 `set_target_scale`이 있으면 `model.set_target_scale(target_scale)`
  - U-5: `pair_pool` / `pool_builder`: 5-3 epoch 규칙(`rng.choice(m, size=min(N, m), replace=False)` → `permutation` → `random`), 타깃 scale = pool 열별 std(ddof 0)
  - U-6: `validation_pool`(V_fam), `test_pool`(fam_test 모든 짝)
  - U-7: `predict_pairs_fast`: 반응 256개씩 `encode_reactions`, 짝마다 `pair_output`
  - U-8: `check_no_leak_pool`: 특징 통계 · 타깃 scale 재계산 일치, 검증 · test 반응 ∉ 학습 반응, pool 반응 ⊆ 학습 반응
  - U-9: `CODE_VERSION = "abl3-2"`; `UnitSettings`에 swap, head, outputs, loss, pairs, pool_sha256, tune_seed, seeds; `CODE_FILES = (ab_training.py, ab_models.py)`

- 모델(`ab_models.py`): 인코더 = `gnn3.model.GNNPairModel`; r = [원자 합 ‖ attention pool ‖ Linear(182 → W)] (3W); 머리 h = make_mlp(6W, 2W, n_out, dropout, 2); f(a, b) = ½[h(r_a, r_b) − h(r_b, r_a)]. `SumBarrier`: 4열 = Σ_c o_c s_c / s_4 (Y4 제외 모든 arm). G: r = Linear(182 → W)만, 머리 make_mlp(2W, 2W, 3). A0G: 층 0개. A: n_global 0 (2W). PLAIN/PLAINFLIP: f = h(r_a, r_b). DIFF: f = g(r_a) − g(r_b), g = make_mlp(3W, 2W, 3). Y4: GNNPairModel(n_outputs 4), SumBarrier 없음.
- loss: Y3 = 세 채널 L1; Y4 = identity_penalty_loss(λ 0.1 벌점 살아 있음); 그 밖 = identity_penalty_loss(벌점 0). early stopping 지표는 모든 arm에서 4열 표준화 MAE 평균.

| arm | 안쪽 | SumBarrier | grid | swap | 반대칭 검사 | loss | 학습 짝 | seed 오프셋 |
|---|---|---|---|---|---|---|---|---|
| B0 | gnn | True | 4칸 | True | required | l1_4 | pool | +0 |
| B0S | gnn | True | 4칸 | True | required | l1_4 | pool | +1000 |
| G | global | True | 2칸 | True | required | l1_4 | pool | +0 |
| A0G | a0g | True | 2칸 | True | required | l1_4 | pool | +0 |
| A | atoms | True | 4칸 | True | required | l1_4 | pool | +0 |
| NOFLIP | gnn | True | 4칸 | False | required | l1_4 | pool | +0 |
| PLAIN | plain | True | 4칸 | False | record | l1_4 | pool | +0 |
| PLAINFLIP | plain | True | 4칸 | True | record | l1_4 | pool | +0 |
| DIFF | diff | True | 4칸 | False | required | l1_4 | pool | +0 |
| REF | gnn | True | 4칸 | True | required | l1_4 | ref | +0 |
| Y4 | gnn4 | False | 4칸 | True | required | id4 | pool | +0 |
| Y3 | gnn | True | 4칸 | True | required | l1_3 | pool | +0 |

- REF: 매 epoch 그 fit의 기준 짝을 `iterate_training_batches`로 한 번; 타깃 scale은 기준 짝(GNN3R2 방식); 검증(V_fam) · test 예측은 다른 arm과 같다.
- pool(5-2): 계열 키 (dipole, skeleton, series, cfg, orient, face, c3); 계열마다 집합 안 반응을 rxn_id 오름차순으로 모든 (a, b), a < b; 계열 합쳐 중복 제거; 타깃 = P_reactions 값(a) − 값(b). fit의 pool = 두 반응이 모두 그 fit의 학습 반응인 행; V_fam = 모두 inner 검증 반응인 행.
- P 통과값: 계열 182개(기대 182), 전체 짝 277,374(기대 277,374), 두 계열에 드는 반응 33개; P-2 fold별 (학습 pool, test pool) {'0': (225283, 52091), '1': (215965, 61409), '2': (228770, 48604), '3': (229154, 48220), '4': (212243, 65131)} (기대값 일치 True); P-3 ref 짝 {'0': 1682, '1': 1705, '2': 1414, '3': 1344, '4': 2030}; P-4 max abs 차 2.1e-14; P-5 걸친 행 0.

## 3. R0 · 자체 검사 · 학습 gate (7)

- R0 `CTRL__f4`: R0-1 칸 6×64 · best_epoch 18, R0-2 max abs Δyhat ≤ 1e-6 (아니면 R0-3 MAE 차 ≤ 0.005, 실패 → 전체 중단).
- C-1 … C-8 (CPU float64, 학습 전): 반대칭 1e-9(PLAIN 제외), DIFF 이행성 1e-9, SumBarrier 합 1e-9 + scale 전 forward 오류, G/A/A0G 불변, swap=False 순서 동일 · 뒤집힘 없음, PLAIN 비반대칭 ≥ 1e-6, predict_pairs_fast = forward 1e-9, pool scale = 따로 계산한 std 1e-12.
- A-1 누출(U-8; REF는 원래 `check_no_leak` + 반응 수준 검사) · NaN 없음 · 최종 pool = fam_train 전체 · test pool 반응 = fold test 반응; A-2 M-1(test pool 200짝, 필수 arm); A-3 SumBarrier arm |barrier − Σ| ≤ 1e-4; A-4 행 수 = test pool × 4. 실패 → 그 arm 중단(B0는 전체 중단).

## 4. Phase X 측정 (8)

- X-1 반대칭 위반: test pool 모든 짝 |f(a,b) + f(b,a)|, test 반응마다 |f(a,a)|: 평균 · p95 · 최대(kcal/mol). PLAIN · PLAINFLIP 외 arm은 ≤ 1e-4.
- X-2 이행성 위반: 같은 계열 test 반응 x < y < z, v = |f(x,z) − f(x,y) − f(y,z)|, fold마다 무작위 20,000조(seed 20261130 + k; 모자라면 전부): 평균 · p95. DIFF는 ≤ 1e-4.
- 측정값은 unit이 저장한 최종 5개 네트워크 평균의 예측(yhat, yhat_rev = f(b,a), self_mean = f(a,a))으로 계산한다(DECISIONS).

## 5. 주 비교와 판정 (9-2), 해석 표 (9-3)

- 집합 P_main(H 기준 짝 6,978개, core 44개), 위치 all, 타깃 4개. d = MAE(arm) − MAE(B0), `gnn3.metrics.bootstrap_mae_difference`(core bootstrap 2000번, seed 20261019) 95 % CI와 양측 p. 상대 차 r = d / MAE(B0), CI는 같은 재추출의 (MAE_arm* − MAE_B0*) / MAE_B0*. Holm = arm마다 타깃 4개.
- 타깃 판정: d > 0 ∧ Holm p < 0.05 → "B0가 낫다"; d < 0 ∧ Holm p < 0.05 → "arm이 낫다"; 그 밖 → "차이 없음".
- arm 판정: 타깃 4개 모두 r의 95 % 상한 ≤ +5 % → "동등"; 그 밖 → "B0가 필요".
- 흔들림: B0S의 r 95 % 구간이 어느 타깃에서든 ±5 %를 벗어나면 보고서 맨 앞에 적고 arm 판정에 "판정 보류"를 함께 표시.
- E-0: GNN3R2 CV 예측을 같은 코드로 다시 채점한 표 = `analysis/gnn3r2/results/eval/metrics.csv` (≤ 1e-12). C-1 짝 집합 · fold = GNN3R2(8,175), C-2 y = channel_truth(1e-9), C-3 NaN 없음.

| arm 판정 | 결론 문장 |
|---|---|
| G 동등 | 원자 수준 입력과 GNN 없이 전역 특성 182개로 충분하다 |
| G A0G B0가 필요 / 동등 | 원자 정보는 필요하지만 message passing은 필요 없다 |
| A0G B0가 필요 | message passing이 필요하다 |
| A 동등 | 전역 특성 182개 없이 원자 입력만으로 충분하다 |
| NOFLIP 동등 | 순서 뒤집기는 뺄 수 있다 |
| PLAIN B0가 필요 | 반대칭을 지키는 구조가 필요하다 |
| PLAIN PLAINFLIP B0가 필요 / 동등 | 반대칭은 구조 대신 뒤집기로도 얻을 수 있다 |
| DIFF 동등 | 점수 차 머리로 바꿀 수 있다 |
| REF 동등 | 기준 짝만으로 학습한 것과 모든 짝으로 학습한 것이 같다. 모든 짝은 단순화의 이유로만 택한다 |
| REF arm이 낫다 | 모든 짝 학습이 H 대비 정확도를 떨어뜨린다. 그 크기를 적는다 |
| Y4 동등 | 3출력으로 바꿔도 손해가 없다 |
| Y3 동등 | loss의 합(barrier) 항도 뺄 수 있다(A안) |
| Y3 B0가 필요 | loss에 합(barrier) 항이 필요하다(B안 유지) |

- 보조(설명용): T_fam(C_fam 모든 짝, core bootstrap, 큰 계열이 짝 수로 더 무겁게 들어감), test_all, P_main para, 위치 p/m/o/direct, series R1/R2, anchor 짝; 0 예측 MAE와 개선율; 수축 기울기; r · 부호 정확도; para top-1/top-3; GNN3R2 행(판정 없음); X-1 · X-2; 계산 비용.

## 6. 등록 파일 sha256

| 파일 | sha256 |
|---|---|
| `analysis/abl3/ab_common.py` | `6133b393a9b320197353e8f3e1de3f2a92aae7232fa89fc150de46933e3d172c` |
| `analysis/abl3/ab_models.py` | `04a8d2e621b2163689c147667ed060c11d91d53cca26ccee7dc0bfd85f7235a6` |
| `analysis/abl3/ab_training.py` | `6b227faeb926b1aa94574bde5ac6a6cd975311cd8befdfdce641e0122434dfd2` |
| `analysis/abl3/train_unit.py` | `ba39039848150e8a424087437609f1dadb43034ad11e82ef4ba0bd2ea158988a` |
| `analysis/abl3/consistency.py` | `ed7c559497a7178e62db59b0e787a05a7606ca85ca4ecf4e42a997e92d6a0c7d` |
| `analysis/abl3/collect.py` | `acafe6bec2e8c53b9bcff6d75ed4f75e7c192287d35fd2792cc95f01c7e09101` |
| `analysis/abl3/compare.py` | `07cfe39e5a3198fec251699e3b7a32d440862b3a9dc9d6cee1e43f16ad7326bb` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f0.parquet` | `f8eaa5e645ecf01f3268a4a248f2a7d39c95f5d601f49ace4917fe53c6c0d103` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f0.parquet` | `4f1cddfc6e3739a4da5f581bf840a1b4e43a7ec8c096ee7bd0babb8f19a0d419` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f1.parquet` | `0b89273c970edd1ce88ac7b5571c608bc90c5dd6547689c6d0ba1704fa2bafae` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f1.parquet` | `dcc726b504cbdc2c5ca452b0aba8378fa1ba9f263e59f025996f214ccaa23e22` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f2.parquet` | `1a767dbd31e5f5b28fdf29a7bcc01d8861b614246ce0d378f171bd2f1a7fc398` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f2.parquet` | `151d6ab1b773775b425b7bba448eae1814379234f8969faca893e386ccef12c9` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f3.parquet` | `006c8a29f5cbe6c882f55a85608e5214cfa0bc020966a778c511439204be8bc8` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f3.parquet` | `43361e18eb8382c767b18be2c2c0f28135feba8c443c6110c300f8bf18f0128f` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f4.parquet` | `75a5bc9311ba478060711e0df0e9e90a90344afe4b6fb0dc9efa4068a7fdb79f` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f4.parquet` | `dbdfdede385730bfffa4c01d1acea59b432795ebac9de3fdd314dbdba9b8c91b` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/families.parquet` | `57f4316cb3f048789e7d616d31ec5d5ae805adb414db03f5ca7ecabb56051939` |
| `analysis/abl3/results/P_pools.json` | `c14d2edb058365fded41cd8b07fc1e744b739e1ad1b7943fec09b9b0c002b338` |

## 7. 복사 기록 (2-1)

| 원본 | 사본 | 원본 sha256 | 사본 sha256 | 바뀐 줄 |
|---|---|---|---|---|
| `analysis/imp3/im_training.py` | `analysis/abl3/ab_training.py` | `45931f0f78d3…` | `6b227faeb926…` | 547 |
| `analysis/imp3/im_common.py` | `analysis/abl3/ab_common.py` | `66986663574f…` | `6133b393a9b3…` | 187 |
| `analysis/imp3/train_unit.py` | `analysis/abl3/train_unit.py` | `bd62441d61fe…` | `ba3903984815…` | 685 |
| `analysis/imp3/prep.py` | `analysis/abl3/prep.py` | `1f7747dc62f3…` | `4acfeeaba6c5…` | 293 |
| `analysis/imp3/prereg.py` | `analysis/abl3/prereg.py` | `af25bca0d321…` | `ccd5b49f1208…` | 248 |
| `analysis/imp3/s0_start.py` | `analysis/abl3/s0_start.py` | `90ee9997d5bd…` | `d118f87ee5da…` | 79 |
| `analysis/imp3/collect.py` | `analysis/abl3/collect.py` | `8e48e683a124…` | `acafe6bec2e8…` | 140 |
| `analysis/imp3/compare.py` | `analysis/abl3/compare.py` | `7b0fa33a8154…` | `07cfe39e5a31…` | 299 |
| `analysis/imp3/figures.py` | `analysis/abl3/figures.py` | `e7950f481228…` | `32c6136ce386…` | 255 |
| `analysis/imp3/report.py` | `analysis/abl3/report.py` | `db7f7d1d9101…` | `f54a2a863b3a…` | 405 |
| `analysis/imp3/fake_units.py` | `analysis/abl3/fake_units.py` | `3f3d506d3c6c…` | `cc62368e21fd…` | 83 |
| `analysis/imp3/jobs/run.slurm` | `analysis/abl3/jobs/run.slurm` | `20b9b9bf1e4c…` | `4c3b247c7683…` | 22 |
| `analysis/imp3/jobs/py.slurm` | `analysis/abl3/jobs/py.slurm` | `6f95cfd0947c…` | `706c5a4c503f…` | 10 |
| `analysis/imp3/jobs/env.sh` | `analysis/abl3/jobs/env.sh` | `f9a615d215c4…` | `4a56df817837…` | 13 |
| `analysis/imp3/jobs/s0.slurm` | `analysis/abl3/jobs/s0.slurm` | `a92497ef34e5…` | `fe97b3f03b5f…` | 18 |

diff 전체: `results/COPY_DIFF.patch`. 결정 · 편차: `results/DECISIONS.md`.
