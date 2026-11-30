# IMP3 사전 등록 (Phase G)

- 지시서: `docs/specs/IMP3.md` · 작성 2026-11-30 19:34:00 · 학습(R0·AP·EQ·LC) 제출 전에 commit한다.
- `train_unit.py`는 이 파일과 `prereg_imp3.json`이 HEAD에 commit되어 있고, json에 적힌 sha256이 현재 파일과 같을 때만 돈다(`prereg.gate`). 사전 등록 뒤 코드를 고치면 다시 등록하고 `DECISIONS.md`에 적는다(지시서 5).

## 1. arm 정의 (0-1)와 하지 않는 것 (0-4)

| arm | 바꾸는 것 하나 | 그대로 두는 것 |
|---|---|---|
| AP | 학습 짝: 기준 짝(H·Ph·anchor 기준)에 더해, 같은 계열 안에서 만들 수 있는 모든 짝을 학습에 넣는다 | 모델, 입력, 분할, 검증 짝, test 짝, 표준화 |
| EQ | 모델의 원자 층: 거리만 쓰는 층을 방향(벡터)까지 쓰는 층으로 바꾼다 | 학습 짝, 입력, 분할, 읽어내기, 머리, 학습 규칙 |
| LC | 학습 core 수: 25 / 50 / 75 %로 줄여 학습 곡선을 그린다 (100 % = GNN3R2) | 모델, 입력, test 짝 |

| 하지 않는 것 | 이유 |
|---|---|
| 새 DFT·xTB 계산 | 0-3절 |
| AP와 EQ를 합친 모델 | 한 번에 하나만 바꾼다 |
| grid·학습 규칙 변경 | GNN3R2와 같게 둔다 (gnn3/gnn3/constants.py) |
| GNN3R2 재학습 | CV 예측을 기준으로 그대로 쓴다; R0에서 fold 4 하나만 재현 검사 |
| 이전 결과 삭제 | 대체하는 이전 판이 없다 |

## 2. 학습 규칙 (3), AP epoch 규칙 (6-2), EQ 층 (7-2), LC 분할 (4-2)

- 공통: `gnn3/gnn3/constants.py` 값 그대로 — 타깃 strain·inter·solv·barrier; loss = 표준화 L1 + 0.1 × |barrier − (strain + inter + solv)| / s_barrier; AdamW lr 1e-3, wd 1e-4, cosine T_max 300, dropout 0.1, batch 64; 순서 뒤집기 p = 0.5; grid L ∈ {4, 6} × W ∈ {64, 128}, inner_val early stopping(patience 30), 검증 지표 = 4개 표준화 MAE 평균, 동률은 grid 앞 칸; 최종 = 고른 칸을 train 전체로 best_epoch만큼 seed 20261019…20261023, 예측 = 5개 평균; 표준화 = 학습 반응·학습 기준 짝 (`Standardizer.from_training_pairs`); M-1 반대칭 ≤ 1e-4 kcal/mol(test 짝 200), 누출 검사.
- 학습 코드 = `gnn3/gnn3/training.py`의 사본 `im_training.py`(3-3 T-1 … T-7만 다름). R0: `CTRL__f4`가 GNN3R2 fold 4를 재현해야 한다(R0-1 칸·epoch, R0-2 yhat ≤ 1e-6, 아니면 R0-3 MAE 차 ≤ 0.005).
- **AP**: 추가 짝 표 = fold k train 기준 짝을 (fam, b_rxn)으로 묶어 p < q마다 (a_p, a_q), 타깃 = 타깃(p) − 타깃(q). epoch마다 `pick = rng.choice(m, size=n, replace=False)` → 기준 짝 n개 + 추가 짝 n개 → `order = rng.permutation(2n)`, `swap = rng.random(2n) < 0.5` → batch 64. 표준화·검증·test는 기준 짝 그대로(AP-3 std_sha256, AP-4 sy = GNN3R2). inner fit의 추가 짝 = p·q가 모두 inner_train에 있는 행. m < n이면 size = m.
- **EQ**: `eq_model.py`. 상태 (s_i ∈ ℝ^W, v_i ∈ ℝ^{W×3}), v⁰ = 0, s⁰ = SiLU(Linear(29 → W)). 결합 그래프(edge type 1·2)만, e_ij = Embedding(3, W)[type] + MLP(RBF32(d_ij)). 메시지 x_ij = φ(s_j) ⊙ ω(e_ij) → (x^s, x^vv, x^vs); Δs_i = Σ_j x^s_ij, Δv_i = Σ_j [x^vv_ij ⊙ v_j + x^vs_ij ⊙ u_ij]. 갱신 n_i = ‖V v_i‖, (a^vv, a^sv, a^ss) = MLP([s_i ‖ n_i]) (Dropout 0.1), Δv_i = a^vv ⊙ U v_i, Δs_i = a^sv ⟨U v_i, V v_i⟩ + a^ss, s ← LayerNorm(s + Δs). 읽어내기·머리·반대칭 식은 GNN3 그대로. gate EQ-1 (회전·반사·이동 불변 ≤ 1e-6 kcal/mol, fit마다 test 짝 200), EQ-2 (말단 원자 30° 회전: EQ r 변화 ≥ 1e-6, GNN3 ≤ 1e-6), EQ-3 std_sha256 = GNN3R2, EQ-4 M-1·누출·NaN.
- **LC**: `results/lc_splits/` (sha256은 아래 표). C_k = fold k의 학습 core(이름순), `np.random.default_rng(20261130 + 100 k + r).permutation`, n_f = floor(f |C_k| + 0.5), f ∈ {0.25, 0.5, 0.75}, r ∈ {0, 1, 2}; train = 그 core들의 기준 짝, test = T1 test, inner = GroupKFold(4, core) 첫 split. 100 % 점 = GNN3R2 CV 예측.
- P 통과값: P-2 묶음 332개, fold별 추가 짝 {'0': 144271, '1': 139262, '2': 146548, '3': 147643, '4': 133955} (기대값 일치 True); P-3 max |차| 1.9e-14; P-5 학습 core 수 {'0': 42, '1': 42, '2': 40, '3': 43, '4': 39}; Phase P에서 중단된 arm: 없음.

## 3. 주 비교와 판정 (9-2)

- 집합 P_main(기준 짝 6978개, core 44개), 위치 all, 타깃 4개. d = MAE(arm) − MAE(GNN3). `gnn3.metrics.bootstrap_mae_difference(err_arm, err_GNN3, core)`, core bootstrap 2000번, seed 20261019, 95 % CI와 양측 p. **Holm 범위 = arm마다 타깃 4개.**
- 타깃 판정: d < 0 ∧ Holm p < 0.05 → 개선; d > 0 ∧ Holm p < 0.05 → 악화; 그 밖 → 차이 없음.
- arm 판정: barrier가 개선이고 strain·inter·solv에 악화가 없으면 채택 후보, 그 밖은 채택 안 함.
- 보조(설명용, Holm은 묶음 안 타깃 4개): test_all(all, para), P_main para, 위치 p/m/o/direct, series R1/R2, anchor 짝; 0 예측 MAE와 개선율 1 − MAE / MAE(0); 수축 기울기(P_main, 타깃 4개); r, 부호 정확도, para top-1/top-3; `E_metrics.csv`, `E_rank.csv`, `E_breakdown.csv`; 계산 비용(unit별 wall, epoch당 초, 가중치 수).
- E-0: GNN3R2 CV 예측을 같은 코드로 다시 채점한 표 = `analysis/gnn3r2/results/eval/metrics.csv` (≤ 1e-12).

## 4. LC 판정 (9-3)

- 점: 25 / 50 / 75 / 100 %. x = 학습 core 수의 fold 평균(및 학습 짝 수), y = P_main MAE(타깃 4개); 25–75 %는 반복 3개의 평균·최소·최대. log MAE = α − β log(core 수)를 네 평균점에 최소제곱으로 맞춰 β, R².
- 반복 r마다 d75_r = MAE(LC75_r) − MAE(GNN3), core bootstrap 95 % CI(2000, seed 20261019).
- 판정(barrier): 반복 3개 중 2개 이상에서 d75_r > 0이고 CI가 0을 포함하지 않으면 "아직 내려가는 중", 그 밖 "평평". 나머지 타깃은 같은 표로 보고. core 2배 외삽값은 참고값(외삽이며 측정값이 아님).

## 5. 등록 파일 sha256

| 파일 | sha256 |
|---|---|
| `analysis/imp3/im_common.py` | `66986663574f209dfd7ee57f362c931a25a68e554783728b0ef403f180889530` |
| `analysis/imp3/im_training.py` | `90cb4401ae958a2cec27adba5c40766336f6527c0ba2dedadb5eb77c4c09e4e5` |
| `analysis/imp3/eq_model.py` | `d7e5128e11fc141659aa2a57d708cb3cbec539e66626ac77a74a23ccd049a448` |
| `analysis/imp3/train_unit.py` | `5b97a2b83c0e161d96b7c978cdeabee8d226066e5b10862a33da06cf0b03ee21` |
| `analysis/imp3/collect.py` | `8b17beb309b6dc8d74884739eb92f9c0dacfcf4448bef897a26bde114ef0935a` |
| `analysis/imp3/compare.py` | `1e1dc1e5e21286d26c5296295650748ae83e04843f6fb2a427e77bd6cbcbf5a1` |
| `/gpfs/tmp_cpu2/yeseo1ee/imp3/P/ap_pairs_f0.parquet` | `935ec3ff2c4443a1e294dd4e740675a3fcfe10c0b186417bda08f6183707d388` |
| `/gpfs/tmp_cpu2/yeseo1ee/imp3/P/ap_pairs_f1.parquet` | `62167b75b7b0b3b050320e4f076603d806b42495399a8380822a61fcb23d039f` |
| `/gpfs/tmp_cpu2/yeseo1ee/imp3/P/ap_pairs_f2.parquet` | `af37222fbb9de6cc33e478bccfbd05fac53557b333902547c568cdf72e8cb95d` |
| `/gpfs/tmp_cpu2/yeseo1ee/imp3/P/ap_pairs_f3.parquet` | `318f25b9850a6f618582164eb0c08ee74545770b476341bb3925592ac8753f31` |
| `/gpfs/tmp_cpu2/yeseo1ee/imp3/P/ap_pairs_f4.parquet` | `bf428ae615d3032b702497241d6b164204b0673d62d652964d532ed6d009b5bf` |
| `analysis/imp3/results/lc_splits/LC25_r0__f0.json` | `f85e6608c9893c13f93438e9161e80223493bb7f579c39fdd64f32cc9e50995a` |
| `analysis/imp3/results/lc_splits/LC25_r0__f1.json` | `8a63901be8f8dd3a56490866eb941b44f7e53103d4569c537e670653ca339a69` |
| `analysis/imp3/results/lc_splits/LC25_r0__f2.json` | `9ea54d70cdfb641748c2faa449cf00941f49f8eca4115c53ed6c19837cd3ab41` |
| `analysis/imp3/results/lc_splits/LC25_r0__f3.json` | `34ad4bad0ecc5752bf650fe010fd3f2d8e12ae5240e70d41ab9d7a920e271640` |
| `analysis/imp3/results/lc_splits/LC25_r0__f4.json` | `6929f1b94ae5b7cf6fa44aace215574cbf72c4e7a6937055b1ed54a15e58bc5c` |
| `analysis/imp3/results/lc_splits/LC25_r1__f0.json` | `da25d3b6153a0a0033536535491c4f206e0a9f915d1f563f9437cd88ca64dd24` |
| `analysis/imp3/results/lc_splits/LC25_r1__f1.json` | `df7441e8cd0b7c3adea7f3386ca0e4f6a54d036b057f39dbfaa0ecb71bbd5a21` |
| `analysis/imp3/results/lc_splits/LC25_r1__f2.json` | `b3c72894e1be241cc76fc0bc2dda1025d5d4bf5347e7567f86db27f131dcd592` |
| `analysis/imp3/results/lc_splits/LC25_r1__f3.json` | `c301738abdb9c990f3450989099caf73033d821cea2d7c3327b56e43b84af94b` |
| `analysis/imp3/results/lc_splits/LC25_r1__f4.json` | `686c7d6b061af35709ee46188779fc6994db62ed7f2c63885e01f67f36d02644` |
| `analysis/imp3/results/lc_splits/LC25_r2__f0.json` | `1a120799106cc7ffecbfde92f2a19da1867064b86944503e1037293b324db225` |
| `analysis/imp3/results/lc_splits/LC25_r2__f1.json` | `42d74a9199d3ad2c86f6d41a61844d55e83f8c543216f1e8c9ba842cec2a7af9` |
| `analysis/imp3/results/lc_splits/LC25_r2__f2.json` | `1e0baeeed8e48e5d976193f1e98f816f512792e48ad6335d66a9dcc9267777ce` |
| `analysis/imp3/results/lc_splits/LC25_r2__f3.json` | `47168dd2c824fa2ced564c4db9c50ca5c206fa4b8e844228de4ac747721faae8` |
| `analysis/imp3/results/lc_splits/LC25_r2__f4.json` | `7f3b945677e6422dce60b164d05a7b72dc5b1d787cf794d8bab752c08a831453` |
| `analysis/imp3/results/lc_splits/LC50_r0__f0.json` | `d2de6493222f77447234e3abd700ae886dca0b06f8f0584f9fed6befb2ff7112` |
| `analysis/imp3/results/lc_splits/LC50_r0__f1.json` | `9ce4be12d66dd2dd8d2dd2a7791e253e7a6e5305b287c918d3226dd689e2cf6d` |
| `analysis/imp3/results/lc_splits/LC50_r0__f2.json` | `7a0d13b2b68a6336500ab3df06513a69d178cce72aaef8651ff7029169649d5c` |
| `analysis/imp3/results/lc_splits/LC50_r0__f3.json` | `1e672fd9c92b502d65ff4d66da10350daccd12a57779151557594a1c4028ccbc` |
| `analysis/imp3/results/lc_splits/LC50_r0__f4.json` | `8a3c726319dc538449254459c32609124e1d10140e5ee0e3f9dfdd76f86642be` |
| `analysis/imp3/results/lc_splits/LC50_r1__f0.json` | `f4a817a6238b0f513170ca818c1d8a1d3ff350afa6945f473e351a69323f7c75` |
| `analysis/imp3/results/lc_splits/LC50_r1__f1.json` | `83dadfc3cc863683a623e4c39fcea536f8f1f8b5935973abffdbe39608fe98d8` |
| `analysis/imp3/results/lc_splits/LC50_r1__f2.json` | `e333f043ae2fb7e83663fa5c8acb1b85456f4318082cd98e3c94b18677b4b259` |
| `analysis/imp3/results/lc_splits/LC50_r1__f3.json` | `049ada0df99c9f3e5b4de6bfd1d1fed93cba957c104f0ca20d6b2c1e1a78fba9` |
| `analysis/imp3/results/lc_splits/LC50_r1__f4.json` | `f429749a62ce4972502a17d9bba2e43e7a71cd3a94709fedb93ea975586160c5` |
| `analysis/imp3/results/lc_splits/LC50_r2__f0.json` | `d6da0068a93c611bef3e03ece86d99c46917a4842a09d4a8222b66a415b55f4b` |
| `analysis/imp3/results/lc_splits/LC50_r2__f1.json` | `39a432533b216c0c832a4e52263a76e6c3fa3fcf13e88c69383004bc1777e51f` |
| `analysis/imp3/results/lc_splits/LC50_r2__f2.json` | `0b8a314e4ee4c368567ff36bb3211bbcd7b3c6cb9e079516687606247649122a` |
| `analysis/imp3/results/lc_splits/LC50_r2__f3.json` | `eecc8468e5ea0405b772a7716c3c919f26692f84dad5c53b7ad35d52b8851697` |
| `analysis/imp3/results/lc_splits/LC50_r2__f4.json` | `7fe4641f4b03477d160f45a2c7e277c70a39d8b42434d2c4a023574c3316e086` |
| `analysis/imp3/results/lc_splits/LC75_r0__f0.json` | `8b5795a5b7038b2f119f116f4383e58fa47ed084c9e7134de08cb731bbfe917e` |
| `analysis/imp3/results/lc_splits/LC75_r0__f1.json` | `479c706fc3c06bf038c015fac133471bca0fb1cb082a38abf1b4bdcd128f183b` |
| `analysis/imp3/results/lc_splits/LC75_r0__f2.json` | `1ee69a8e28473a8d85670359535bbc204dc8e44ea9e965b58c88e0925fa925ab` |
| `analysis/imp3/results/lc_splits/LC75_r0__f3.json` | `0a765721c08c9a734f16e05de26d2a48cb77e477ab252bf79678b61ba176cfed` |
| `analysis/imp3/results/lc_splits/LC75_r0__f4.json` | `05dd4645efbdacca1f7edf5e95029ecd6bc99eee1e7b6bb91346ad711082fe1e` |
| `analysis/imp3/results/lc_splits/LC75_r1__f0.json` | `33d558737dcb785ada5ea1200221aa7124fee86e1ed19b770d849d87a851ba60` |
| `analysis/imp3/results/lc_splits/LC75_r1__f1.json` | `940d4da66e152b7d2e0106b6d63606c4aa7c6fcf7b6a6a4185a8ae6e7fe4c2ff` |
| `analysis/imp3/results/lc_splits/LC75_r1__f2.json` | `adb62df4e5a5fb43451eef6210cb692e41da84d2918a0846879d3d0a14b17e28` |
| `analysis/imp3/results/lc_splits/LC75_r1__f3.json` | `fca8e6ddf99d9beec30bd6bf879bf9597e40b816c69fecabb98689d4e634823b` |
| `analysis/imp3/results/lc_splits/LC75_r1__f4.json` | `23cded75ccd7430e8304ce717fca279bfab08b4525e8204fb352c24d624f06d1` |
| `analysis/imp3/results/lc_splits/LC75_r2__f0.json` | `935caafd3ca5535423c4d56ef288af26e667f9502732958aeb8ca984be0f5d2a` |
| `analysis/imp3/results/lc_splits/LC75_r2__f1.json` | `8817242fb63fcb78fdb724c2f6827c748ac7adf96782a82f7804c2e4e0944c14` |
| `analysis/imp3/results/lc_splits/LC75_r2__f2.json` | `09c69c02bbbd35aa08608eda1f1bdb72a0a6489bb9ae6b4ed3694d884e1f36d4` |
| `analysis/imp3/results/lc_splits/LC75_r2__f3.json` | `cc887e4b0d2e9536aa20969c7becd5cf0a3a30e9568d658b256409787b3bc4f4` |
| `analysis/imp3/results/lc_splits/LC75_r2__f4.json` | `0756e8c9c3e51c57d53089ef751d36ca53432193e617714418dc6596fb75e950` |
| `analysis/imp3/results/P_lc_splits.json` | `5374237854cc818228db36e37b2d92b63fdcbf05203ea7a419eb484c6b3d7dd7` |

## 6. 복사 기록 (2-1)

| 원본 | 사본 | 원본 sha256 | 사본 sha256 | 바뀐 줄 |
|---|---|---|---|---|
| `gnn3/gnn3/training.py` | `analysis/imp3/im_training.py` | `bbd6e6c050eb…` | `90cb4401ae95…` | 535 |
| `analysis/gnn3r2/gr_common.py` | `analysis/imp3/im_common.py` | `d11d5e2a1b80…` | `66986663574f…` | 223 |
| `analysis/espb/compare.py` | `analysis/imp3/compare.py` | `71ba9a0048d9…` | `1e1dc1e5e212…` | 289 |
| `analysis/espb/figures.py` | `analysis/imp3/figures.py` | `5bbc68124a3e…` | `e7950f481228…` | 268 |
| `gnn3/jobs/run.slurm` | `analysis/imp3/jobs/run.slurm` | `6daa72bebfc0…` | `20b9b9bf1e4c…` | 3 |
| `analysis/espb/jobs/py.slurm` | `analysis/imp3/jobs/py.slurm` | `9c4e9df67234…` | `6f95cfd0947c…` | 2 |
| `analysis/espb/jobs/env.sh` | `analysis/imp3/jobs/env.sh` | `ccd70d036f13…` | `f9a615d215c4…` | 2 |

diff 전체: `results/COPY_DIFF.patch`. 결정·편차: `results/DECISIONS.md`.
