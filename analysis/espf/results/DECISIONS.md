# ESPF — 결정 · 편차 · 버그 기록

사용자 지시(2026-12-02): "claude.md 준수, 모든 분기는 추천 옵션대로 진행." 지시서(`docs/specs/ESPF.md`)에 정해지지 않은 선택은 추천 쪽으로
정하고 여기에 적는다(상황 / 선택지 / 고른 것 / 이유). 우선순위 (a) ESPB·B0와의 비교가 공정한 쪽 (b) test 점수를 보지 않고 정할 수 있는 쪽 (c) 계산이 적은 쪽.
코드는 `analysis/espb/`(eb_common → ef_common, eb_train → ef_train, prep, s0_start, prereg, collect, jobs)와 `analysis/abl3/`(compare, figures,
report, fake_units, prep_chain)에서 복사했다(`results/COPY.json`, `COPY_DIFF.patch`).

## 실행 전 결정

| # | 상황 | 선택지 | 고른 것 | 이유 |
|---|---|---|---|---|
| DEC-1 | S0 job 스크립트가 2-2절 표에 없다 | (a) `jobs/s0.slurm`(ESPB DEC-2와 같은 방식, env_espley) (b) 로그인 노드에서 실행 | (a) origin/abl3 fetch, 디스크 여유 측정, `s0_start.py`; `prep_chain.slurm` 안에서 bash 단계로도 돈다 | CLAUDE.md: 로그인 노드에서 python 금지 |
| DEC-2 | 학습 전 사슬(S0 → mkdir → P → smoke → 사전 등록 → 가짜 dry run) | (a) 한 job(`jobs/prep_chain.slurm`)에서 차례로, 인터프리터만 단계마다 바꿈 (b) job 7개 의존성 사슬 | (a) mkdir job 1 + 사슬 job 1 = 2칸 | abl3 DEC-2와 같음; 단계가 실패하면 그 자리에서 멈추고 인자로 그 단계부터 다시 낸다 |
| DEC-3 | 커널 표본의 행 번호 순서 | (a) `rng.choice(m, N, replace=False)` 결과를 정렬해서 씀 (b) 그대로 | (a) `ef_common.kernel_sample` | 커널 해는 순서와 무관하고, 정렬하면 sha256과 비교가 단순하다. 표본 집합은 지시서 난수 규칙 그대로 |
| DEC-4 | S-1·S-2의 fit 범위(0-3절 "최종 fit만") | — | S-1 = main EB-Ridge의 고른 alpha를 (k, j = 4) 표본 m = N으로 최종 fit; S-2 = main EB-KRR·SVR의 고른 칸을 `rng([20261202, k, 5])` 표본 m = 2N으로 최종 fit. inner 튜닝 없음, 대표 선택에 쓰지 않음, unit json에 `base_unit`·`base_fingerprint` | 지시서 그대로; main unit이 먼저 끝나야 하므로 S-2 array는 KRR·SVR array에 `afterok` |
| DEC-5 | NN epoch 재추출(T-5)의 validation | (a) `model.fit(..., epochs=1)`에 validation_data 없이, 점수는 끝난 뒤 V_fam 전체 MAE (b) epoch마다 V_fam 점수 | (a) | 원본 `d1_train` NN도 cv 점수는 학습 뒤 한 번; epoch마다 5만 짝 예측은 계산만 더 든다 |
| DEC-6 | NN tune(T-6)의 "m = N 고정 표본" | — | inner fold 0의 커널 표본(`rng([20261202, k, 0])`)과 같은 행 | 한 fit 안에서 모든 모델이 같은 표본(0-3) |
| DEC-7 | T-7 "거리 행렬은 원본처럼 memmap": V_fam(5–6만 짝) × 표본(7천)의 거리 3개는 fold당 ~7 GB | (a) 학습 표본끼리의 거리 행렬만 memmap(원본과 같음), V_fam·test pool의 커널은 20,000짝 chunk마다 z 배열에서 바로 계산(`kern_query` = 원본 `kern(dist3(...))`와 같은 연산) (b) V_fam 거리도 memmap | (a) | 같은 산술, 디스크 쓰기 없음. memmap 폴더는 `$EF/tmp`(ESPF_MMDIR) |
| DEC-8 | SVR 튜닝의 병렬 단위 | (a) (inner fold, gamma 쌍)마다 한 작업이 (C, ε) 12칸을 fit하고 V_fam 커널을 chunk마다 한 번만 계산(4 × 64 = 256 작업) (b) 원본처럼 칸마다 작업 | (a) `_svr_group` | 같은 fit·같은 점수; V_fam 커널 계산을 12배 줄인다 |
| DEC-9 | 커널 unit의 메모리: SVR 작업 하나가 K2(2N × 2N) + chunk 커널 + 임시 배열 ≈ 10 GB | (a) SVR·KRR 튜닝 `ESPF_NJOBS=24`(48코어 노드, 400G / 240G) (b) 48 | (a) `jobs/submit.sh` | OOM으로 죽으면 지시서 11절대로 m은 두지 않고 자원만 바꿔 다시 낸다 |
| DEC-10 | unit parquet 열(6절: a_rxn, b_rxn, yhat, seed별) | — | `fold, arm, model, target, y, core, ref_pair_id, ref_sign, in_P_main`을 더한다 | C(7-1)와 E가 바로 쓴다(abl3 DEC-10과 같음) |
| DEC-11 | A-6 "표본 sha256이 같은 (k, j)의 모든 커널 unit에서 같다" | — | `prep.py`가 같은 규칙(`ef_common.fit_rows`·`kernel_sample`)으로 `results/P_fits.csv`(fold, j, N_fit, pool 행, m, sha256, V_fam 행)를 쓰고(P-6), `ef_train.py`가 fit마다 그 표와 비교해 다르면 STOP | 등록된 표와 비교하므로 unit 사이 비교보다 강하다 |
| DEC-12 | Phase R의 "`eb_train.fit_final`을 그대로 다시 실행": `fit_final`은 기준 짝 test 예측만 돌려주고 모델을 남기지 않는다 | (a) `fit_final` 원본을 그대로 불러 R-1 값을 얻고, 같은 호출(prep·dist3·kern·sklearn)을 복제해 모델을 남겨 pool을 예측; 복제의 기준 짝 예측이 `fit_final`과 ≤ 1e-9인지도 확인 (b) 복제만 (c) eb_train 수정 | (a) `ref_tfam.refit_pool` | 기존 코드를 고치지 않고(지시서) 원본 함수로 R-1을 판정한다. fit이 두 번 돌지만 SVR도 수 분이다 |
| DEC-13 | Phase R의 E-A pool 예측 | — | `$EB/units/EA` parquet의 test 행(role = test)에서 f(a) − f(b); NN은 seed 열 5개를 각각 차로 만들어 평균·표준편차. 지시서의 `C_reactions.parquet`은 seed 평균만 있어 `yhat_seed_sd`를 만들 수 없다; R-3가 `C_predictions.parquet`과 비교한다 | 같은 값 + seed 분산 |
| DEC-14 | ESPF-EA 후보의 V_fam 점수와 ESPB 후보 표(8-3 (5)) | — | ESPF-EA-* = E-A OOF 반응 예측의 V_fam 짝 차(7-2); ESPB-EA-*는 같은 모델이라 같은 점수를 적고, ESPB-EB-{Ridge, KRR, SVR}는 기준 짝 fit이라 V_fam 점수 없음(ESPB의 inner 기준 짝 점수를 따로 열에) | 정의가 다른 점수를 섞지 않는다 |
| DEC-15 | `C_fam_espf.parquet`(27만 짝 × 4 × 모델 23 ≈ 2,500만 행) | — | `$EF/C/` + `results/C_fam_index.json`(sha256, 행 수); 문자열 열은 categorical로 저장 | abl3 DEC-5와 같음 |
| DEC-16 | 보조 비교 (3) "T_fam의 series별"의 series 정의 | — | 짝의 두 반응이 함께 속한 계열(`families.parquet`, 키 dipole/skeleton/series/…)의 series 성분; 공통 계열이 둘이고 series가 다르면 "mixed" | pool이 계열로 정의되므로 짝의 series도 계열에서 |
| DEC-17 | 일관성(8-3 (7))의 범위 | — | 지시서의 ESPF·B0뿐 아니라 C_fam의 모든 모델(REF, ESPB-REF, 후보, S-1·S-2)에 대해 같은 3조로 계산; E-A 후보는 0이어야 함(≤ 1e-4) | 계산이 싸고 표가 완전하다 |
| DEC-18 | 10절 "화합물은 구조식 그림으로" | — | 보고서는 집계 표만 쓰고 개별 반응·치환기를 예로 들지 않으므로 구조식 그림을 만들지 않는다 | abl3 DEC-16과 같음 |
| DEC-19 | 사전 등록 전 검증 | — | `ESPF_SMOKE=1`: ef_train 8 unit(barrier f0, 칸 2개·epoch 2, `$EF/smoke/units`), ref_tfam 3 unit(barrier f0, `$EF/smoke/R`) + E-A 짝; `fake_units.py`로 가짜 unit·R 표를 만들어 collect / compare / figures / report를 `ESPF_UNITS`·`ESPF_R`·`ESPF_RESULTS`·`ESPF_C`로 `$EF/smoke/`에 돌린다 | smoke·가짜 결과는 어떤 판정에도 쓰지 않는다 |
| DEC-20 | `collect.py`의 unit 누락 | — | unit 160개 또는 R 산출이 없으면 exit 2(재제출), unit json의 gate A-2 … A-6 실패 기록이 있으면 exit 3 | 지시서 7-3 C-3 |
| DEC-21 | 상대 차 r의 CI | — | abl3 DEC-17과 같음: `compare.bootstrap_relative`가 `M.bootstrap_mae_difference`의 연산을 그대로 다시 하여 절대 d·CI·p가 M과 정확히 같은지 확인(다르면 STOP); 2×2 효과 셋(Δ_GNN, Δ_ESP, 상호작용)도 같은 가중치에서 계산하고 Δ_GNN이 M의 값과 같은지 확인 | 등록된 함수와 같은 재추출임을 코드로 보증 |
| DEC-22 | Phase P P-3 "첫 split의 val 반응 = ESPB·B0의 inner val 반응" | — | inner fold 0의 core 집합 = T1 json `inner_val` 짝 반응들의 core 집합으로 판정하고, 반응 수(T1 inner_val 반응 중 V_fam_0에 있는 수, V_fam_0에만 있는 수)는 기록 | pool 행이 없는 반응(계열에 학습 반응이 하나뿐)은 V_fam에 나타나지 않으므로 반응 집합 비교는 공허하게 실패할 수 있다; core 단위 분할이 같으면 같은 split이다 |
| DEC-23 | 사전 등록 전 코드 검토(2026-12-02, 검토자 6 + 결함마다 반박자 1; 결함 12건 중 5건 확정)와 compile/import 검사(job 1108826, 세 인터프리터 모두 통과)에서 확인된 결함 | — | 고쳤다: (R-1, high) `ef_train`·`ref_tfam`의 bare `import prereg`가 ESPB의 `analysis/espb/prereg.py`를 불렀다 — `ef_common.path_setup()`과 `eb_train`의 `sys.path.insert(0, HERE)`가 `analysis/espb`를 이 폴더 앞에 둔다 — → `ef_common.espf_module(name)`이 `analysis/espf/<name>.py`를 경로로 import하고 폴더가 다르면 STOP; `ef_train.cmd_run`·`ref_tfam.cmd_run`·`report.py`가 쓰고 gate 통과 시 `prereg.__file__`을 로그에 찍는다(원본 `eb_train.py`의 `import prereg` 줄이 바뀌므로 2-3절 밖 수정으로 기록); (R-2, low) unit json에 칸별 × inner fold별 V_fam MAE 표(spec 6/T-8) 없음 → `grid_fold_mae` 추가; (R-3) `report.py`가 R-2에서 멈춘 `R_report.json`(gate R-2만 있음)에서 KeyError → gate별로 있을 때만 행을 쓴다; (R-4) fig1 후보 이름 글자색이 Espley 파랑 → 회색(spec 9 "글자는 검정·회색"); (R-5) `prereg.registered_files`에 `results/P_report.json` 누락(spec 4 "P 산출물") → 추가; (R-6) `compare.py`의 P_H 부분집합에 (pos p)와 para가 같은 행으로 두 번 → para 항목 제거(p = para); 검토 전 내가 찾은 것: `eb_common`에 없는 `BOOT_N`·`BOOT_SEED`를 S0 2-2가 참조(AttributeError) → `BOOT_SEED = eb_common.SEED` 비교로, `prep.py` P-5의 행별 `.loc` 루프(44만 행) → 벡터화. 반박 단계가 기각한 것(그대로 둠): array 원소 하나의 TIMEOUT/exit 3이 afterok 사슬을 끊는다(멱등 재제출로 복구, CLAUDE.md 방식), 제출 전 commit 검사 없음(gate가 exit 3으로 막음), COPIES에 job 스크립트 사본 누락(지시서 2-2 표는 env.sh·py.slurm만), compile_check 로그 폴더 선행 조건(문서화됨) | 지시서 서문 "버그를 찾으면 고치기 전에 보고한다": 모두 사전 등록 전이며 이 표에 적는다 |

| DEC-24 | 학습 전 사슬(job 1108930, 2026-12-02 12:11–12:25) 결과: S0·P·smoke A(8 unit)·smoke R(R-1 0.0e+00, 복제 0.0e+00, R-3 0.0e+00)·사전 등록(20개 파일)·가짜 dry run(collect, compare E-0 1.1e-16, figures, report) 모두 통과. 가짜 그림 검수에서 레이아웃 문제 3개 | — | 고쳤다(figures.py·report.py는 등록 파일이 아님): slide_fig2가 7.0 × 2.8 in에서 x 눈금 "Reference pairs / All within-family pairs"와 y 라벨·Δ 주석이 겹침 → 발표용은 `compact` 모드(눈금 "Ref. pairs / All pairs", Δ 주석 CI 없이, y 라벨 "P_H MAE (kcal/mol)", 범례 글자 1 pt 작게); slide_fig1의 "Holm p" 주석이 이웃 타깃과 닿음 → 발표용 주석 글자 6.5 pt; fig4의 E-A 순위 숫자가 E-B 점과 겹침 → E-A는 점 왼쪽, E-B는 오른쪽; 보고서 후보 표는 ESPF 후보를 먼저 | 실제 결과로 다시 그릴 때 같은 코드가 돈다; 등록 sha256은 바뀌지 않는다 |

## 학습 중 결정

| # | 상황 | 선택지 | 고른 것 | 이유 |
|---|---|---|---|---|
