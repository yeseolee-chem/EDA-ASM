# EDA-ASM — 치환기가 바꾸는 활성화 장벽을 strain / interaction / solvation으로 나누어 예측

1,3-쌍극자 고리화 반응의 활성화 장벽 ΔE‡를 활성화 변형 모델(ASM)과 에너지 분해 분석(EDA)으로 세 채널로 나눈다.

    ΔE‡ = strain (두 반응물의 변형)  +  interaction (변형된 두 조각의 상호작용)  +  solvation (용매화 변화)

같은 계열(쌍극자, 골격, 치환 자리, 입체·방향이 같은 반응 묶음) 안의 두 반응 i, j에 대해 채널별 차이
y_ij = e_i − e_j 를 GFN2-xTB 수준의 입력(xTB TS 좌표, 원자 특징 29개, 전역 특징 182개)만으로 예측하는 GNN을
만들었다. 라벨은 DFT(B3LYP-D3(BJ)/def2-TZVP, SMD(water))다. 발표 자료: *Research Progress*, 2026-12-04.

## 현재 코드: [`pairgnn/`](pairgnn/README.md)

모델, 학습(core 5-fold CV, 최종 네트워크), 평가, 예측 스크립트와 학습 표(`pairgnn/data/`). Ablation은 `analysis/abl3/`.

## 데이터 D1

| 항목 | 값 |
|---|---|
| 설계 | 쌍극자 5종(nitrile oxide, azide, azomethine ylide, carbonyl ylide, nitrone), 친쌍극자 골격 9종(A, A′, A″, B, B′, C, C′, D, D′), 치환기 20종(+ H 모체), 부착 4가지(direct, para, meta, ortho); 치환 자리(R1/R2)·위치선택성·입체 조합을 포함해 TS 10,306개 |
| DFT 성공 | 9,266개 (89.9 %); 라벨 필터 후 9,252개 |
| 모델에 쓰는 반응 | 8,594개 (9,252에서 xTB TS 탐색·토큰 실패 635, TS 입체 확인 탈락 11, 계열 구성원이 하나뿐 6, 계열 없음 6을 뺀 것), 계열 182개, 짝 277,374개 |
| 라벨 9항 | d1, d2 (변형), elst, pauli, oi, disp, ghost (상호작용), cpcm, cds (용매화); 합 = barrier (오차 ≤ 0.1 kcal/mol) |
| 수준 | TS·반응물 최적화 B3LYP-D3(BJ)/def2-SVP SMD(water), 에너지 B3LYP-D3(BJ)/def2-TZVP SMD(water), ORCA 6.1.1 |

- 모델에 쓰는 8,594개 반응의 라벨·계열·fold: `pairgnn/data/`.
- 전체 D1 라벨 파일과 기하(`labels_d1_cr2.json`, `geometries.tar.gz`, manifest): 브랜치 `d1-dataset`의 `D1_build/dataset/`.
- xTB 입력 토큰(클러스터): `/gpfs/tmp_cpu2/yeseo1ee/g2r/lf/fu2_lf/tokens`; 만드는 코드 `analysis/deploy/`
  (autodE 1.4.5 TS 탐색 → ORCA XTB2 진동 → 원자·전역 특징 → 토큰).

## 결과 (core 5-fold CV, MAE kcal/mol; `analysis/abl3` B0 unit)

| 집합 | n | strain | inter | solv | barrier |
|---|---|---|---|---|---|
| 계열 안 모든 test 짝 | 275,455 | 0.954 | 0.862 | 0.701 | 0.921 |
| 같은 집합, 0 예측 | 275,455 | 2.057 | 1.484 | 1.080 | 1.960 |
| H 기준 짝 (P_main) | 6,978 | 0.838 | 0.642 | 0.505 | 0.757 |

Espley형 baseline(xTB 전역 특징 + 커널/NN)과의 비교는 `analysis/espf/`, ablation 6종은 `analysis/abl3/results/RUN_REPORT_ABL3.md`.

## 폴더

```
pairgnn/         현재 모델 (발표 Part 1–3): 코드, data/ 표, 실행 스크립트
gnn3/            이전 모델 GNN3R2 (기준 짝으로 학습, 출력 4개). analysis/* 실험이 import하므로 그대로 둔다
analysis/        실험 기록. 각 폴더의 지시서는 docs/specs/<이름>.md, 결과는 results/
  d1_g2, g2r, d1_g3, geo*, deploy     D1 TS 생성(autodE), 재현, 기하 보정, 라벨 없는 입력 파이프라인
  d1_ladder, d1_hf                    라벨 사다리(DFT / xTB 기하), HF 재계산
  d1_pair, ch3, ch3m, abs3            짝 차이 모델의 초기 판, 3채널 전환, 단일 반응 모델 비교
  gnn3r2, imp3, abl3                  GNN3R2 데이터셋·CV, 개선 실험(모든 짝 학습 등), B0 + ablation
  espb, espf                          Espley형 baseline (기준 짝 / 모든 짝)
  b3lyp_full, espley_xtb_repro, otfm_train   Coley 5269 데이터셋 시기의 라벨 계산과 실험
label_true/      Coley 5269 SMD(water) 라벨 재생성 (labels_all.json)
docs/specs/      실험별 지시서
src/eda_asm/, scripts/   초기 공용 코드와 유틸리티 (레거시)
```

## 실행 환경

- 모든 계산은 `sbatch`로 compute node에서 돈다 (`CLAUDE.md`의 HPC 규칙). 학습 환경은 `env_d1fu2`
  (python 3.11, torch 2.2.1 + CUDA 11.8); 명령은 `pairgnn/README.md`.
- 큰 중간 산출물(`/gpfs/tmp_cpu2/yeseo1ee/...`)은 commit하지 않는다.
