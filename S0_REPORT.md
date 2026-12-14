# S0_REPORT — 2026-10-13T10:48:44+09:00  host n040.hpc


===== 1. 버전 =====
== 검증
  rdkit      2024.03.2
  networkx   3.2.1
  numpy      2.0.2
  pandas     2.3.2
  yaml       6.0.3
  scipy      1.13.1
  autodE     1.4.5
  확장 cconf_gen import OK
  확장 ade_dihedrals import OK
  확장 ade_rb_opt import OK
  ORCA available: True
  XTB  available: True
== ORCA 버전 줄

                                 *****************
== xtb 버전 줄
      -----------------------------------------------------------      
     |                   =====================                   |     
     |                           x T B                           |     
== 검증 끝
[OK]   환경 검증
  matplotlib 3.9.4 · backend Agg
[OK]   import matplotlib (autodE 가 경로 그림을 그릴 때 쓴다)
[OK]   코어 수 SLURM_CPUS_PER_TASK=8 = cpus_per_task
  python /gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python3 · 노드 n040.hpc · TMPDIR /tmp/d1s0.yeseo1ee.1007859

===== 2. 번들 무결성 (스펙 §3.2) =====
d1_manifest.csv: OK
tasks.csv: OK
pilot_manifest.csv: OK
pilot_tasks.csv: OK
stereo_check.py: OK
tests/test_stereo_check.py: OK
[OK]   sha256

===== 3. 매니페스트 검산 (스펙 §3.3) =====
  [OK] 행 수: 11596
  [OK] job_id 유일: 11596
  [OK] job_id 범위: T00001–T11596
  [OK] ts_id 유일: 11596
  [OK] 반응물 조합(cell_id): 6460
  [OK] regio 까지 구분: 8226
  [OK] 형제 있는 반응: 2410
  [OK]   형제 2개: 1930
  [OK]   형제 4개: 480
  [OK] n_siblings 열이 실제와 일치: 0
  [OK] dipole 분포: {'nitrile oxide': 2096, 'azide': 2096, 'azomethine ylide': 2334, 'nitrone': 2736, 'carbonyl ylide': 2334}
  [OK] skeleton 분포: {'A': 1045, 'Ap': 808, 'AppE': 645, 'AppZ': 645, 'B': 2570, 'Bp': 1290, 'C': 1045, 'Cp': 405, 'D': 1045, 'Dp': 808, 'DppC': 645, 'DppT': 645}
  [OK] 부착 단계 누적: {1: 2956, 2: 5836, 3: 8716, 4: 11596}
  [OK] 무거운 원자 중앙값: 17
  [OK] 무거운 원자 최대: 30
  [OK] 원소 집합: ['Br', 'C', 'Cl', 'F', 'H', 'N', 'O', 'S', 'Si']
  [OK] 전하 전부 0: ['0']
  [OK] 다중도 전부 1: ['1']
  [info] Si 포함 행: 576  (스펙 §4.4 는 576행이라 적음)
  [OK] tasks 행 수: 11596
  [OK] tasks job_id == manifest: True
  [OK] tasks 우선순위 == stage: True
  [OK] tasks 단계 문자열 단일: ['ts;stereo;ref;inputs;sp;label']
  [OK] 파일럿 행 수: 12
  [OK] 파일럿 D0 대조 2행: ['C0020', 'C0105']
  [OK] 파일럿 D1 10행이 본 매니페스트에 있음: True
  [OK] 파일럿 tasks 행 수: 12
  [OK] 본 tasks 가 파일럿 D1 10행 포함: True

모두 일치
[OK]   매니페스트

===== 4. 단위 테스트 (QM 없음) =====
method_lines
  [OK] 올바른 eda.inp 통과
  [OK] 구 규칙 eda.inp 탈락
  [OK]   FRAG 의 SMD 누락을 지목
  [OK]   %cpcm 블록을 지목
  [OK]   SMD 횟수를 지목
  [OK] FRAG2 만 빠져도 탈락
  [OK] 전하 합 불일치 탈락
  [OK] 올바른 frag.inp 통과
  [OK] frag.inp 에 smd true 없으면 탈락
  [OK] frag.inp 에 EDA 키워드 있으면 탈락
orca_parse / gates
  [OK] FSPE 7개 읽힘
  [OK] EDA 표 8행
  [OK] d1 부호·크기
  [OK] bsse_shift 존재
  [OK] 정상 폴더는 전체 통과
  [OK]   G1 잔차 ~0
  [OK]   G2 통과
  [OK]   bond_reference 통과
  [OK] 조각 SMD 누락 → 탈락
  [OK]   CPCM 유전율 80.1510 을 지목
  [OK]   G1 은 여전히 통과 (숫자로는 안 잡힘)
  [OK] 구 규칙 입력 → 탈락
  [OK]   audit 게이트가 지목
  [OK] 핵반발 불일치 → 탈락
  [OK]   audit 가 기하 차이를 지목
  [OK] ORCA 버전 불일치 → 탈락
  [OK] 음의 변형 플래그
  [OK] 비동시 플래그

모두 통과
[OK]   method_lines/gates
groups 400  own match 966  mirror match 966  sibling comparisons 1630  failures 0
[OK]   stereo_check 400행
{'quad': (0, 1, 3, 4), 'phi0': -180.0, 'n_points': 60, 'rotatable': False, 'end_diff': 0.007806217856719493, 'max_bias': 8.391495943803617, 'barrier': 38.00364919955676}
XTB_SCAN_FORMAT PASS
[OK]   xtb 출력 형식

===== 5. Si 원소 표 (스펙 §4.4) =====
참고: analysis/otfm_train/_frag_align.py 의 COV 표에 Si 없음 — D1 사슬이 쓰지 않는 코드라 실패로 세지 않는다
Si 표 OK (원 spec §4.4 의 세 곳)
[OK]   Si 원소 표

===== 6. smoke chain (가장 작은 반응 하나, 빈 폴더에서) =====
  기존 S0 → jobs_stale/
/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/EDA-ASM/D1_build/d1_autode_pilot/pilot_env.sh: line 6: null: No such file or directory

CondaError: Run 'conda init' before 'conda activate'

[10:50:33] S0 ts 시작
[S0] ts: start 2026-10-13T10:50:33+09:00 on n040.hpc
S0: TS ok  imag=-439.8002891762215  d_form=['2.174', '2.484']  dE‡(sp)=9.450017570437273  config TS/reactant=/  wall=0.10 h
[S0] ts: done
[10:56:47] S0 ts 완료
[10:56:47] S0 stereo 시작
[S0] stereo: start 2026-10-13T10:56:47+09:00 on n040.hpc
S0: stereo ok (0 centres, matched as requested)
[S0] stereo: done
[10:56:47] S0 stereo 완료
[10:56:47] S0 ref 시작
[S0] ref: start 2026-10-13T10:56:47+09:00 on n040.hpc
S0: ref ok  source=coley_port alt_used=0  port: frozen=0 to_run=False use_alt=False (xtb gate: dE_xtb -0.000 >= -0.1 kcal/mol)
[S0] ref: done
[10:57:46] S0 ref 완료
[10:57:46] S0 inputs 시작
[S0] inputs: start 2026-10-13T10:57:46+09:00 on n040.hpc
S0: 5 inputs written (q1=0, q2=0, n_f1=4, n_f2=6, d_form=2.174/2.484, alt_used=0)
[S0] inputs: done
[10:57:47] S0 inputs 완료
[10:57:47] S0 sp: /scratch 폴더를 노드 로컬로 옮김 (7 항목)
[10:57:47] S0 sp 시작
[S0] sp: start 2026-10-13T10:57:47+09:00 on n040.hpc
[S0] sp: no done marker (rc=0) — see log; a crash without .fail_sp is retried on resubmit
[10:58:28] S0 sp: 결과를 /scratch 로 되돌림 (63 파일)
[10:58:28] S0 sp 완료
[10:58:28] S0 label 시작
[S0] label: start 2026-10-13T10:58:28+09:00 on n040.hpc
S0: label ok  barrier=9.50 d1=16.81 d2=3.00 elst=-32.65 pauli=63.23 oi=-33.87 disp=-3.73 cpcm=0.23 cds=-3.51
[S0] label: done
[10:58:29] S0 label 완료
[10:58:29] S0 사슬 완료
[OK]   smoke 사슬 완주

===== 7. OptTS 입력 머리부 (스펙 §5) =====
ts/S0/transition_states/TS_ts_guess_YYX7wq_template_0-4_2-3_optts_orca.inp
머리부 일치
[OK]   OptTS 머리부

===== 8. smoke 결과 검사 =====
[PASS] /gpfs/tmp_cpu2/yeseo1ee/d1/d1_scratch/jobs/S0
    g1_identity                  0.000e+00 ≤ 1e-06  ok
    g2_sum6_minus_bond           1.086e-02 ≤ 0.11  ok
    g3_channel_closure           1.086e-02 ≤ 0.11  ok
    g_bond_reference             9.410e-09 ≤ 0.02  ok
    g_audit_no_problems          ok
    g_uniform_orca611_smd_water  ok
[OK]   게이트
[OK]   /gpfs/tmp_cpu2/yeseo1ee/d1/d1_scratch/jobs/S0

1 / 1 통과
[OK]   입력 문구(SMD 3회)

===== 9. 코어 수와 기록 (SPEC_D1_FIX1 §6) =====
  ORCA 입력 22개 · %pal 없는 것 ['sp/frag1_dist.inp', 'sp/frag1_rel.inp', 'sp/frag2_dist.inp', 'sp/frag2_rel.inp'] · nprocs 값 [8]
  (참고) ORCA 가 EDA 안에서 쓴 조각 입력의 %pal: {'sp/eda_frag1.inp': True, 'sp/eda_frag2.inp': True}
[OK]   %pal 이 없는 ORCA 입력은 sp/frag*.inp 4개뿐
[OK]   timing.tsv 에 여섯 단계 행 (ts stereo ref inputs sp label)
[OK]   attempts.tsv 6줄

## S0 PASS
