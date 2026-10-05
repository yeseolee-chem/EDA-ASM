# S0_REPORT — 2026-10-05T19:42:52+0900  host node1529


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
[FAIL] 환경 검증
  matplotlib 3.9.4 · backend Agg
[OK]   import matplotlib (autodE 가 경로 그림을 그릴 때 쓴다)
[OK]   코어 수 SLURM_CPUS_PER_TASK=8 = cpus_per_task
  python /home01/e1977a01/d1_env/venv/bin/python3 · 노드 node1529 · TMPDIR /var/tmp/pbs.24044413.pbs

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
{'quad': (0, 1, 3, 4), 'phi0': -180.0, 'n_points': 60, 'rotatable': False, 'end_diff': 0.007806217856719493, 'max_bias': 8.391495943803617, 'barrier': 38.003668024841424}
XTB_SCAN_FORMAT PASS
[OK]   xtb 출력 형식

===== 5. Si 원소 표 (스펙 §4.4) =====
label_true/scripts/_common.py: Z 에 Si 14 없음
/home01/e1977a01/d1_env/EDA-ASM/analysis/otfm_train/_frag_align.py: COV 표에 Si 없음 (grep 로 발견)
[FAIL] Si 원소 표

===== 6. smoke chain (가장 작은 반응 하나, 빈 폴더에서) =====
/home01/e1977a01/d1_env/EDA-ASM/D1_build/d1_autode_pilot/pilot_env.sh: line 6: null: No such file or directory
/home01/e1977a01/d1_env/EDA-ASM/D1_build/d1_autode_pilot/pilot_env.sh: line 7: conda: command not found
[19:54:13] S0 ts 시작
[S0] ts: start 2026-10-05T19:54:13+0900 on node1529
S0: TS ok  imag=-438.8952866937853  d_form=['2.175', '2.482']  dE‡(sp)=9.570120073418014  config TS/reactant=/  wall=0.54 h
[S0] ts: done
[20:26:59] S0 ts 완료
[20:26:59] S0 stereo 시작
[S0] stereo: start 2026-10-05T20:27:00+0900 on node1529
S0: stereo ok (0 centres, matched as requested)
[S0] stereo: done
[20:27:05] S0 stereo 완료
[20:27:05] S0 ref 시작
[S0] ref: start 2026-10-05T20:27:05+0900 on node1529
S0: ref ok  source=coley_port alt_used=0  port: frozen=0 to_run=False use_alt=False (xtb gate: dE_xtb -0.001 >= -0.1 kcal/mol)
[S0] ref: done
[20:36:07] S0 ref 완료
[20:36:07] S0 inputs 시작
[S0] inputs: start 2026-10-05T20:36:07+0900 on node1529
S0: 5 inputs written (q1=0, q2=0, n_f1=4, n_f2=6, d_form=2.175/2.482, alt_used=0)
[S0] inputs: done
[20:36:13] S0 inputs 완료
[20:36:13] S0 sp: /scratch 폴더를 노드 로컬로 옮김 (7 항목)
[20:36:13] S0 sp 시작
[S0] sp: start 2026-10-05T20:36:13+0900 on node1529
[S0] sp: no done marker (rc=0) — see log; a crash without .fail_sp is retried on resubmit
[20:40:36] S0 sp: 결과를 /scratch 로 되돌림 (63 파일)
[20:40:36] S0 sp 완료
[20:40:36] S0 label 시작
[S0] label: start 2026-10-05T20:40:36+0900 on node1529
S0: label ok  barrier=9.50 d1=16.79 d2=2.99 elst=-32.61 pauli=63.12 oi=-33.77 disp=-3.73 cpcm=0.24 cds=-3.51
[S0] label: done
[20:40:42] S0 label 완료
[20:40:42] S0 사슬 완료
[OK]   smoke 사슬 완주

===== 7. OptTS 입력 머리부 (스펙 §5) =====
ts/S0/transition_states/TS_YYX7wq_ll_ad_0-4_2-3_optts_orca.inp
머리부 일치
[OK]   OptTS 머리부

===== 8. smoke 결과 검사 =====
[PASS] /scratch/e1977a01/d1_scratch/jobs/S0
    g1_identity                  3.553e-15 ≤ 1e-06  ok
    g2_sum6_minus_bond           1.078e-02 ≤ 0.11  ok
    g3_channel_closure           1.078e-02 ≤ 0.11  ok
    g_bond_reference             2.635e-08 ≤ 0.02  ok
    g_audit_no_problems          ok
    g_uniform_orca611_smd_water  ok
[OK]   게이트
[OK]   /scratch/e1977a01/d1_scratch/jobs/S0

1 / 1 통과
[OK]   입력 문구(SMD 3회)

===== 9. 코어 수와 기록 (SPEC_D1_FIX1 §6) =====
  ORCA 입력 21개 · %pal 없는 것 ['sp/frag1_dist.inp', 'sp/frag1_rel.inp', 'sp/frag2_dist.inp', 'sp/frag2_rel.inp'] · nprocs 값 [8]
  (참고) ORCA 가 EDA 안에서 쓴 조각 입력의 %pal: {'sp/eda_frag1.inp': True, 'sp/eda_frag2.inp': True}
[OK]   %pal 이 없는 ORCA 입력은 sp/frag*.inp 4개뿐
[OK]   timing.tsv 에 여섯 단계 행 (ts stereo ref inputs sp label)
[OK]   attempts.tsv 6줄

## S0 FAIL — 실패 2 건. 파일럿을 시작하지 않는다.
