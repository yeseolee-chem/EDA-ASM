# S0_REPORT — 2026-10-05T19:37:49+0900  host node1372


===== 1. 버전 =====
== 검증
  rdkit      2024.03.2
  networkx   3.2.1
  numpy      2.0.2
  pandas     2.3.2
  yaml       6.0.3
  scipy      1.13.1
  autodE     1.4.5
Traceback (most recent call last):
  File "<stdin>", line 13, in <module>
  File "/apps/applications/PYTHON/3.9.5/lib/python3.9/importlib/__init__.py", line 127, in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
  File "<frozen importlib._bootstrap>", line 1030, in _gcd_import
  File "<frozen importlib._bootstrap>", line 1007, in _find_and_load
  File "<frozen importlib._bootstrap>", line 984, in _find_and_load_unlocked
ModuleNotFoundError: No module named 'autode.ext.cconf_gen'
[FAIL] 환경 검증
  matplotlib 3.9.4 · backend Agg
[OK]   import matplotlib (autodE 가 경로 그림을 그릴 때 쓴다)
[OK]   코어 수 SLURM_CPUS_PER_TASK=8 = cpus_per_task
  python /home01/e1977a01/d1_env/venv/bin/python3 · 노드 node1372 · TMPDIR /var/tmp/pbs.24044382.pbs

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
