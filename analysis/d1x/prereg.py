#!/usr/bin/env python3
"""prereg.py — D1X Phase G (docs/specs/D1X.md 4): results/PREREG_D1X.md + results/prereg_d1x.json, written BEFORE any
submission and committed. sample.py (install / topup / check) and jobs/submit.sh refuse to run (exit 3) unless both files
are at HEAD unchanged and every registered sha256 below still holds.

Registered: seed and the S/T rules with the per-dipole numbers (from $XWORK/S/plan.json), the eval/train split rule, the
reference rule (Phase R), the interim criteria, the "same as D1" list, and sha256 of the code, the interior manifest, the
planned run files and the $XRUN files (all files that differ from $D1RUN plus the run chain itself).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

CODE = ["analysis/d1x/x_common.py", "analysis/d1x/enumerate_interior.py", "analysis/d1x/sample.py", "analysis/d1x/refs_cr.py",
        "analysis/d1x/collect.py", "analysis/d1x/replay_check.py", "analysis/d1x/runtree_edit.py", "analysis/d1x/s0_start.py",
        "analysis/d1x/n5_stereo_test.py", "analysis/d1x/prereg.py", "analysis/d1x/runtree/d1x_verify_only.sh",
        "analysis/d1x/jobs/submit.sh", "analysis/d1x/jobs/submit.slurm", "analysis/d1x/jobs/py.slurm",
        "analysis/d1x/jobs/n_enum.slurm", "analysis/d1x/jobs/k1.slurm", "analysis/d1x/jobs/xrun_setup.slurm",
        "analysis/d1x/jobs/status.slurm", "analysis/d1x/monitor.py", "analysis/d1x/jobs/monitor.slurm",
        "analysis/d1_ladder/refs_q.py", "analysis/d1_ladder/lad_common.py",
        "gnn3/gnn3/channels.py", "gnn3/gnn3/constants.py"]
XRUN_FILES = ["config_run.yaml", "nurion/env.sh", "nurion/worker.pbs", "worker_pool.sh", "run_task.sh", "run_env.sh",
              "pack_job.sh", "d1x_verify_only.sh", "stereo_check.py", "aggregate_run.py", "verify_job.py", "gates.py",
              "method_lines.py", "orca_parse.py", "ledger.py", "fix1_checks.py", "ubai/bin/qsub", "ubai/bin/qstat",
              "ubai/bin/lfs", "ubai/relay.conf", "ubai/quota_base.txt", "tests/test_stereo_check.py",
              "d1x_manifest.csv", "d1x_tasks.csv", "nurion/mpi_btl.txt"]
SW = C.XWORK / "S"
SAME_AS_D1 = [
    "TS 탐색: autodE 1.4.5(e7e71b33), 반응당 1회, IRC 없음, B3LYP-D3(BJ)/def2-SVP RIJCOSX SMD(water), xTB conformer (SPEC_D1_RUN §6.1)",
    "입체 확인: stereo_check.py (§6.2)",
    "기준 구조: make_reference.py (§6.3), 그 뒤 D1LADDER cr2 규칙으로 통일 (Phase R)",
    "입력과 단일점: build_sp_inputs.py, ORCA 6.1.1 B3LYP-D3(BJ)/def2-TZVP SMD(water), 입력 5개·출력 7개, EDA %pal 8 (§6.4–6.5, FIX1)",
    "라벨과 게이트: assemble.py → stage3_parse.parse_one_rxn, G1–G3 + 보조 게이트, 독립 검사 verify_job.py (§7)",
    "인프라 재실행: 1회 규칙 (§9.3, run_task.sh)",
    "원소 표: Si 추가판 (D1 import 경로 $B/home01/d1_env/EDA-ASM)",
    "작업 풀: nurion/worker.pbs → worker_pool.sh → run_task.sh, 반응당 8코어, worker 48 GB, 48 h, SPEED=4 (D1 UBAI 값)",
]


def main():
    plan = C.read_json(SW / "plan.json")
    nrep = C.read_json(C.RES / "N_report.json")
    n5 = C.read_json(C.RES / "N5_report.json")
    exp = C.read_json(C.XWORK / "N_explore" / "explore_summary.json")
    code = {rel: C.sha256(C.REPO / rel) for rel in CODE}
    files = {str(C.RES / "interior_manifest.csv.gz"): C.sha256(C.RES / "interior_manifest.csv.gz")}
    for f in ("d1x_manifest.csv", "d1x_tasks.csv", "n_heavy.tsv", "pi_order.csv.gz", "plan.json"):
        files[str(SW / f)] = C.sha256(SW / f)
    for rel in XRUN_FILES:
        p = C.XRUN / rel
        if p.exists():
            files[str(p)] = C.sha256(p)
    for p in sorted(C.D1_PILOT.glob("*.py")):
        files[str(p)] = C.sha256(p)
    for rel in ("analysis/espley_xtb_repro/fragmenter.py", "analysis/b3lyp_full/build_strategy/graph/fragmenter.py",
                "label_true/scripts/_common.py", "label_true/scripts/stage3_parse.py"):
        files[str(C.D1_EDA / rel)] = C.sha256(C.D1_EDA / rel)
    head = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    reg = dict(
        spec="docs/specs/D1X.md", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), head_before=head,
        seed=C.SEED,
        sampling=dict(order="per dipole: interior rows in job_id order, numpy.random.default_rng([20261203, d_index]).permutation",
                      d_index=C.DIPOLE_INDEX, first_submit=C.FIRST_SUBMIT, target_ok=C.TARGET_OK, cap_factor=C.CAP_FACTOR,
                      allocation="largest remainder of 350 N_d / N and 300 N_d / N (ties: dipole index)",
                      N_d=plan["N_d"], n_d=plan["n_d"], t_d=plan["t_d"], cap_d=plan["cap_d"], N=plan["N"],
                      topup="after every submitted row is finished: k_d = ceil((t_d - ok_d) / max(ok_d / finished_d, 0.3)) next rows "
                            "of pi_d, cumulative <= cap_d; repeat; never skip, never raise the cap; keep ok rows above target",
                      task_file="D1 8 columns; priority = order rank; file order (rank, dipole index); pred_h = make_tasks_all.pred_h",
                      k2_row=plan["k2_row"]),
        split="per dipole, ok rows in pi_d order, alternately eval (1st), train (2nd), ...; label values never looked at; "
              "eval rows are never used for training, tuning or model selection",
        reference=dict(rule="R-1 refs_q.molecule_keys (D4 key, reactot rdkit 2026.03.2); R-2 key in D1 cr2 -> E_min of the key over "
                            "the cr2 rows (post-V), d1/d2/barrier re-assembled by refs_q.assemble, reference xyz = the cr2 "
                            "structure; R-3 otherwise own; R-4 cr field; R-5 own - E_min reported, rows > 0.5 kcal/mol lower listed "
                            "only (they still use E_min)",
                       gates="R-G1 |identity residual| <= 1e-6, G3 residual unchanged <= 1e-9; R-G2 cr2 spread per used key "
                             "<= 0.05 kcal/mol (DECISIONS D-10)"),
        interim=dict(when="finished rows 50, 150, 250, ... (worker env INTERIM_FIRST=50 INTERIM_EVERY=100; FIX1 early check "
                          "at 10 kept as in D1)",
                     stop_if=["same-reason pipeline failures >= 3", "gate failures among produced labels > 2 %",
                              "infra_fail after one rerun > 5 %", "stereo_mismatch among stereo rows > 15 %"],
                     not_stop="ok ratio (reported next to D1's same-core ratio)",
                     d1_ok_same_cores=C.D1_OK_20,
                     how="D1 aggregate_run --interim writes STOP_PENDING with its hits; the monitor applies only the four rules "
                         "above (D1's 70 % ok rule is ignored) and writes $XS/queue/STOP"),
        same_as_d1=SAME_AS_D1,
        gates_before=dict(N1=dict(cells_ok=exp["n1_cells_ok"], rows_ok=exp["n1_rows_ok"], cells=exp["n_cells"], rows=exp["n_rows_d1"]),
                          N2_N4=nrep["gates"], N5=dict(ok=n5["ok"], rows=n5["n_rows"], groups=n5["n_groups"])),
        sha256=dict(code=code, files=files))
    C.write_json(C.RES / "prereg_d1x.json", reg)
    S = plan
    L = ["# PREREG_D1X — D1X 사전 등록 (제출 전 commit)", "",
         f"작성 {reg['at']} · HEAD(등록 직전) `{head}` · 지시서 `docs/specs/D1X.md` 4절", "",
         "## 1. 표본 규칙 (5절)", "",
         f"- seed `{C.SEED}`. 쌍극자 d마다 내부 행을 job_id 순으로 놓고 `numpy.random.default_rng([20261203, d_index]).permutation`으로 순서 π_d (d_index: nitrile oxide 0, azide 1, azomethine ylide 2, nitrone 3, carbonyl ylide 4).",
         "- 첫 제출 n_d와 목표 t_d는 350·N_d/N, 300·N_d/N을 최대 잉여법으로 정수화(동률은 d_index 순). 상한 cap_d = ⌈2.5·t_d⌉.",
         "- 보충: 제출한 행이 모두 끝나면 ok_d < t_d인 쌍극자에 π_d의 다음 k_d = ⌈(t_d − ok_d)/max(ok_d/끝난 수, 0.3)⌉행. 누적이 cap_d에 닿으면 멈추고 부족분을 보고. 순서를 건너뛰거나 상한을 늘리지 않는다. 목표를 넘긴 ok 행도 남긴다.",
         "", "| 쌍극자 | N_d (내부 행) | n_d (첫 제출) | t_d (목표 ok) | cap_d (상한) |", "|---|---|---|---|---|"]
    for d in C.DIPOLE_INDEX:
        L.append(f"| {d} | {S['N_d'][d]:,} | {S['n_d'][d]} | {S['t_d'][d]} | {S['cap_d'][d]} |")
    L += [f"| 합 | {S['N']:,} | {sum(S['n_d'].values())} | {sum(S['t_d'].values())} | {sum(S['cap_d'].values())} |", "",
          f"- 작업 목록: D1과 같은 8열, priority = π_d 순서 번호, 파일 순서 (순서 번호, d_index), pred_h = D1 `make_tasks_all.pred_h`. K-2 행 = `{S['k2_row']}` (nitrile oxide π 1번, M에서 다시 계산하지 않음).",
          "", "## 2. 평가용·학습용 분할 (9-3절)", "",
          "- 쌍극자마다 ok 행을 π_d 순서 번호 순으로 놓고 번갈아 배정한다: 1번째 eval, 2번째 train, 3번째 eval, ….",
          "- 라벨 값을 보지 않는다. **평가용 행은 앞으로 학습·튜닝·모델 선택에 쓰지 않는다.**",
          "", "## 3. 기준 구조 규칙 (8절, DECISIONS D-10)", "",
          "- R-1: 조각 1·2의 분자 key = D1LADDER `refs_q.molecule_keys`(D4), reactot RDKit 2026.03.2.",
          "- R-2: key가 D1 cr2에 있으면 `e_frag{k}_rel_eh` = cr2 행들 중 그 key의 최솟값(Phase V 이후), d1·d2·barrier·잔차는 `refs_q.assemble`(stage3_parse.parse_one_rxn)로 다시 조립, 기준 xyz = cr2가 쓴 구조(geometries/<job>/ 또는 cr2_V_refs/).",
          "- R-3: 없으면 이 run의 기준 구조(src = own). R-4: cr 필드. R-5: 이 run 기준 − E_min 분포, 0.5 kcal/mol 넘게 낮은 행은 목록만(그 행도 E_min 사용).",
          "- 게이트: R-G1 |identity 잔차| ≤ 1e-6, G3 잔차 변화 ≤ 1e-9; R-G2 쓰인 key마다 cr2 값의 퍼짐 ≤ 0.05 kcal/mol.",
          "", "## 4. 중간 점검 (7-3절, DECISIONS D-12)", "",
          "- 끝난 행 50, 150, 250, …에서 D1 `aggregate_run.py --interim` (worker 환경 INTERIM_FIRST=50, INTERIM_EVERY=100; D1의 10행 초기 점검은 그대로 둠).",
          "- STOP(= `$XS/queue/STOP`): 같은 사유 pipeline ≥ 3건, 라벨 게이트 탈락 > 2 %, 1회 재실행 뒤 infra_fail > 5 %, 입체 행 중 stereo_mismatch > 15 %.",
          "- ok 비율은 STOP 사유가 아니다. D1 같은 20 core 비율(" + ", ".join(f"{k} {v}" for k, v in C.D1_OK_20.items()) + ")과 나란히 보고한다.",
          "", "## 5. D1과 같게 유지하는 것 (0-3절)", ""] + [f"- {x}" for x in SAME_AS_D1] + [
          "", "## 6. 등록 전 게이트", "",
          f"- N-1: {exp['n1_cells_ok']:,}/{exp['n_cells']:,} cell, {exp['n1_rows_ok']:,}/{exp['n_rows_d1']:,}행",
          f"- N-2–N-4: " + ", ".join(f"{k} {'통과' if v['ok'] else '실패'}" for k, v in nrep["gates"].items()),
          f"- N-5: {'통과' if n5['ok'] else '실패'} ({n5['n_rows']}행, {n5['n_groups']}묶음)",
          "", "## 7. sha256", "", "`prereg_d1x.json`의 `sha256.code`(저장소 코드)와 `sha256.files`(내부 목록, 계획 파일, `$XRUN` 파일, D1 import 경로 코드). "
          "`sample.py install/topup/check`와 `jobs/submit.sh`는 이 값과 HEAD를 확인하고 다르면 exit 3. `d1x_tasks.csv`는 보충(T_topup.json)으로만 늘어난다."]
    C.write_atomic(C.RES / "PREREG_D1X.md", "\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
