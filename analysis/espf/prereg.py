#!/usr/bin/env python3
"""ESPF Phase G (docs/specs/ESPF.md 4): pre-registration before any R / A job. Copy of analysis/espb/prereg.py.

    python prereg.py write      # results/PREREG_ESPF.md, results/prereg_espf.json, results/COPY.json, results/COPY_DIFF.patch
    python prereg.py check      # the gate below, as a command (exit 3 if not satisfied)

gate() (called by ref_tfam.py / ef_train.py run): PREREG_ESPF.md and prereg_espf.json are tracked in HEAD with no uncommitted
change, and every sha256 registered in prereg_espf.json (ef_common.py, ref_tfam.py, ef_train.py, collect.py, compare.py,
results/P_fits.csv, results/P_report.json, the abl3 pool tables, families.parquet, X46.parquet, P_inner_folds.csv) equals the
file now; else exit 3. `write` needs a passed Phase P.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ef_common as C  # noqa: E402

REGISTERED_CODE = [HERE / n for n in ("ef_common.py", "ref_tfam.py", "ef_train.py", "collect.py", "compare.py")]
COPIES = [("analysis/espb/eb_common.py", "analysis/espf/ef_common.py"), ("analysis/espb/eb_train.py", "analysis/espf/ef_train.py"),
          ("analysis/espb/prep.py", "analysis/espf/prep.py"), ("analysis/espb/s0_start.py", "analysis/espf/s0_start.py"),
          ("analysis/espb/prereg.py", "analysis/espf/prereg.py"), ("analysis/espb/collect.py", "analysis/espf/collect.py"),
          ("analysis/abl3/compare.py", "analysis/espf/compare.py"), ("analysis/abl3/figures.py", "analysis/espf/figures.py"),
          ("analysis/abl3/report.py", "analysis/espf/report.py"), ("analysis/abl3/fake_units.py", "analysis/espf/fake_units.py"),
          ("analysis/espb/jobs/env.sh", "analysis/espf/jobs/env.sh"), ("analysis/espb/jobs/py.slurm", "analysis/espf/jobs/py.slurm"),
          ("analysis/espb/jobs/s0.slurm", "analysis/espf/jobs/s0.slurm")]
ORIGINALS = sorted({o for o, _ in COPIES} | {"analysis/espb/ea_train.py", "analysis/espley_xtb_repro/r6_nn.py", "gnn3/gnn3/metrics.py"})
CHANGES = [("F-1", "E-B 학습 짝 = 기준 짝(split json train 목록, fold당 약 6.7천)", "그 fit의 계열 pool(`$AB/P/fam_train_f<k>.parquet`); 모델별 사용 방식은 0-3", "B0와 같은 학습 짝"),
           ("F-2", "E-A(반응별 절대값) 학습", "다시 학습하지 않음; ESPB unit 그대로, test 짝 예측만 T_fam으로 넓힘", "같은 학습 반복 없음"),
           ("F-3", "대표 선택 점수 = inner val 기준 짝 MAE", "inner val 반응으로 만든 계열 안 모든 짝(V_fam) MAE", "B0의 검증 짝과 같음"),
           ("F-4", "평가 = P_main과 test_all", "P_H와 T_fam", "abl3와 같은 두 집합"),
           ("F-5", "특징 scale = 학습 짝에서", "그 fit의 pool 전체에서", "같은 fit 안의 모든 모델이 같은 scale")]
POOL_USE = [("EB-Ridge", "pool 전체", "선형이라 21만 × 46에서도 바로 풀린다"),
            ("EB-KRR, EB-SVR", "fit마다 pool에서 m = N_fit개 무작위 비복원 추출(`rng([20261202, k, j])`, j = inner 0–3, 최종 4); 한 fit 안에서 모든 모델·타깃이 같은 표본", "m = N은 B0의 epoch당 짝 수이고 ESPB의 학습 짝 수와 거의 같다"),
            ("EB-NN2, EB-NN4", "B0의 epoch 규칙: 매 epoch pool에서 N_fit개를 새로 뽑는다(`rng([20261202, k, j, seed])`, 500 epoch × 1, batch 32, shuffle off)", "B0와 같은 방식, ESPB NN과 같은 step 수"),
            ("S-1", "EB-Ridge를 m = N 표본(최종 fit, j = 4)으로 다시 학습(고른 alpha)", "보고만"),
            ("S-2", "EB-KRR·EB-SVR 고른 칸, 최종 fit만 m = 2N(`rng([20261202, k, 5])`)", "보고만")]
EXCLUDED = [("B0, REF 재학습", "abl3 예측 그대로"), ("E-A 재학습", "F-2"), ("ESPB-REF의 NN 후보 재학습", "비결정적; ESPB 대표는 4개 타깃 모두 EB-SVR"),
            ("XGB, feature 효과와 구조 효과를 나누는 arm", "ESPB 0-3과 같음"), ("이전 결과 삭제", "대체하는 이전 판이 없다"), ("GNN3R2 행", "사용자 결정 2026-12-02: 기준 모델은 B0")]
INTERPRETATION = [("주 비교 8개 모두 \"B0 lower\"", "같은 학습 짝을 줘도 B0가 낮다 → B0의 우위는 학습 짝 차이 때문이 아니다"),
                  ("일부만 \"B0 lower\"", "그 집합·타깃에서만 B0가 낮다고 적는다"),
                  ("\"ESPF lower\"가 하나라도", "그대로 보고한다(STOP 아님). B0가 필요한 이유를 다시 논의해야 한다고 적는다"),
                  ("Δ_ESP < 0 (CI가 0 미만)", "모든 짝 학습의 이득이 Espley-type에도 있다"),
                  ("상호작용 CI가 0을 포함", "이득의 크기가 두 모델에서 다르다고 말할 수 없다")]


def git(*a):
    r = subprocess.run(["git", "-C", str(C.REPO), *a], capture_output=True, text=True)
    return r.returncode, r.stdout


def registered_files():
    """code + the Phase P outputs (P_fits.csv, P_report.json) + the data tables they were made from (spec 4; DEC-23)."""
    return REGISTERED_CODE + [C.P_FITS, C.P_REPORT] + [C.pool_path(kind, k) for k in range(C.N_FOLDS) for kind in ("train", "test")] + [C.FAMILIES, C.X46, C.P_INNER]


def gate() -> None:
    problems = []
    for f in (C.PREREG_MD, C.PREREG_JSON):
        rel = str(f.relative_to(C.REPO))
        if git("ls-files", "--error-unmatch", rel)[0] != 0:
            problems.append(f"{rel} not committed")
        elif git("diff", "--quiet", "HEAD", "--", rel)[0] != 0:
            problems.append(f"{rel} changed after the commit")
    if C.PREREG_JSON.is_file():
        for path, sha in C.read_json(C.PREREG_JSON)["sha256"].items():
            if not Path(path).is_file() or C.sha256(path) != sha:
                problems.append(f"{path} sha256 differs from the registration")
    else:
        problems.append("prereg_espf.json missing")
    if problems:
        print(f"STOP (pre-registration gate): {problems}", file=sys.stderr)
        sys.exit(3)


def copy_records():
    rows, patch = [], []
    for orig, copy in COPIES:
        r = subprocess.run(["git", "-C", str(C.REPO), "diff", "--no-index", "--no-color", "--", orig, copy], capture_output=True, text=True)
        patch.append(r.stdout)
        rows.append(dict(original=orig, copy=copy, original_sha256=C.sha256(C.REPO / orig), copy_sha256=C.sha256(C.REPO / copy),
                         original_in_origin_abl3=git("cat-file", "-e", f"origin/abl3:{orig}")[0] == 0,
                         diff_lines=sum(1 for l in r.stdout.splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---"))))
    C.write_atomic(C.COPY_PATCH, "".join(patch))
    C.write_json(C.COPY_JSON, dict(spec="docs/specs/ESPF.md 2-2 / 2-3", written=time.strftime("%Y-%m-%d %H:%M:%S"),
                                   originals={p: C.sha256(C.REPO / p) for p in ORIGINALS}, files=rows, patch_sha256=C.sha256(C.COPY_PATCH)))
    return rows


def md(shas, copies, p) -> str:
    fs = p.get("fits_summary", {})
    L = ["# ESPF 사전 등록 (Phase G)", "",
         f"- 지시서: `docs/specs/ESPF.md` · 작성 {time.strftime('%Y-%m-%d %H:%M:%S')} · R·A 제출 전에 commit한다.",
         "- `ref_tfam.py`·`ef_train.py`는 이 파일과 `prereg_espf.json`이 HEAD에 commit되어 있고, json에 적힌 sha256이 현재 파일과 같을 때만 돈다(`prereg.gate`).",
         "- 기준 모델은 B0(abl3). GNN3R2는 어떤 표·그림에도 넣지 않는다.", "",
         "## 1. ESPB에서 바꾸는 점 (0-2)", "", "| # | ESPB | ESPF | 이유 |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in CHANGES]
    L += ["", "## 2. 모델별 pool 사용 방식 (0-3)", "", "| 모델 | 학습 짝 | 근거 |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in POOL_USE]
    L += ["", f"- NN tune(Hyperband, seed 23): 학습 = inner fold 0 pool의 고정 표본(= 커널 표본 (k, 0)), validation = 그 V_fam에서 무작위 {C.TUNE_VAL_N:,}짝(`rng([20261202, k, 0, 99])`). "
          "cv: inner fold 4개, epoch 재추출, 점수 = V_fam 전체 MAE. final: seed 22, 23, 14, 1, 2, epoch 재추출, 예측 = 5개 평균.",
          "- 짝 순서 뒤집기는 하지 않는다(E-B 모델은 구조적으로 반대칭). 점수·예측은 20,000짝씩 끊어 계산한다.",
          "- 그 밖은 ESPB와 같다: feature ESPLEY46, GNN3R2 core 5-fold, inner GroupKFold(4, core) = `results/P_inner_folds.csv`, 모델 5종, grid(Ridge 8 · KRR 384 · SVR 768 칸, NN Hyperband `r6_nn.HB`), 전처리 `Scale`, seed(튜닝 23, cv 22, 최종 22·23·14·1·2), gate M-1 ≤ 1e-6.", "",
          "## 3. 하지 않는 것 (0-4)", "", "| 항목 | 이유 |", "|---|---|"] + [f"| {a} | {b} |" for a, b in EXCLUDED]
    L += ["", "## 4. 대표 선택 규칙 (7-2, test 점수 미사용)", "",
          "- 후보: 타깃마다 ESPF-EA-{Ridge, KRR, SVR, NN2, NN4} + ESPF-EB-{Ridge, KRR, SVR, NN2, NN4} = 10개.",
          "- 점수 = outer fold k마다 inner fold 4개의 V_fam MAE 평균 → 5 fold 평균. E-A는 `$EB/units/EA`의 inner OOF 반응 예측으로 V_fam 짝 차를 만들어 계산, E-B는 unit json의 고른 칸 V_fam MAE(NN은 cv 단계).",
          "- 고르기 = 점수 최저. 동률이면 EA → EB, Ridge → KRR → SVR → NN2 → NN4 순서의 앞 것. `C_selection.csv`를 test 예측을 열기 전에 쓴다(C-4).", "",
          "## 5. 비교 (8)", "",
          f"- E-0: 같은 함수(`gnn3.metrics.bootstrap_mae_difference`, core bootstrap {C.BOOT_N}번, seed {C.BOOT_SEED})로 다시 계산한 B0·REF의 P_H MAE와 T_fam MAE·d·CI = abl3 `E_primary.csv`·`E_secondary.csv`(≤ 1e-9).",
          "- **주 비교(확증):** ESPF 대 B0, 집합 {P_H, T_fam} × 타깃 4개 = 8개 검정. d = MAE(ESPF) − MAE(B0), 95 % CI, r = d / MAE(B0)와 CI(같은 재추출), 양측 p. **Holm 보정 = 8개 전체.** "
          "한 줄 해석 = Holm p < 0.05와 d의 부호(\"B0 lower\" / \"ESPF lower\" / \"차이 없음\").",
          "- **보조(설명용):** 2×2 표 {B0, REF, ESPF, ESPB-REF} × {P_H, T_fam} × 타깃 4개; Δ_GNN = MAE(B0) − MAE(REF), Δ_ESP = MAE(ESPF) − MAE(ESPB-REF), 상호작용 = Δ_ESP − Δ_GNN(같은 core 재표본); "
          "P_H 위치별·series별·para, T_fam series별; 0 예측 MAE와 개선율; 후보 표(ESPF 10 + ESPB 8); 민감도 S-1·S-2; 이행성 위반(abl3 X-2와 같은 셋). Holm은 묶음마다 따로.", "",
          "| 결과 | 읽는 법 |", "|---|---|"] + [f"| {a} | {b} |" for a, b in INTERPRETATION]
    L += ["", "## 6. Phase P 통과값", "",
          f"- P-1 … P-5, P-7 통과: {p.get('all_pass')}; fit별 (N_fit, pool 행, 표본 m, V_fam 행): " + ", ".join(f"{k}: ({v['n_fit']}, {v['m_pool']}, {v['m_sample']}, {v['n_vfam']})" for k, v in fs.items()), "",
          "## 7. 등록 파일 sha256", "", "| 파일 | sha256 |", "|---|---|"]
    L += [f"| `{Path(f).relative_to(C.REPO) if str(f).startswith(str(C.REPO)) else f}` | `{s}` |" for f, s in shas.items()]
    L += ["", "## 8. 복사 기록 (2-2, 2-3)", "", "| 원본 | 사본 | 원본 sha256 | 사본 sha256 | 바뀐 줄 |", "|---|---|---|---|---|"]
    L += [f"| `{c['original']}` | `{c['copy']}` | `{c['original_sha256'][:12]}…` | `{c['copy_sha256'][:12]}…` | {c['diff_lines']} |" for c in copies]
    L += ["", "diff 전체: `results/COPY_DIFF.patch`. 결정·편차: `results/DECISIONS.md`.", ""]
    return "\n".join(L)


def cmd_write() -> int:
    p = C.read_json(C.P_REPORT) if C.P_REPORT.is_file() else {}
    if not p.get("gates") or p.get("stop", True) or not p.get("outputs"):
        print("STOP: Phase P did not pass its stop gates (results/P_report.json)", file=sys.stderr)
        return 3
    copies = copy_records()
    shas = {str(f): C.sha256(f) for f in registered_files()}
    rec = dict(spec="docs/specs/ESPF.md 4", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               changes=[dict(id=a, espb=b, espf=c, why=d) for a, b, c, d in CHANGES], pool_use=[dict(model=a, pairs=b, why=c) for a, b, c in POOL_USE],
               excluded=[dict(item=a, why=b) for a, b in EXCLUDED],
               rules=dict(sample_seed=C.SAMPLE_SEED, final_j=C.FINAL_J, s2_j=C.S2_J, tune_val=[C.TUNE_VAL_N, C.TUNE_VAL_TAG], chunk=C.CHUNK,
                          nn_epochs=C.NN_EPOCHS, nn_batch=C.NN_BATCH, flip=False, scale="whole pool of the fit"),
               same_as_espb=dict(features="ESPLEY46", folds="GNN3R2 core 5-fold", inner="GroupKFold(4, core) = P_inner_folds.csv", models=C.MODELS,
                                 grid=dict(Ridge=C.EB_RIDGE_ALPHA, KRR_alpha=C.EB_KRR_ALPHA, gammas=C.GAMMAS, SVR_C=C.SVR_C, SVR_eps=C.SVR_EPS, cells=dict(Ridge=8, KRR=384, SVR=768)),
                                 seeds=dict(tune=C.TUNE_SEED, cv=C.CV_SEED, final=list(C.NN_FINAL_SEEDS)), antisym_tol=C.ANTISYM_TOL, antisym_n=C.ANTISYM_N),
               selection=dict(candidates=[f"ESPF-{a}-{m}" for a in ("EA", "EB") for m in C.MODELS], score="mean over 5 outer folds of the mean over 4 inner folds of the V_fam MAE",
                              tie_order="EA, EB; Ridge, KRR, SVR, NN2, NN4", order_enforced="C_selection.csv before test rows"),
               primary=dict(sets=["P_H", "T_fam"], targets=C.CHANNELS, statistic="MAE(ESPF) - MAE(B0)", relative="d / MAE(B0), CI from the same resamples",
                            test="gnn3.metrics.bootstrap_mae_difference, core bootstrap", n=C.BOOT_N, seed=C.BOOT_SEED, holm="all 8 tests",
                            reading="Holm p < 0.05 & d > 0 -> B0 lower; Holm p < 0.05 & d < 0 -> ESPF lower; else 차이 없음"),
               secondary=dict(two_by_two=["B0", "REF", "ESPF", "ESPB-REF"], effects=["Delta_GNN = MAE(B0) - MAE(REF)", "Delta_ESP = MAE(ESPF) - MAE(ESPB-REF)", "interaction = Delta_ESP - Delta_GNN"],
                              paired_bootstrap="same core resamples", subsets=["P_H pos p/m/o/direct", "P_H series R1/R2", "P_H para", "T_fam series"],
                              zero_predictor=True, candidates=True, sensitivity=["S-1", "S-2"], consistency=dict(triplets=C.X_TRIPLETS, seed=C.X_SEED)),
               interpretation=[dict(result=a, reading=b) for a, b in INTERPRETATION],
               p_gates={k: v["ok"] for k, v in p["gates"].items()}, p_all_pass=bool(p.get("all_pass")), p_report_sha256=C.sha256(C.P_REPORT),
               fits=p.get("fits_summary"), sha256=shas, copies=copies)
    C.write_json(C.PREREG_JSON, rec)
    C.write_atomic(C.PREREG_MD, md(shas, copies, p))
    print(json.dumps(dict(written=[str(C.PREREG_MD), str(C.PREREG_JSON)], n_registered=len(shas)), indent=1))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["write"]:
        sys.exit(cmd_write())
    if a == ["check"]:
        gate()
        print("pre-registration gate: ok")
        sys.exit(0)
    raise SystemExit(__doc__)
