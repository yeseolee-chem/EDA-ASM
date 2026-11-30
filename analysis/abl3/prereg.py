#!/usr/bin/env python3
"""ABL3 Phase G (docs/specs/ABL3.md 6): pre-registration before any training job. Copy of analysis/imp3/prereg.py.

    python prereg.py write      # results/PREREG_ABL3.md, results/prereg_abl3.json, results/COPY.json, results/COPY_DIFF.patch
    python prereg.py check      # the gate below, as a command (exit 3 if not satisfied)

gate() (called by train_unit.py): PREREG_ABL3.md and prereg_abl3.json are tracked in HEAD with no uncommitted change, and
every sha256 registered in prereg_abl3.json (ab_common.py, ab_models.py, ab_training.py, train_unit.py, consistency.py,
collect.py, compare.py and the Phase P outputs) equals the file now; else exit 3. `write` needs a passed Phase P.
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
import ab_common as C  # noqa: E402

REGISTERED_CODE = [HERE / n for n in ("ab_common.py", "ab_models.py", "ab_training.py", "train_unit.py", "consistency.py", "collect.py", "compare.py")]
COPIES = [("analysis/imp3/im_training.py", "analysis/abl3/ab_training.py"), ("analysis/imp3/im_common.py", "analysis/abl3/ab_common.py"),
          ("analysis/imp3/train_unit.py", "analysis/abl3/train_unit.py"), ("analysis/imp3/prep.py", "analysis/abl3/prep.py"),
          ("analysis/imp3/prereg.py", "analysis/abl3/prereg.py"), ("analysis/imp3/s0_start.py", "analysis/abl3/s0_start.py"),
          ("analysis/imp3/collect.py", "analysis/abl3/collect.py"), ("analysis/imp3/compare.py", "analysis/abl3/compare.py"),
          ("analysis/imp3/figures.py", "analysis/abl3/figures.py"), ("analysis/imp3/report.py", "analysis/abl3/report.py"),
          ("analysis/imp3/fake_units.py", "analysis/abl3/fake_units.py"), ("analysis/imp3/jobs/run.slurm", "analysis/abl3/jobs/run.slurm"),
          ("analysis/imp3/jobs/py.slurm", "analysis/abl3/jobs/py.slurm"), ("analysis/imp3/jobs/env.sh", "analysis/abl3/jobs/env.sh"),
          ("analysis/imp3/jobs/s0.slurm", "analysis/abl3/jobs/s0.slurm")]
ORIGINALS = sorted({o for o, _ in COPIES} | {"gnn3/gnn3/training.py", "gnn3/gnn3/model.py", "gnn3/gnn3/data.py", "gnn3/gnn3/constants.py",
                                            "gnn3/gnn3/metrics.py", "analysis/imp3/eq_model.py"})
EXCLUDED = [("새 DFT · xTB 계산", "필요 없다"), ("두 가지 이상을 함께 바꾼 arm", "한 번에 하나만 바꾼다"),
            ("grid · 최적화 규칙 변경", "GNN3R2와 같게 둔다(gnn3/gnn3/constants.py); G · A0G만 폭 2칸"),
            ("골격(core) 전체를 한 묶음으로 하는 짝", "계열 안에서만 만든다"), ("core 분할 변경", "GNN3R2 5-fold 그대로"),
            ("ESPB baseline 다시 학습", "범위 밖"), ("IMP3 코드 · 결과 수정, 이전 결과 삭제", "IMP3는 사전 등록된 실험")]
CHANGES = [("U-1", "`train_one_fit(..., loss_fn=identity_penalty_loss)`"),
           ("U-2", "`train_one_fit(..., swap=True)`; False면 `rng.permutation` · `rng.random`을 같은 순서로 부르되 뽑은 값을 쓰지 않는다"),
           ("U-3", "`run_unit(..., require_antisymmetry=True)`; False면 M-1 값만 기록(PLAIN, PLAINFLIP)"),
           ("U-4", "모델을 만든 직후 `set_target_scale`이 있으면 `model.set_target_scale(target_scale)`"),
           ("U-5", "`pair_pool` / `pool_builder`: 5-3 epoch 규칙(`rng.choice(m, size=min(N, m), replace=False)` → `permutation` → `random`), 타깃 scale = pool 열별 std(ddof 0)"),
           ("U-6", "`validation_pool`(V_fam), `test_pool`(fam_test 모든 짝)"),
           ("U-7", "`predict_pairs_fast`: 반응 256개씩 `encode_reactions`, 짝마다 `pair_output`"),
           ("U-8", "`check_no_leak_pool`: 특징 통계 · 타깃 scale 재계산 일치, 검증 · test 반응 ∉ 학습 반응, pool 반응 ⊆ 학습 반응"),
           ("U-9", "`CODE_VERSION = \"abl3-2\"`; `UnitSettings`에 swap, head, outputs, loss, pairs, pool_sha256, tune_seed, seeds; `CODE_FILES = (ab_training.py, ab_models.py)`")]


def git(*a):
    r = subprocess.run(["git", "-C", str(C.REPO), *a], capture_output=True, text=True)
    return r.returncode, r.stdout


def registered_files() -> list[Path]:
    return REGISTERED_CODE + C.p_outputs()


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
        problems.append("prereg_abl3.json missing")
    if problems:
        print(f"STOP (pre-registration gate): {problems}", file=sys.stderr)
        sys.exit(3)


def copy_records():
    rows, patch = [], []
    for orig, copy in COPIES:
        r = subprocess.run(["git", "-C", str(C.REPO), "diff", "--no-index", "--no-color", "--", orig, copy], capture_output=True, text=True)
        patch.append(r.stdout)
        rows.append(dict(original=orig, copy=copy, original_sha256=C.sha256(C.REPO / orig), copy_sha256=C.sha256(C.REPO / copy),
                         original_in_origin_imp3=git("cat-file", "-e", f"origin/imp3:{orig}")[0] == 0,
                         diff_lines=sum(1 for l in r.stdout.splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---"))))
    C.write_atomic(C.COPY_PATCH, "".join(patch))
    C.write_json(C.COPY_JSON, dict(spec="docs/specs/ABL3.md 1 (마지막 줄), 2-1", written=time.strftime("%Y-%m-%d %H:%M:%S"),
                                   originals={p: C.sha256(C.REPO / p) for p in ORIGINALS}, files=rows, patch_sha256=C.sha256(C.COPY_PATCH)))
    return rows


def md(shas, copies, p) -> str:
    g, fam = p["gates"], p["families"]
    L = ["# ABL3 사전 등록 (Phase G)", "",
         f"- 지시서: `docs/specs/ABL3.md` · 작성 {time.strftime('%Y-%m-%d %H:%M:%S')} · 학습(R0 · B0 · arm 11개) 제출 전에 commit한다.",
         "- `train_unit.py`는 이 파일과 `prereg_abl3.json`이 HEAD에 commit되어 있고, json에 적힌 sha256이 현재 파일과 같을 때만 "
         "돈다(`prereg.gate`). 사전 등록 뒤 코드를 고치면 다시 등록하고 `DECISIONS.md`에 적는다.", "",
         "## 1. 사용자 결정 (0-1), arm (0-2), 하지 않는 것 (0-5)", "",
         "1. 기준 반응을 두지 않는다: 같은 계열 안의 모든 반응이 서로 짝이 되어 학습한다(반응 8,594개 모두).",
         "2. 출력은 3개(strain, inter, solv); barrier = 세 출력의 합. 네 번째 출력과 L_id는 없다.",
         "3. loss는 B안: 세 채널의 L1 + 합(= barrier)의 L1.", "4. 이 모델(B0)을 기준으로 ablation을 모두 한다.", "",
         "| 묶음 | arm | B0에서 바꾸는 것 하나 |", "|---|---|---|"]
    L += [f"| {v['group']} | {a} | {v['changed']} |" for a, v in C.ARM_CONFIG.items()]
    L += ["", "참고 행: GNN3R2(기준 짝 + 4출력)의 CV 예측을 표에 함께 싣는다(재학습 없음).", "",
          "| 하지 않는 것 | 이유 |", "|---|---|"] + [f"| {a} | {b} |" for a, b in EXCLUDED]
    L += ["", "## 2. 학습 규칙 (3), 모델 (4), pool (5)", "",
          "- GNN3R2와 같게: g2r 토큰(29) + 전역 특성 182, core 5-fold `T1__f<k>.json`(어느 반응이 학습 · 검증 · test인지 읽는 데만), "
          "AdamW lr 1e-3 · wd 1e-4 · cosine T_max 300 · dropout 0.1 · batch 64, grid L ∈ {4, 6} × W ∈ {64, 128}(G · A0G는 W 2칸), "
          "inner 검증 early stopping(patience 30, 동률은 앞 칸, 발산 칸은 IMP3 DEC-18), 최종 seed 5개 best_epoch 학습 · 예측 = 평균, "
          "특징 표준화 = 그 fit의 학습 반응.",
          "- B0: 학습 짝 = 그 fit의 학습 반응으로 만든 계열 안 모든 짝(pool); epoch마다 학습 반응 수만큼 뽑음(5-3); 타깃 4열 = strain, inter, "
          "solv, 합; 타깃 scale = pool 열별 std(ddof 0, 평균 빼지 않음); 출력 3개 + `SumBarrier`; loss = `identity_penalty_loss`(벌점 0); "
          "검증 = V_fam(inner 검증 반응의 계열 안 모든 짝), 지표 = 4열 표준화 MAE 평균; 순서 뒤집기 있음.",
          "- `ab_training.py` = `analysis/imp3/im_training.py` 사본 + U-1 … U-9:", ""]
    L += [f"  - {k}: {v}" for k, v in CHANGES]
    L += ["", "- 모델(`ab_models.py`): 인코더 = `gnn3.model.GNNPairModel`; r = [원자 합 ‖ attention pool ‖ Linear(182 → W)] (3W); 머리 h = "
          "make_mlp(6W, 2W, n_out, dropout, 2); f(a, b) = ½[h(r_a, r_b) − h(r_b, r_a)]. `SumBarrier`: 4열 = Σ_c o_c s_c / s_4 (Y4 제외 모든 arm). "
          "G: r = Linear(182 → W)만, 머리 make_mlp(2W, 2W, 3). A0G: 층 0개. A: n_global 0 (2W). PLAIN/PLAINFLIP: f = h(r_a, r_b). "
          "DIFF: f = g(r_a) − g(r_b), g = make_mlp(3W, 2W, 3). Y4: GNNPairModel(n_outputs 4), SumBarrier 없음.",
          "- loss: Y3 = 세 채널 L1; Y4 = identity_penalty_loss(λ 0.1 벌점 살아 있음); 그 밖 = identity_penalty_loss(벌점 0). early stopping 지표는 모든 arm에서 4열 표준화 MAE 평균.", "",
          "| arm | 안쪽 | SumBarrier | grid | swap | 반대칭 검사 | loss | 학습 짝 | seed 오프셋 |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {a} | {v['inner']} | {v['sum']} | {len(C.grid_of(a))}칸 | {v['swap']} | {v['antisym']} | {v['loss']} | {v['pairs']} | +{v['seed']} |"
          for a, v in C.ARM_CONFIG.items()]
    L += ["", "- REF: 매 epoch 그 fit의 기준 짝을 `iterate_training_batches`로 한 번; 타깃 scale은 기준 짝(GNN3R2 방식); 검증(V_fam) · test 예측은 다른 arm과 같다.",
          "- pool(5-2): 계열 키 (dipole, skeleton, series, cfg, orient, face, c3); 계열마다 집합 안 반응을 rxn_id 오름차순으로 모든 (a, b), a < b; "
          "계열 합쳐 중복 제거; 타깃 = P_reactions 값(a) − 값(b). fit의 pool = 두 반응이 모두 그 fit의 학습 반응인 행; V_fam = 모두 inner 검증 반응인 행.",
          f"- P 통과값: 계열 {fam['n_families']}개(기대 {fam['want']}), 전체 짝 {fam['n_all_pairs']:,}(기대 {fam['want_all_pairs']:,}), "
          f"두 계열에 드는 반응 {fam['n_reactions_in_two_families']}개; P-2 fold별 (학습 pool, test pool) "
          f"{ {k: (v['n_train_pool'], v['n_test_pool']) for k, v in g['P-2']['per_fold'].items()} } (기대값 일치 {g['P-2']['matches_expected']}); "
          f"P-3 ref 짝 { {k: v['n_test_pairs_with_ref'] for k, v in g['P-3']['per_fold'].items()} }; "
          f"P-4 max abs 차 {max(max(v['max_abs_train'], v['max_abs_test']) for v in g['P-4']['per_fold'].values()):.1e}; "
          f"P-5 걸친 행 {sum(v['crossing_rows'] for v in g['P-5']['per_fold'].values())}.", "",
          "## 3. R0 · 자체 검사 · 학습 gate (7)", "",
          "- R0 `CTRL__f4`: R0-1 칸 6×64 · best_epoch 18, R0-2 max abs Δyhat ≤ 1e-6 (아니면 R0-3 MAE 차 ≤ 0.005, 실패 → 전체 중단).",
          "- C-1 … C-8 (CPU float64, 학습 전): 반대칭 1e-9(PLAIN 제외), DIFF 이행성 1e-9, SumBarrier 합 1e-9 + scale 전 forward 오류, G/A/A0G 불변, "
          "swap=False 순서 동일 · 뒤집힘 없음, PLAIN 비반대칭 ≥ 1e-6, predict_pairs_fast = forward 1e-9, pool scale = 따로 계산한 std 1e-12.",
          "- A-1 누출(U-8; REF는 원래 `check_no_leak` + 반응 수준 검사) · NaN 없음 · 최종 pool = fam_train 전체 · test pool 반응 = fold test 반응; "
          "A-2 M-1(test pool 200짝, 필수 arm); A-3 SumBarrier arm |barrier − Σ| ≤ 1e-4; A-4 행 수 = test pool × 4. 실패 → 그 arm 중단(B0는 전체 중단).", "",
          "## 4. Phase X 측정 (8)", "",
          "- X-1 반대칭 위반: test pool 모든 짝 |f(a,b) + f(b,a)|, test 반응마다 |f(a,a)|: 평균 · p95 · 최대(kcal/mol). PLAIN · PLAINFLIP 외 arm은 ≤ 1e-4.",
          f"- X-2 이행성 위반: 같은 계열 test 반응 x < y < z, v = |f(x,z) − f(x,y) − f(y,z)|, fold마다 무작위 {C.X_TRIPLETS:,}조(seed {C.X_SEED} + k; 모자라면 전부): 평균 · p95. DIFF는 ≤ 1e-4.",
          "- 측정값은 unit이 저장한 최종 5개 네트워크 평균의 예측(yhat, yhat_rev = f(b,a), self_mean = f(a,a))으로 계산한다(DECISIONS).", "",
          "## 5. 주 비교와 판정 (9-2), 해석 표 (9-3)", "",
          f"- 집합 P_main(H 기준 짝 {C.P_MAIN_N:,}개, core {C.P_MAIN_CORES}개), 위치 all, 타깃 4개. d = MAE(arm) − MAE(B0), "
          f"`gnn3.metrics.bootstrap_mae_difference`(core bootstrap {C.BOOT_N}번, seed {C.BOOT_SEED}) 95 % CI와 양측 p. "
          "상대 차 r = d / MAE(B0), CI는 같은 재추출의 (MAE_arm* − MAE_B0*) / MAE_B0*. Holm = arm마다 타깃 4개.",
          "- 타깃 판정: d > 0 ∧ Holm p < 0.05 → \"B0가 낫다\"; d < 0 ∧ Holm p < 0.05 → \"arm이 낫다\"; 그 밖 → \"차이 없음\".",
          f"- arm 판정: 타깃 4개 모두 r의 95 % 상한 ≤ +{100 * C.EQUIVALENT_MARGIN:.0f} % → \"동등\"; 그 밖 → \"B0가 필요\".",
          f"- 흔들림: B0S의 r 95 % 구간이 어느 타깃에서든 ±{100 * C.EQUIVALENT_MARGIN:.0f} %를 벗어나면 보고서 맨 앞에 적고 arm 판정에 \"판정 보류\"를 함께 표시.",
          "- E-0: GNN3R2 CV 예측을 같은 코드로 다시 채점한 표 = `analysis/gnn3r2/results/eval/metrics.csv` (≤ 1e-12). C-1 짝 집합 · fold = GNN3R2(8,175), "
          "C-2 y = channel_truth(1e-9), C-3 NaN 없음.", "",
          "| arm 판정 | 결론 문장 |", "|---|---|"]
    L += [f"| {a.replace('|', ' ')} {v.replace('|', ' / ')} | {s} |" for a, v, s in C.INTERPRETATION]
    L += ["", "- 보조(설명용): T_fam(C_fam 모든 짝, core bootstrap, 큰 계열이 짝 수로 더 무겁게 들어감), test_all, P_main para, 위치 p/m/o/direct, series R1/R2, "
          "anchor 짝; 0 예측 MAE와 개선율; 수축 기울기; r · 부호 정확도; para top-1/top-3; GNN3R2 행(판정 없음); X-1 · X-2; 계산 비용.", "",
          "## 6. 등록 파일 sha256", "", "| 파일 | sha256 |", "|---|---|"]
    L += [f"| `{Path(p).relative_to(C.REPO) if str(p).startswith(str(C.REPO)) else p}` | `{s}` |" for p, s in shas.items()]
    L += ["", "## 7. 복사 기록 (2-1)", "", "| 원본 | 사본 | 원본 sha256 | 사본 sha256 | 바뀐 줄 |", "|---|---|---|---|---|"]
    L += [f"| `{c['original']}` | `{c['copy']}` | `{c['original_sha256'][:12]}…` | `{c['copy_sha256'][:12]}…` | {c['diff_lines']} |" for c in copies]
    L += ["", "diff 전체: `results/COPY_DIFF.patch`. 결정 · 편차: `results/DECISIONS.md`.", ""]
    return "\n".join(L)


def cmd_write() -> int:
    p = C.read_json(C.P_REPORT) if C.P_REPORT.is_file() else {}
    if not p.get("gates") or p.get("stop", True) or not p.get("outputs"):
        print("STOP: Phase P did not pass its stop gates (results/P_report.json)", file=sys.stderr)
        return 3
    copies = copy_records()
    shas = {str(f): C.sha256(f) for f in registered_files()}
    rec = dict(spec="docs/specs/ABL3.md 6", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               decisions=["no reference reaction: all within-family pairs", "3 outputs + SumBarrier", "loss B: 4-column L1", "B0 is the baseline of every ablation"],
               arms={a: dict(v) for a, v in C.ARM_CONFIG.items()}, excluded=[dict(item=a, why=b) for a, b in EXCLUDED],
               rules=dict(code="ab_training.py (copy of analysis/imp3/im_training.py, U-1..U-9)", grid_full=C.GRID_FULL, grid_width=C.GRID_WIDTH,
                          seeds=list(range(20261019, 20261024)), tune_seed=20261019, b0s_seed_offset=C.SEED_OFFSET_B0S, patience=30, max_epochs=300,
                          batch=64, lr=1e-3, wd=1e-4, dropout=0.1, lam_y4=0.1, validation_metric="mean of the 4 standardised MAEs (V_fam for pool arms)"),
               changes=dict(CHANGES),
               pool=dict(key=C.FAMILY_KEY, rule="all (a, b), a < b, of reactions of the set in a common family; dedup; targets = P_reactions a - b",
                         epoch="pick = rng.choice(m, min(N, m), replace=False); order = rng.permutation; swap = rng.random < 0.5",
                         target_scale="column std (ddof 0) of the fit's pool", validation="V_fam", test="every pair of fam_test"),
               consistency=dict(x1="|f(a,b) + f(b,a)| on every test pool pair, |f(a,a)| per test reaction: mean, p95, max",
                                x2=f"|f(x,z) - f(x,y) - f(y,z)| on {C.X_TRIPLETS} random same-family test triplets per fold, seed {C.X_SEED} + k",
                                zero_tol=C.X_ZERO_TOL, source="stored ensemble predictions (yhat, yhat_rev, self_mean)"),
               primary=dict(set="P_main", pos="all", targets=C.CHANNELS, statistic="MAE(arm) - MAE(B0)", relative="d / MAE(B0), CI from the same resamples",
                            test="gnn3.metrics.bootstrap_mae_difference, core bootstrap", n=C.BOOT_N, seed=C.BOOT_SEED, holm="per arm over the 4 targets",
                            target_verdict="d > 0 & Holm p < 0.05 -> B0가 낫다; d < 0 & Holm p < 0.05 -> arm이 낫다; else 차이 없음",
                            arm_verdict=f"r upper 95 % bound <= +{C.EQUIVALENT_MARGIN} on all 4 targets -> 동등; else B0가 필요",
                            wobble=f"B0S r interval outside +-{C.EQUIVALENT_MARGIN} on any target -> 판정 보류 flag"),
               interpretation=[dict(arm=a, verdict=v, sentence=s) for a, v, s in C.INTERPRETATION],
               p_gates={k: v["ok"] for k, v in p["gates"].items()}, p_all_pass=bool(p.get("all_pass")), p_report_sha256=C.sha256(C.P_REPORT),
               p_counts=dict(families=p["families"]["n_families"], all_pairs=p["families"]["n_all_pairs"],
                             pools={k: (v["n_train_pool"], v["n_test_pool"]) for k, v in p["gates"]["P-2"]["per_fold"].items()},
                             p2_matches_expected=p["gates"]["P-2"]["matches_expected"]),
               sha256=shas, copies=copies)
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
