#!/usr/bin/env python3
"""IMP3 Phase G (docs/specs/IMP3.md 5): pre-registration before any training job.

    python prereg.py write      # results/PREREG_IMP3.md, results/prereg_imp3.json, results/COPY.json, results/COPY_DIFF.patch
    python prereg.py check      # the gate below, as a command (exit 3 if not satisfied)

gate() (called by train_unit.py): PREREG_IMP3.md and prereg_imp3.json are tracked in HEAD with no uncommitted change,
and every sha256 registered in prereg_imp3.json (im_common.py, im_training.py, eq_model.py, train_unit.py, collect.py,
compare.py and the Phase P outputs) equals the file now; else exit 3. `write` needs a passed Phase P (P_report.json).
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
import im_common as C  # noqa: E402

REGISTERED_CODE = [HERE / n for n in ("im_common.py", "im_training.py", "eq_model.py", "train_unit.py", "collect.py", "compare.py")]
COPIES = [("gnn3/gnn3/training.py", "analysis/imp3/im_training.py"),
          ("analysis/gnn3r2/gr_common.py", "analysis/imp3/im_common.py"),
          ("analysis/espb/compare.py", "analysis/imp3/compare.py"),
          ("analysis/espb/figures.py", "analysis/imp3/figures.py"),
          ("gnn3/jobs/run.slurm", "analysis/imp3/jobs/run.slurm"),
          ("analysis/espb/jobs/py.slurm", "analysis/imp3/jobs/py.slurm"),
          ("analysis/espb/jobs/env.sh", "analysis/imp3/jobs/env.sh")]
ORIGINALS = ["gnn3/gnn3/training.py", "gnn3/gnn3/model.py", "gnn3/gnn3/data.py", "gnn3/gnn3/constants.py", "gnn3/gnn3/metrics.py",
             "gnn3/jobs/run.slurm", "analysis/gnn3r2/gr_common.py", "analysis/espb/compare.py", "analysis/espb/figures.py"]
ARMS = [("AP", "학습 짝: 기준 짝(H·Ph·anchor 기준)에 더해, 같은 계열 안에서 만들 수 있는 모든 짝을 학습에 넣는다",
         "모델, 입력, 분할, 검증 짝, test 짝, 표준화"),
        ("EQ", "모델의 원자 층: 거리만 쓰는 층을 방향(벡터)까지 쓰는 층으로 바꾼다", "학습 짝, 입력, 분할, 읽어내기, 머리, 학습 규칙"),
        ("LC", "학습 core 수: 25 / 50 / 75 %로 줄여 학습 곡선을 그린다 (100 % = GNN3R2)", "모델, 입력, test 짝")]
EXCLUDED = [("새 DFT·xTB 계산", "0-3절"), ("AP와 EQ를 합친 모델", "한 번에 하나만 바꾼다"),
            ("grid·학습 규칙 변경", "GNN3R2와 같게 둔다 (gnn3/gnn3/constants.py)"),
            ("GNN3R2 재학습", "CV 예측을 기준으로 그대로 쓴다; R0에서 fold 4 하나만 재현 검사"), ("이전 결과 삭제", "대체하는 이전 판이 없다")]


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
        problems.append("prereg_imp3.json missing")
    if problems:
        print(f"STOP (pre-registration gate): {problems}", file=sys.stderr)
        sys.exit(3)


def copy_records():
    rows, patch = [], []
    for orig, copy in COPIES:
        r = subprocess.run(["git", "-C", str(C.REPO), "diff", "--no-index", "--no-color", "--", orig, copy],
                           capture_output=True, text=True)
        patch.append(r.stdout)
        rows.append(dict(original=orig, copy=copy, original_sha256=C.sha256(C.REPO / orig), copy_sha256=C.sha256(C.REPO / copy),
                         original_in_origin_espb=git("cat-file", "-e", f"origin/espb:{orig}")[0] == 0,
                         diff_lines=sum(1 for l in r.stdout.splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---"))))
    C.write_atomic(C.COPY_PATCH, "".join(patch))
    C.write_json(C.COPY_JSON, dict(spec="docs/specs/IMP3.md 2-1", written=time.strftime("%Y-%m-%d %H:%M:%S"),
                                   originals={p: C.sha256(C.REPO / p) for p in ORIGINALS}, files=rows,
                                   patch_sha256=C.sha256(C.COPY_PATCH)))
    return rows


def md(shas, copies, p) -> str:
    g = p["gates"]
    L = ["# IMP3 사전 등록 (Phase G)", "",
         f"- 지시서: `docs/specs/IMP3.md` · 작성 {time.strftime('%Y-%m-%d %H:%M:%S')} · 학습(R0·AP·EQ·LC) 제출 전에 commit한다.",
         "- `train_unit.py`는 이 파일과 `prereg_imp3.json`이 HEAD에 commit되어 있고, json에 적힌 sha256이 현재 파일과 같을 때만 "
         "돈다(`prereg.gate`). 사전 등록 뒤 코드를 고치면 다시 등록하고 `DECISIONS.md`에 적는다(지시서 5).", "",
         "## 1. arm 정의 (0-1)와 하지 않는 것 (0-4)", "", "| arm | 바꾸는 것 하나 | 그대로 두는 것 |", "|---|---|---|"]
    L += [f"| {a} | {b} | {c} |" for a, b, c in ARMS]
    L += ["", "| 하지 않는 것 | 이유 |", "|---|---|"] + [f"| {a} | {b} |" for a, b in EXCLUDED]
    L += ["", "## 2. 학습 규칙 (3), AP epoch 규칙 (6-2), EQ 층 (7-2), LC 분할 (4-2)", "",
          "- 공통: `gnn3/gnn3/constants.py` 값 그대로 — 타깃 strain·inter·solv·barrier; loss = 표준화 L1 + 0.1 × |barrier − (strain + "
          "inter + solv)| / s_barrier; AdamW lr 1e-3, wd 1e-4, cosine T_max 300, dropout 0.1, batch 64; 순서 뒤집기 p = 0.5; grid "
          "L ∈ {4, 6} × W ∈ {64, 128}, inner_val early stopping(patience 30), 검증 지표 = 4개 표준화 MAE 평균, 동률은 grid 앞 칸; "
          "최종 = 고른 칸을 train 전체로 best_epoch만큼 seed 20261019…20261023, 예측 = 5개 평균; 표준화 = 학습 반응·학습 기준 짝 "
          "(`Standardizer.from_training_pairs`); M-1 반대칭 ≤ 1e-4 kcal/mol(test 짝 200), 누출 검사.",
          "- 학습 코드 = `gnn3/gnn3/training.py`의 사본 `im_training.py`(3-3 T-1 … T-7만 다름). R0: `CTRL__f4`가 GNN3R2 fold 4를 "
          "재현해야 한다(R0-1 칸·epoch, R0-2 yhat ≤ 1e-6, 아니면 R0-3 MAE 차 ≤ 0.005).",
          "- **AP**: 추가 짝 표 = fold k train 기준 짝을 (fam, b_rxn)으로 묶어 p < q마다 (a_p, a_q), 타깃 = 타깃(p) − 타깃(q). "
          "epoch마다 `pick = rng.choice(m, size=n, replace=False)` → 기준 짝 n개 + 추가 짝 n개 → `order = rng.permutation(2n)`, "
          "`swap = rng.random(2n) < 0.5` → batch 64. 표준화·검증·test는 기준 짝 그대로(AP-3 std_sha256, AP-4 sy = GNN3R2). "
          "inner fit의 추가 짝 = p·q가 모두 inner_train에 있는 행. m < n이면 size = m.",
          "- **EQ**: `eq_model.py`. 상태 (s_i ∈ ℝ^W, v_i ∈ ℝ^{W×3}), v⁰ = 0, s⁰ = SiLU(Linear(29 → W)). 결합 그래프(edge type 1·2)만, "
          "e_ij = Embedding(3, W)[type] + MLP(RBF32(d_ij)). 메시지 x_ij = φ(s_j) ⊙ ω(e_ij) → (x^s, x^vv, x^vs); Δs_i = Σ_j x^s_ij, "
          "Δv_i = Σ_j [x^vv_ij ⊙ v_j + x^vs_ij ⊙ u_ij]. 갱신 n_i = ‖V v_i‖, (a^vv, a^sv, a^ss) = MLP([s_i ‖ n_i]) (Dropout 0.1), "
          "Δv_i = a^vv ⊙ U v_i, Δs_i = a^sv ⟨U v_i, V v_i⟩ + a^ss, s ← LayerNorm(s + Δs). 읽어내기·머리·반대칭 식은 GNN3 그대로. "
          "gate EQ-1 (회전·반사·이동 불변 ≤ 1e-6 kcal/mol, fit마다 test 짝 200), EQ-2 (말단 원자 30° 회전: EQ r 변화 ≥ 1e-6, GNN3 ≤ 1e-6), "
          "EQ-3 std_sha256 = GNN3R2, EQ-4 M-1·누출·NaN.",
          "- **LC**: `results/lc_splits/` (sha256은 아래 표). C_k = fold k의 학습 core(이름순), "
          "`np.random.default_rng(20261130 + 100 k + r).permutation`, n_f = floor(f |C_k| + 0.5), f ∈ {0.25, 0.5, 0.75}, r ∈ {0, 1, 2}; "
          "train = 그 core들의 기준 짝, test = T1 test, inner = GroupKFold(4, core) 첫 split. 100 % 점 = GNN3R2 CV 예측.",
          f"- P 통과값: P-2 묶음 {g['P-2']['n_groups_all']}개, fold별 추가 짝 "
          f"{ {k: v['n_extra'] for k, v in g['P-2']['per_fold'].items()} } (기대값 일치 {g['P-2']['matches_expected']}); "
          f"P-3 max |차| {max(v['max_abs'] for v in g['P-3']['per_fold'].values()):.1e}; "
          f"P-5 학습 core 수 { {k: v['n_cores'] for k, v in g['P-5']['per_fold'].items()} }; "
          f"Phase P에서 중단된 arm: {p.get('arms_stopped') or '없음'}.", "",
          "## 3. 주 비교와 판정 (9-2)", "",
          f"- 집합 P_main(기준 짝 {C.P_MAIN_N}개, core {C.P_MAIN_CORES}개), 위치 all, 타깃 4개. d = MAE(arm) − MAE(GNN3). "
          f"`gnn3.metrics.bootstrap_mae_difference(err_arm, err_GNN3, core)`, core bootstrap {C.BOOT_N}번, seed {C.BOOT_SEED}, "
          "95 % CI와 양측 p. **Holm 범위 = arm마다 타깃 4개.**",
          "- 타깃 판정: d < 0 ∧ Holm p < 0.05 → 개선; d > 0 ∧ Holm p < 0.05 → 악화; 그 밖 → 차이 없음.",
          "- arm 판정: barrier가 개선이고 strain·inter·solv에 악화가 없으면 채택 후보, 그 밖은 채택 안 함.",
          "- 보조(설명용, Holm은 묶음 안 타깃 4개): test_all(all, para), P_main para, 위치 p/m/o/direct, series R1/R2, anchor 짝; "
          "0 예측 MAE와 개선율 1 − MAE / MAE(0); 수축 기울기(P_main, 타깃 4개); r, 부호 정확도, para top-1/top-3; "
          "`E_metrics.csv`, `E_rank.csv`, `E_breakdown.csv`; 계산 비용(unit별 wall, epoch당 초, 가중치 수).",
          "- E-0: GNN3R2 CV 예측을 같은 코드로 다시 채점한 표 = `analysis/gnn3r2/results/eval/metrics.csv` (≤ 1e-12).", "",
          "## 4. LC 판정 (9-3)", "",
          "- 점: 25 / 50 / 75 / 100 %. x = 학습 core 수의 fold 평균(및 학습 짝 수), y = P_main MAE(타깃 4개); 25–75 %는 반복 3개의 "
          "평균·최소·최대. log MAE = α − β log(core 수)를 네 평균점에 최소제곱으로 맞춰 β, R².",
          f"- 반복 r마다 d75_r = MAE(LC75_r) − MAE(GNN3), core bootstrap 95 % CI({C.BOOT_N}, seed {C.BOOT_SEED}).",
          "- 판정(barrier): 반복 3개 중 2개 이상에서 d75_r > 0이고 CI가 0을 포함하지 않으면 \"아직 내려가는 중\", 그 밖 \"평평\". "
          "나머지 타깃은 같은 표로 보고. core 2배 외삽값은 참고값(외삽이며 측정값이 아님).", "",
          "## 5. 등록 파일 sha256", "", "| 파일 | sha256 |", "|---|---|"]
    L += [f"| `{Path(p).relative_to(C.REPO) if str(p).startswith(str(C.REPO)) else p}` | `{s}` |" for p, s in shas.items()]
    L += ["", "## 6. 복사 기록 (2-1)", "", "| 원본 | 사본 | 원본 sha256 | 사본 sha256 | 바뀐 줄 |", "|---|---|---|---|---|"]
    L += [f"| `{c['original']}` | `{c['copy']}` | `{c['original_sha256'][:12]}…` | `{c['copy_sha256'][:12]}…` | {c['diff_lines']} |"
          for c in copies]
    L += ["", "diff 전체: `results/COPY_DIFF.patch`. 결정·편차: `results/DECISIONS.md`.", ""]
    return "\n".join(L)


def cmd_write() -> int:
    p = C.read_json(C.P_REPORT) if C.P_REPORT.is_file() else {}
    if not p.get("gates", {}).get("P-1", {}).get("ok") or not p.get("outputs"):
        print("STOP: Phase P did not pass its blocking gate P-1 (results/P_report.json)", file=sys.stderr)
        return 3
    if p.get("arms_stopped"):
        print(f"note: arms stopped in Phase P (spec 4-3): {p['arms_stopped']}; registered as such", file=sys.stderr)
    copies = copy_records()
    shas = {str(f): C.sha256(f) for f in registered_files()}
    rec = dict(spec="docs/specs/IMP3.md 5", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               arms=[dict(arm=a, changed=b, kept=c) for a, b, c in ARMS], excluded=[dict(item=a, why=b) for a, b in EXCLUDED],
               rules=dict(code="im_training.py (copy of gnn3/gnn3/training.py, T-1..T-7)", grid="L {4,6} x W {64,128}",
                          seeds=[20261019, 20261020, 20261021, 20261022, 20261023], tune_seed=20261019, patience=30, max_epochs=300,
                          batch=64, lr=1e-3, wd=1e-4, dropout=0.1, lam=0.1),
               ap=dict(table="(fam, b_rxn) groups of the fold's training pairs, p < q -> (a_p, a_q), targets target(p) - target(q)",
                       epoch_rule="pick n of m extras without replacement, concat after the n reference pairs, permutation, swap",
                       rng_order=["choice", "permutation", "random"], standardisation="reference training pairs only",
                       gates=["AP-3 std_sha256 = GNN3R2", "AP-4 tuning sy = GNN3R2 (1e-12)", "AP-5 M-1, leak, NaN"]),
               eq=dict(layer="PaiNN-style message + update on the bond graph, scalars s (W) and vectors v (W x 3)",
                       edge="Embedding(3, W)[type] + MLP(RBF32(d))", readout="masked sum | attention pool | Linear(182 -> W)",
                       layer_norm="scalars only (GNN3's)", gates=["EQ-1 O(3) + translation invariance 1e-6", "EQ-2 terminal-atom 30 deg",
                                                                 "EQ-3 std_sha256 = GNN3R2", "EQ-4 M-1, leak, NaN"],
                       determinism="torch.use_deterministic_algorithms(True), CUBLAS_WORKSPACE_CONFIG=:4096:8 (EQ processes only)"),
               lc=dict(fracs=list(C.LC_FRACS), reps=list(C.LC_REPS), seed="20261130 + 100 * fold + rep",
                       n_f="floor(f * |C_k| + 0.5)", inner="first GroupKFold(4, core) split", hundred_percent="GNN3R2 CV predictions"),
               primary=dict(set="P_main", pos="all", targets=C.CHANNELS, statistic="MAE(arm) - MAE(GNN3)", arms=["AP", "EQ"],
                            test="gnn3.metrics.bootstrap_mae_difference, core bootstrap", n=C.BOOT_N, seed=C.BOOT_SEED,
                            holm="per arm over the 4 targets",
                            target_verdict="d < 0 & Holm p < 0.05 -> improved; d > 0 & Holm p < 0.05 -> worse; else no difference",
                            arm_verdict="barrier improved and no channel worse -> candidate; else not adopted"),
               lc_verdict=dict(fit="log MAE = alpha - beta log(cores), 4 mean points, least squares",
                               d75="per rep MAE(LC75_r) - MAE(GNN3) with core bootstrap CI",
                               rule="still decreasing = >= 2 of 3 reps with d75 > 0 and CI excluding 0; else flat",
                               extrapolation="2 x cores from the fit, reported as extrapolation, not measured"),
               p_gates={k: v["ok"] for k, v in p["gates"].items()}, p_all_pass=bool(p.get("all_pass")),
               p_arms_stopped=list(p.get("arms_stopped") or []), p_report_sha256=C.sha256(C.P_REPORT),
               p_counts=dict(groups=p["gates"]["P-2"]["n_groups_all"],
                                                                                   extra={k: v["n_extra"] for k, v in p["gates"]["P-2"]["per_fold"].items()},
                                                                                   cores={k: v["n_cores"] for k, v in p["gates"]["P-5"]["per_fold"].items()}),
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
