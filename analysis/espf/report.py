#!/usr/bin/env python3
"""ESPF Phase W (docs/specs/ESPF.md 10): results/RUN_REPORT_ESPF.md (Korean, tables) and the manifest results/espf.json.
Copy of analysis/abl3/report.py with the sections of ESPF.

    python report.py [--pushed <sha>]       PYENV=reactot (jobs/py.slurm, submitted from analysis/espf), after figures.py

Reads only results/ (S0, COPY, P, prereg, R, C, E, figures) and DECISIONS.md. --pushed records the HEAD that was pushed. When the
C / E outputs do not exist or a stop gate failed, only the stage table, the gate values and the decisions are written. No individual
compound is named, so no structure drawing is needed (DECISIONS).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ef_common as C  # noqa: E402

prereg = C.espf_module("prereg")                                                   # analysis/espf/prereg.py by path (DEC-23)

FIGS = {"fig1_main": "주 비교: P_H·T_fam 패널, 타깃 4개 × (B0, ESPF) MAE 막대와 core bootstrap 95 % CI, r(%)·Holm p, 0 예측 MAE(회색 선), 고른 후보",
        "fig2_pairs_2x2": "2×2: 2행(P_H, T_fam) × 4열(타깃), x = 학습 짝(기준, 계열 안 모든 짝), GNN 선(REF → B0)과 Espley 선(ESPB-REF → ESPF), Δ_GNN·Δ_ESP",
        "fig3_parity": "barrier parity: 2행(B0, ESPF) × 2열(P_H 산점도, T_fam hexbin), y = x, ±1 kcal/mol 띠, MAE·r",
        "fig4_candidates": "타깃 4개: ESPF 후보 10개의 T_fam MAE(E-A ●, E-B ■), B0 선, 0 예측 점선, V_fam 순위",
        "fig5_sensitivity": "S-1·S-2: 최종 fit 표본(m = N, 2N, pool 전체)별 MAE, 타깃 4개 × (P_H, T_fam)",
        "slide_fig1": "fig1의 발표용 사본(7.0 × 2.8 in, 9 pt, 배경 투명, PNG)", "slide_fig2": "fig2의 발표용 사본(7.0 × 2.8 in, 9 pt, 배경 투명, PNG)"}


def n(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{int(v):,}"


def f3(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.3f}"


def pct(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * float(v):+.1f} %"


def sci(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.1e}"


def ci(d, lo, hi) -> str:
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def read_or(path, default=None):
    return C.read_json(path) if Path(path).is_file() else default


def csv_or(path):
    return pd.read_csv(path) if Path(path).is_file() else None


def decisions_rows():
    rows = []
    if C.DECISIONS.is_file():
        for line in C.DECISIONS.read_text().splitlines():
            if line.startswith("| DEC-"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) == 5:
                    rows.append(cells)
    return rows


def gate_rows(p, r, c, e, units):
    L = []
    if p and p.get("gates"):
        g = p["gates"]
        L += [f"| P-1 | fold별 (학습 반응, test 반응, 학습 pool, test pool) { {k: (v['n_train_rxn'], v['n_test_rxn'], v['n_train_pool'], v['n_test_pool']) for k, v in g['P-1']['per_fold'].items()} }; test pool 합 {g['P-1']['total_test_pool']:,} | {'통과' if g['P-1']['ok'] else 'STOP'} |",
              f"| P-2 | pool 타깃 대 P_reactions 차 max {max(v['max_abs'] for v in g['P-2']['per_fold'].values()):.1e} (≤ 1e-9) | {'통과' if g['P-2']['ok'] else 'STOP'} |",
              f"| P-3 | inner 학습 ∩ val = ∅ {all(all(w['overlap'] == 0 for w in v['per_j'].values()) for v in g['P-3']['per_fold'].values())}, 두 inner fold에 걸친 반응 {sum(v['reactions_in_two_inner_folds'] for v in g['P-3']['per_fold'].values())}, 첫 split core = T1 inner_val {all(v['per_j']['0']['first_val_cores_equal_T1'] for v in g['P-3']['per_fold'].values())} | {'통과' if g['P-3']['ok'] else 'STOP'} |",
              f"| P-4 | ref 짝 y × ref_sign 대 channel_truth max {max(v['max_abs'] for v in g['P-4']['per_fold'].values()):.1e}; in_P_main 합 {g['P-4']['in_P_main_total']:,} | {'통과' if g['P-4']['ok'] else 'STOP'} |",
              f"| P-5 | abl3 C_fam B0·REF 행 수 = test pool × 4, y 차 max {max(w['y_max_abs'] for v in g['P-5']['per_fold'].values() for w in v['per_model'].values()):.1e} | {'통과' if g['P-5']['ok'] else 'STOP'} |",
              f"| P-6 | fit {g['P-6']['n_fits']}개 (fold 5 × j 6) → `results/P_fits.csv` | 보고 |",
              f"| P-7 | E-A test 예측이 test 반응 {g['P-7']['n_test_reactions']:,}개 × 모델 5 × 타깃 5를 덮음 | {'통과' if g['P-7']['ok'] else 'STOP'} |"]
    if r and r.get("gates"):                                                     # a STOP at R-2 writes only that gate (DEC-23)
        g = r["gates"]
        if "R-1" in g:
            L.append(f"| R-1 | 재실행 EB-{{Ridge, KRR, SVR}} 기준 짝 예측 대 저장값 max {g['R-1']['max_abs']:.1e} (≤ 1e-6); 복제 대 fit_final max {g['R-1']['replica_max_abs']:.1e} (≤ 1e-9) | {'통과' if g['R-1']['ok'] else 'STOP'} |")
        if "R-2" in g:
            L.append(f"| R-2 | ESPB-REF 후보 {g['R-2']['chosen']} ⊆ R 산출 {g['R-2']['produced']} | {'통과' if g['R-2']['ok'] else 'STOP'} |")
        if "R-3" in g:
            L.append(f"| R-3 | E-A 짝 예측 × ref_sign 대 C_predictions max {g['R-3']['yhat_max_abs']:.1e}, sd 차 {g['R-3']['sd_max_abs']:.1e} (≤ 1e-9), n {g['R-3']['n']:,} | {'통과' if g['R-3']['ok'] else 'STOP'} |")
        if "R-4" in g:
            L.append(f"| R-4 | M-1 pool 200짝 max {max(max(v['max_sum'], v['max_zero']) for v in g['R-4']['per_unit'].values()):.1e} (≤ 1e-6), 유한 {g['R-4']['finite']} | {'통과' if g['R-4']['ok'] else 'STOP'} |")
    if units is not None and len(units):
        gates = ["gate_A2_finite", "gate_A3_leak", "gate_A4_M1", "gate_A5_seeds", "gate_A6_sample"]
        for grp in ("main", "s1", "s2"):
            u = units[units.group == grp]
            if len(u):
                ok = bool(u[gates].all().all())
                L.append(f"| A-1 … A-6 ({grp}) | unit {len(u)}개, M-1 max {u.antisym_max_sum.max():.1e} / {u.antisym_max_zero.max():.1e}, 지문·표본 일치 | {'통과' if ok else 'STOP'} |")
    if c and c.get("gates"):
        g = c["gates"]
        L += [f"| C-1 | 모든 모델 (a_rxn, b_rxn, fold) 집합 = test pool {g['C-1']['n_pool_pairs']:,}, 타깃 4; ref 행/모델·타깃 {g['C-1']['ref_rows_per_model_target']} | {'통과' if g['C-1']['ok'] else 'STOP'} |",
              f"| C-2 | y 대 pool max {max(g['C-2']['per_model_target'].values()):.1e}; B0 y 대 pool max {max(g['C-2']['b0_vs_pool'].values()):.1e} | {'통과' if g['C-2']['ok'] else 'STOP'} |",
              f"| C-3 | unit {g['C-3']['n_units']}/160, NaN 없음 {g['C-3']['finite']}, inner 점수 유한 {g['C-3']['inner_scores_finite']} | {'통과' if g['C-3']['ok'] else 'STOP'} |",
              f"| C-4 | C_selection.csv를 test 예측 전에 기록 {g['C-4']['selection_written_before_test_rows']} ({g['C-4']['selection_sha256'][:12]}…) | {'통과' if g['C-4']['ok'] else 'STOP'} |"]
    if e and e.get("gates"):
        L.append(f"| E-0 | abl3 E_primary·E_secondary 재현 max {e['gates']['E-0']['max_abs']:.1e} (≤ 1e-9) | {'통과' if e['gates']['E-0']['ok'] else 'STOP'} |")
    return L


def interpretation(prim: pd.DataFrame, eff: dict) -> list[str]:
    out = []
    readings = prim.reading.tolist()
    if all(r == C.READ_B0_LOWER for r in readings):
        out.append("- **주 비교 8개 모두 \"B0 lower\"**: 같은 학습 짝을 줘도 B0가 낮다 → B0의 우위는 학습 짝 차이 때문이 아니다.")
    else:
        low = prim[prim.reading == C.READ_B0_LOWER]
        if len(low):
            out.append("- **일부만 \"B0 lower\"**: " + ", ".join(f"{r.eval_set}/{r.target}" for r in low.itertuples()) + "에서만 B0가 낮다.")
        same = prim[prim.reading == C.READ_SAME]
        if len(same):
            out.append("- **\"차이 없음\"**: " + ", ".join(f"{r.eval_set}/{r.target}" for r in same.itertuples()) + ".")
    esp_low = prim[prim.reading == C.READ_ESPF_LOWER]
    if len(esp_low):
        out.append("- **\"ESPF lower\"**: " + ", ".join(f"{r.eval_set}/{r.target} (r {pct(r.r)})" for r in esp_low.itertuples())
                   + ". 그대로 보고한다(STOP 아님). B0가 필요한 이유를 다시 논의해야 한다.")
    neg = [k for k, v in eff.items() if v["Espley"]["ci_hi"] < 0]
    if neg:
        out.append(f"- **Δ_ESP < 0 (CI가 0 미만)**: {', '.join(neg)} — 모든 짝 학습의 이득이 Espley-type에도 있다.")
    # descriptive lines outside the registered table (DEC-27): the opposite signs of both effects
    pos_esp = [k for k, v in eff.items() if v["Espley"]["ci_lo"] > 0]
    if pos_esp:
        out.append(f"- (설명용) **Δ_ESP > 0 (CI가 0 초과)**: {', '.join(pos_esp)} — 이 집합·타깃에서는 모든 짝 학습이 Espley-type의 MAE를 오히려 높였다.")
    neg_gnn = [k for k, v in eff.items() if v["GNN"]["ci_hi"] < 0]
    pos_gnn = [k for k, v in eff.items() if v["GNN"]["ci_lo"] > 0]
    if neg_gnn:
        out.append(f"- (설명용) **Δ_GNN < 0 (CI가 0 미만)**: {', '.join(neg_gnn)} — 모든 짝 학습이 GNN의 MAE를 낮췄다.")
    if pos_gnn:
        out.append(f"- (설명용) **Δ_GNN > 0 (CI가 0 초과)**: {', '.join(pos_gnn)} — 모든 짝 학습이 GNN의 MAE를 높였다.")
    span = [k for k, v in eff.items() if v["interaction"]["ci_lo"] <= 0 <= v["interaction"]["ci_hi"]]
    if span:
        out.append(f"- **상호작용 CI가 0을 포함**: {', '.join(span)} — 이득의 크기가 두 모델에서 다르다고 말할 수 없다.")
    diff = [k for k, v in eff.items() if not (v["interaction"]["ci_lo"] <= 0 <= v["interaction"]["ci_hi"])]
    if diff:
        out.append(f"- **상호작용 CI가 0을 벗어남**: {', '.join(diff)} — 이득의 크기가 두 모델에서 다르다(부호: 양수면 Espley 쪽 이득이 작다).")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pushed", default=None)
    args = ap.parse_args()
    R = C.RES
    s0, cp, p = read_or(C.S0_JSON, {}), read_or(C.COPY_JSON, {"files": []}), read_or(C.P_REPORT, {})
    pr = read_or(C.PREREG_JSON, {"sha256": {}})
    r, c, e = read_or(R / "R_report.json", {}), read_or(R / "C_report.json", {}), read_or(R / "E_report.json", {})
    units = csv_or(R / "C_units.csv")
    figs = read_or(R / "figures" / "F_report.json", {})
    figs_ok = bool(figs) and all((R / "figures" / f"{f}.{ext}").is_file() for f in figs.get("made", []) for ext in ("pdf", "png", "csv")) \
        and all((R / "figures" / f"{f}.png").is_file() for f in figs.get("slides", []))
    head = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    try:
        prereg.gate()
        g_ok = True
    except SystemExit:
        g_ok = False
    complete = bool(c.get("all_pass") and e.get("all_pass") and units is not None and not c.get("stop"))
    L = ["# ESPF 실행 보고 — Espley-type baseline을 계열 안 모든 짝으로 다시 학습하고 B0와 비교", "",
         f"- 지시서 `docs/specs/ESPF.md` · 브랜치 `espf` · 결과 commit `{head[:8]}`" + (f" · push한 HEAD `{args.pushed}`" if args.pushed else ""),
         f"- scratch `{C.EF}` (unit, R, C_fam_espf), 결과 `analysis/espf/results/`, manifest `results/espf.json`, 사전 등록 `results/PREREG_ESPF.md`",
         "- 질문: (1) 같은 학습 짝(계열 안 모든 짝)으로 학습해도 B0가 Espley-type보다 낮은가 → 주 비교 ESPF 대 B0 (P_H, T_fam). "
         "(2) 모든 짝 학습의 이득이 모델 종류와 무관한가 → 2×2 {B0, REF, ESPF, ESPB-REF}. 기준 모델은 B0(abl3). GNN3R2는 어떤 표에도 없다.", "",
         "## 1. 단계별 판정", "", "| 단계 | 판정 | 비고 |", "|---|---|---|",
         f"| 1 시작 조건 | {'통과' if s0.get('all_pass') else ('STOP' if s0 else '없음')} | 1-1 … 1-9, 2-2 상수 일치 |",
         f"| 2 브랜치·복사 | {'통과' if cp.get('files') else '없음'} | 사본 {len(cp.get('files', []))}개, diff `results/COPY_DIFF.patch` |",
         f"| P 데이터 표 | {'통과' if p and not p.get('stop') else ('STOP' if p else '없음')} | P-1 … P-7; fit 표 `results/P_fits.csv` |",
         f"| G 사전 등록 | {'통과' if g_ok else 'STOP'} | 등록 sha256 {len(pr['sha256'])}개 = 현재 파일 |",
         f"| R ESPB T_fam 예측 | {'통과' if r.get('all_pass') else ('없음' if not r else 'STOP ' + str(r.get('failed')))} | unit {r.get('n_units')}개 재실행 + E-A 짝 차; ESPB-REF {r.get('espb_ref')} |",
         f"| A ESPF 학습 | {('통과' if units is not None and len(units) == 160 else '미완') if units is not None else '없음'} | unit {0 if units is None else len(units)}/160 (main 100, S-1 20, S-2 40) |",
         f"| C 모으기·대표 | {'통과' if c.get('all_pass') else ('없음' if not c else ('STOP' if c.get('stop') else '실패 ' + str(c.get('failed'))))} | 고른 후보 {c.get('chosen')} |",
         f"| E 비교 | {'통과' if e.get('all_pass') else ('없음' if not e else 'STOP ' + str(e.get('failed')))} | " + (f"E-0 max {e['gates']['E-0']['max_abs']:.1e}" if e.get("gates", {}).get("E-0", {}).get("max_abs") is not None else "") + " |",
         f"| F 그림 | {'통과' if figs_ok else ('없음' if not figs else 'STOP')} | {len(figs.get('made', []))}개 × PDF·PNG·CSV + 발표용 {len(figs.get('slides', []))}개 |", ""]
    if not complete:
        L += ["## 2. 중단 · 미완료", "", f"- C/E 결과가 없거나 통과하지 않았다: R {r.get('failed') if r else '없음'}, C {c.get('failed') if c else '없음'} (stop {c.get('stop')}), E {e.get('failed') if e else '없음'}.", "",
              "## 8. gate 값 · 결정", "", "| gate | 값 | 판정 |", "|---|---|---|"] + gate_rows(p, r, c, e, units)
        L += ["", "| # | 상황 | 고른 것 |", "|---|---|---|"] + [f"| {x[0]} | {x[1]} | {x[3]} |" for x in decisions_rows()] + [""]
        C.write_atomic(R / "RUN_REPORT_ESPF.md", "\n".join(L) + "\n")
        print(f"wrote {R / 'RUN_REPORT_ESPF.md'} (stop report, {len(L)} lines)")
        return 0
    prim = pd.read_csv(R / "E_primary.csv")
    sec = pd.read_csv(R / "E_secondary.csv")
    cand = pd.read_csv(R / "E_candidates.csv")
    sens = pd.read_csv(R / "E_sensitivity.csv")
    cons = csv_or(R / "E_consistency.csv")
    met = csv_or(R / "E_metrics.csv")
    eff = e.get("effects", {})
    chosen = c["chosen"]
    # 2. primary
    L += ["## 2. 주 비교 (사전 등록: ESPF 대 B0, {P_H, T_fam} × 타깃 4 = 8개 검정, Holm 8개 전체)", "",
          "| 집합 | 타깃 | n (core) | MAE B0 | MAE ESPF (후보) | d = ESPF − B0 (95 % CI) | r (95 % CI) | p | Holm p | 해석 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for x in prim.itertuples():
        L.append(f"| {x.eval_set} | {x.target} | {n(x.n)} ({x.n_cores}) | {f3(x.mae_b0)} | {f3(x.mae_espf)} ({str(x.candidate).replace('ESPF-', '')}) | {ci(x.d, x.ci_lo, x.ci_hi)} | "
                 f"{pct(x.r)} [{pct(x.r_lo)}, {pct(x.r_hi)}] | {x.p:.3g} | {x.p_holm:.3g} | **{x.reading}** |")
    L += ["", f"- P_H = X = H 반응을 짝으로 둔 test 짝 {C.P_MAIN_N:,}개(core {C.P_MAIN_CORES}), T_fam = test 반응끼리 계열 안 모든 짝 {C.N_TEST_POOL:,}개. core bootstrap {C.BOOT_N}번, seed {C.BOOT_SEED}. "
          "r = d / MAE(B0). 해석: Holm p < 0.05 ∧ d > 0 \"B0 lower\", Holm p < 0.05 ∧ d < 0 \"ESPF lower\", 그 밖 \"차이 없음\". "
          "T_fam의 bootstrap 단위도 core(짝의 두 반응은 같은 core)이며, 큰 계열이 짝 수로 더 무겁게 들어간다(abl3와 같음).", ""]
    L += ["### 해석 (8-4 표에 대입)", ""] + interpretation(prim, eff) + [""]
    # 3. 2x2
    L += ["## 3. 2×2 — 학습 짝 × 모델 종류 (MAE, 95 % CI)", "", "| 집합 | 타깃 | REF (GNN, 기준 짝) | B0 (GNN, 모든 짝) | ESPB-REF (Espley, 기준 짝) | ESPF (Espley, 모든 짝) | Δ_GNN = B0 − REF | Δ_ESP = ESPF − ESPB-REF | 상호작용 = Δ_ESP − Δ_GNN |",
          "|---|---|---|---|---|---|---|---|---|"]
    two = sec[sec.comparison == "2x2 MAE"]
    for st in ("P_H", "T_fam"):
        for t in C.CHANNELS:
            cells = []
            for m in (C.REF, C.BASE, C.ESPB_REF, C.ESPF):
                x = two[(two.eval_set == st) & (two.target == t) & (two.model == m)].iloc[0]
                cells.append(f"{f3(x.mae_model)} [{f3(x.ci_lo)}, {f3(x.ci_hi)}]")
            ef = eff[f"{st}/{t}"]
            L.append(f"| {st} | {t} | " + " | ".join(cells) + " | " + " | ".join(ci(ef[k]["d"], ef[k]["ci_lo"], ef[k]["ci_hi"]) + (f" (p {ef[k]['p']:.3g})" if k == "interaction" else "")
                                                                            for k in ("GNN", "Espley", "interaction")) + " |")
    L += ["", "- 세 효과의 CI는 같은 core 재표본(짝지은 bootstrap)에서 나온다. Δ < 0이면 모든 짝 학습이 그 모델의 MAE를 낮췄다. 상호작용 > 0이면 Espley 쪽 이득이 GNN 쪽보다 작다.", ""]
    # 4. subsets and zero predictor
    sub = sec[(sec.comparison == "ESPF vs B0")]
    L += ["## 4. 위치·series·para, 0 예측 대비 개선율", "", "**ESPF 대 B0, 부분집합별** (Holm은 묶음마다 타깃 4개; 방향은 설명용)", "",
          "| 집합 | 부분 | 타깃 | n | MAE B0 | MAE ESPF | d (95 % CI) | r | Holm p | 방향 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for x in sub.itertuples():
        L.append(f"| {x.eval_set} | {x.subset} | {x.target} | {n(x.n)} | {f3(x.mae_versus)} | {f3(x.mae_model)} | {ci(x.d, x.ci_lo, x.ci_hi)} | {pct(x.r)} | {x.p_holm:.3g} | {x.direction} |")
    sm = sec[sec.comparison == "subset MAE"]
    L += ["", "**부분집합별 MAE, 2×2 모델** (95 % CI)", "", "| 집합 | 부분 | 타깃 | n | REF | B0 | ESPB-REF | ESPF |", "|---|---|---|---|---|---|---|---|"]
    for (st, label), g in sm.groupby(["eval_set", "subset"], sort=False):
        for t in C.CHANNELS:
            gg = g[g.target == t].set_index("model")
            L.append(f"| {st} | {label} | {t} | {n(gg.n.iloc[0])} | " + " | ".join(f"{f3(gg.loc[m, 'mae_model'])} [{f3(gg.loc[m, 'ci_lo'])}, {f3(gg.loc[m, 'ci_hi'])}]" for m in (C.REF, C.BASE, C.ESPB_REF, C.ESPF)) + " |")
    z = sec[(sec.comparison == "zero predictor") & sec.model.isin(C.TWO_BY_TWO)]
    L += ["", "**0 예측 대비 개선율** (1 − MAE / MAE(0))", "", "| 집합 | 타깃 | MAE(0) | " + " | ".join(C.TWO_BY_TWO) + " |", "|---|---|---|" + "---|" * len(C.TWO_BY_TWO)]
    for st in ("P_H", "T_fam"):
        for t in C.CHANNELS:
            gg = z[(z.eval_set == st) & (z.target == t)].set_index("model")
            L.append(f"| {st} | {t} | {f3(gg.mae_versus.iloc[0])} | " + " | ".join(f"{f3(gg.loc[m, 'mae_model'])} ({100 * gg.loc[m, 'improvement_rate']:.1f} %)" for m in C.TWO_BY_TWO) + " |")
    if met is not None:
        sa = met[(met.eval_set == "P_main") & (met.pos == "all") & met.model.isin(C.TWO_BY_TWO)]
        L += ["", "**Pearson r · 부호 정확도** (P_H; 부호는 |y| ≥ 1 kcal/mol 짝)", "", "| 타깃 | " + " | ".join(f"{m} r / 부호" for m in C.TWO_BY_TWO) + " |", "|---|" + "---|" * len(C.TWO_BY_TWO)]
        for t in C.CHANNELS:
            gg = sa[sa.target == t].set_index("model")
            L.append(f"| {t} | " + " | ".join(f"{f3(gg.loc[m, 'r'])} / {f3(gg.loc[m, 'sign_acc'])}" if m in gg.index else "" for m in C.TWO_BY_TWO) + " |")
    # 5. candidates, sensitivity, consistency
    L += ["", "## 5. 후보 표, 민감도, 일관성", "", "**후보 표** (ESPF 후보 10개 + ESPB 후보 8개; V_fam 점수 = inner V_fam MAE의 fold 평균, 대표 선택에 쓴 값)", "",
          "| 타깃 | 후보 | V_fam 점수 | 순위 | ESPB inner 점수 | MAE P_H (95 % CI) | MAE T_fam (95 % CI) | 선택 |", "|---|---|---|---|---|---|---|---|"]
    for t in C.CHANNELS:
        g = cand[cand.target == t].sort_values(["family", "rank_vfam", "candidate"], ascending=[False, True, True], na_position="last")   # ESPF first
        for x in g.itertuples():
            L.append(f"| {t} | {x.candidate} | {f3(x.score_vfam)} | {n(x.rank_vfam)} | {f3(x.espb_inner_score)} | {f3(x.mae_P_H)} [{f3(x.ci_lo_P_H)}, {f3(x.ci_hi_P_H)}] | "
                     f"{f3(x.mae_T_fam)} [{f3(x.ci_lo_T_fam)}, {f3(x.ci_hi_T_fam)}] | {'●' if x.chosen else ''} |")
    L += ["", "- ESPB-EA-*는 ESPF-EA-*와 같은 모델(반응별 학습은 학습 짝과 무관)이라 V_fam 점수가 같다. ESPB-EB-*는 기준 짝으로 fit한 모델이라 V_fam 점수가 없고 ESPB의 inner 기준 짝 MAE만 적는다.", "",
          "**민감도 S-1·S-2** (최종 fit의 학습 표본만 바꿈; 대표 선택에 쓰지 않음)", "",
          "| 모델 | 변형 | 표본 | 집합 | 타깃 | MAE (95 % CI) | 기준 대비 d (95 % CI) | p |", "|---|---|---|---|---|---|---|---|"]
    for x in sens.itertuples():
        dd = ci(x.d, x.d_lo, x.d_hi) if isinstance(x.versus, str) and x.versus else "—"
        pp = f"{x.p:.3g}" if isinstance(x.versus, str) and x.versus else ""
        L.append(f"| {x.model} | {x.variant} | {x.m_rule} | {x.eval_set} | {x.target} | {f3(x.mae)} [{f3(x.ci_lo)}, {f3(x.ci_hi)}] | {dd} | {pp} |")
    if cons is not None and len(cons):
        ca = cons[(cons.target == "all") & cons.model.isin(C.TWO_BY_TWO + C.ESPF_CAND)]
        L += ["", f"**이행성 위반** v = |f(x,z) − f(x,y) − f(y,z)|, 같은 계열 test 반응 3개(fold마다 seed {C.X_SEED} + k, {C.X_TRIPLETS:,}조), test pool 예측에서 계산(kcal/mol)", "",
              "| 모델 | 평균 | p95 | 최대 | 3조 수 | 0이어야 함 |", "|---|---|---|---|---|---|"]
        for x in ca.itertuples():
            L.append(f"| {x.model} | {sci(x.trans_mean)} | {sci(x.trans_p95)} | {sci(x.trans_max)} | {n(x.n_triplets)} | {'예' if x.expect_zero else ''} |")
    # 6. changes
    L += ["", "## 6. ESPB에서 바꾼 점 (0-2), pool 사용 방식 (0-3), 하지 않은 것 (0-4)", "", "| # | ESPB | ESPF | 이유 |", "|---|---|---|---|"]
    L += [f"| {x['id']} | {x['espb']} | {x['espf']} | {x['why']} |" for x in pr.get("changes", [])]
    L += ["", "| 모델 | 학습 짝 | 근거 |", "|---|---|---|"] + [f"| {x['model']} | {x['pairs']} | {x['why']} |" for x in pr.get("pool_use", [])]
    L += ["", "| 하지 않는 것 | 이유 |", "|---|---|"] + [f"| {x['item']} | {x['why']} |" for x in pr.get("excluded", [])]
    # 7. figures
    L += ["", "## 7. 그림 (`results/figures/`)", ""] + [f"- `{f}` — {d}" for f, d in FIGS.items() if f in figs.get("made", []) + figs.get("slides", [])]
    # 8. decisions, gates, time
    L += ["", "## 8. 결정·편차, gate 값, 계산 시간", "", "| # | 상황 | 고른 것 |", "|---|---|---|"] + [f"| {x[0]} | {x[1]} | {x[3]} |" for x in decisions_rows()]
    L += ["", "| gate | 값 | 판정 |", "|---|---|---|"] + gate_rows(p, r, c, e, units)
    us = c.get("unit_seconds", {})
    L += ["", f"- unit 계산 시간 합계: ESPF unit {len(units)}개 {us.get('total', 0) / 3600:.1f} h (main {us.get('per_group', {}).get('main', 0) / 3600:.1f} h, S-1 {us.get('per_group', {}).get('s1', 0) / 3600:.1f} h, "
          f"S-2 {us.get('per_group', {}).get('s2', 0) / 3600:.1f} h); 모델별 " + ", ".join(f"{k} {v / 3600:.1f} h" for k, v in sorted(us.get("per_model", {}).items()))
          + f". Phase R 재실행 {r.get('refit_seconds_total', 0) / 3600:.1f} h. 노드 {c.get('hosts')}. unit별 값은 `results/C_units.csv`.", ""]
    C.write_atomic(R / "RUN_REPORT_ESPF.md", "\n".join(L) + "\n")
    files = sorted(set(q for d in {R, C.RES_FIXED} for q in d.rglob("*") if q.is_file() and q.name != "espf.json"))
    man = dict(spec="docs/specs/ESPF.md", branch="espf", results_commit=head, pushed=args.pushed, written=time.strftime("%Y-%m-%d %H:%M:%S"),
               roots=dict(espf=str(C.EF), abl3=str(C.AB), espb=str(C.EB), results="analysis/espf/results"),
               inputs={str(q): C.sha256(q) for q in (C.PAIRS, C.S_FOLDS, C.P_REACTIONS, C.P_INNER, C.X46, C.ABL3_C_REF, C.ABL3_E_PRIMARY, C.ABL3_E_SECONDARY, C.ABL3_P_POOLS,
                                                     C.ESPB_C_SELECTION, C.ESPB_C_PREDICTIONS, C.ESPB_C_REACTIONS, C.FAMILIES)
                       + tuple(C.pool_path(kind, k) for k in range(C.N_FOLDS) for kind in ("train", "test"))},
               abl3_c_fam_sha256=read_or(C.ABL3_C_FAM_INDEX, {}).get("sha256"),
               code={str(q.relative_to(C.REPO)): C.sha256(q) for q in sorted(C.HERE.glob("*.py")) + sorted((C.HERE / "jobs").glob("*"))},
               results={str(q.relative_to(C.REPO)) if str(q).startswith(str(C.REPO)) else str(q): C.sha256(q) for q in files},
               scratch_outputs=dict(c_fam=c.get("c_fam"), r=r.get("output")),
               versions=dict(s0=s0.get("checks", {}).get("1-8"), units=json.loads(units.iloc[0].to_json()).get("code") if len(units) else None),
               slurm_jobs=dict(S0=s0.get("slurm_job"), P=p.get("slurm_job"), R=r.get("slurm_job"), C=c.get("slurm_job"), E=e.get("slurm_job"), report=os.environ.get("SLURM_JOB_ID")),
               chosen=chosen, primary=prim.to_dict("records"), readings=e.get("readings"), effects=eff)
    C.write_json(R / "espf.json", man)
    print(f"wrote {R / 'RUN_REPORT_ESPF.md'} ({len(L)} lines) and {R / 'espf.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
