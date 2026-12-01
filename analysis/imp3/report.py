#!/usr/bin/env python3
"""IMP3 Phase R (docs/specs/IMP3.md 10-2, 10-3): results/RUN_REPORT_IMP3.md (Korean) and the manifest results/imp3.json.

    python report.py [--pushed <sha>]       PYENV=reactot (jobs/py.slurm, submitted from analysis/imp3), after figures.py

Reads only results/ (S0, COPY, P, prereg, R0, EQ self-test, C, E, figures) and DECISIONS.md. --pushed records the HEAD
that was pushed. Arms missing from C_report (stopped) are reported with their reason. When the C / E outputs do not
exist or E-0 failed (spec 11: 전체 중단), only the stage table, the gate values and the stop reason are written.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import im_common as C  # noqa: E402
import prereg  # noqa: E402

FIGS = {"fig1_arms": "타깃 4개 × (GNN3, AP, EQ)의 P_main MAE 막대, core bootstrap 95 % CI, 값 라벨, arm별 d와 Holm p",
        "fig2_learning_curve": "타깃 4개 small multiples: 학습 core 수(log) 대 P_main MAE(log), 반복별 점, 평균선, log–log 직선, 100 % 점(GNN3R2), "
                               "core 2배 외삽(빈 원, 측정값 아님), 0 예측 점선",
        "fig3_parity": "P_main barrier ΔΔ: DFT 대 예측, 패널 GNN3 / AP / EQ, y = x선, ±1 kcal/mol 띠, MAE와 r"}
CELLS = ["4x64", "4x128", "6x64", "6x128"]


def n(v) -> str:
    return f"{int(v):,}"


def f3(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.3f}"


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


def gate_rows(p, r0, eqs, ug, e):
    pg = p["gates"]
    L = [f"| P-2 | 묶음 {pg['P-2']['n_groups_all']} (기대 {pg['P-2']['want_groups']}); fold별 추가 짝 "
         f"{ {k: v['n_extra'] for k, v in pg['P-2']['per_fold'].items()} } (기대 {C.EXPECT_AP}) | 보고 (일치 {pg['P-2']['matches_expected']}) |"]
    if "P-3" in pg:
        L += [f"| P-3 (AP-1) | max abs 차 {max(v['max_abs'] for v in pg['P-3']['per_fold'].values()):.1e} (≤ 1e-9) | {'통과' if pg['P-3']['ok'] else 'STOP'} |",
              f"| P-4 (AP-2) | test 반응 겹침 {sum(v['overlap'] for v in pg['P-4']['per_fold'].values())}, a = b "
              f"{sum(v['a_equals_b'] for v in pg['P-4']['per_fold'].values())} | {'통과' if pg['P-4']['ok'] else 'STOP'} |",
              f"| P-5 | 학습 core { {k: v['n_cores'] for k, v in pg['P-5']['per_fold'].items()} } | {'통과' if pg['P-5']['ok'] else 'STOP'} |",
              f"| P-6 · P-7 | split {len(pg['P-6']['per_split'])}개 | {'통과' if pg['P-6']['ok'] and pg['P-7']['ok'] else 'STOP'} |"]
    if r0:
        L += [f"| R0-1 | 고른 칸 {r0['R0-1']['chosen']['cell']}, best_epoch {r0['R0-1']['chosen']['best_epoch']} (GNN3R2 "
              f"{r0['R0-1']['gnn3r2']['cell']}, {r0['R0-1']['gnn3r2']['best_epoch']}) | {'통과' if r0['R0-1']['ok'] else '불일치'} |",
              f"| R0-2 | max abs Δyhat {r0['R0-2']['max_abs_yhat']:.2e}, max abs Δsd {r0['R0-2']['max_abs_seed_sd']:.2e} (≤ 1e-6) | "
              f"{'통과' if r0['R0-2']['ok'] else '실패 → R0-3'} |",
              f"| R0-3 | MAE 차 { {t: round(v['diff'], 5) for t, v in r0['R0-3']['mae'].items()} } (≤ 0.005) | {'통과' if r0['R0-3']['ok'] else 'STOP'} |",
              f"| R0 GPU | {r0.get('environment', {}).get('gpu')} (GNN3R2: {r0.get('gnn3r2_environment', {}).get('gpu')}) | 판정 {r0.get('verdict')} |"]
    for a, keys in (("AP", ["AP-3", "AP-4", "AP-5", "AP-div"]), ("EQ", ["EQ-1", "EQ-2", "EQ-3", "EQ-4", "EQ-div"]),
                    ("LC", ["LC-M1", "LC-div"])):
        us = [u for u, v in ug.items() if v["arm"] == a]
        for k in keys + ["training"]:
            vals = [ug[u]["gates"][k] for u in us if k in ug[u]["gates"]]
            if not vals:
                continue
            ok = all(v.get("ok") for v in vals)
            extra = ""
            if k.endswith("-div"):
                n_div = sum(v.get("n", 0) for v in vals)
                if n_div == 0:
                    continue
                cells = [f"{u}: {', '.join(ug[u]['gates'][k].get('cells', []))}" for u in us if ug[u]["gates"].get(k, {}).get("n")]
                extra = f"발산한 튜닝 칸 {n_div}개 (val = ∞로 제외, DEC-18): " + "; ".join(cells)
            elif k == "AP-4":
                extra = f"max abs Δsy {max(max((v.get('max_abs') or {0: 0}).values()) for v in vals):.1e}"
            elif k in ("AP-5", "EQ-4", "LC-M1"):
                extra = f"M-1 최대 {max(v.get('m1_max', 0) for v in vals):.1e} kcal/mol"
            elif k == "EQ-1":
                extra = f"max 변화 {max(v.get('max_change_kcal', 0) for v in vals):.1e} kcal/mol (≤ 1e-6)"
            elif k == "training":
                extra = "; ".join(str(v.get("error", ""))[:80] for v in vals)
            L.append(f"| {k} ({a}) | unit {len(vals)}개 {extra} | {'통과' if ok else 'STOP'} |")
    if eqs:
        L.append(f"| EQ-1 (학습 전, {eqs['EQ-1'].get('device', 'cpu')}) | max 변화 {eqs['EQ-1']['max_change_kcal']:.1e} kcal/mol, 반사 "
                 f"{eqs['EQ-1']['n_reflected']}개 반응 | {'통과' if eqs['EQ-1']['ok'] else 'STOP'} |")
        L.append(f"| EQ-2 | 말단 원자 30° 회전: EQ r 변화 {eqs['EQ-2']['max_change_EQ']:.2e}, GNN3 {eqs['EQ-2']['max_change_GNN3']:.2e} "
                 f"(원자 {eqs['EQ-2']['moved_atom']['atom']}, H {eqs['EQ-2']['moved_atom']['hydrogen']}) | {'통과' if eqs['EQ-2']['ok'] else 'STOP'} |")
        gs = eqs.get("gpu_smoke_fit", {})
        if gs.get("available"):
            L.append(f"| EQ GPU 결정론 | 2 epoch 재실행 max abs Δ {gs.get('rerun_max_abs_diff', float('nan')):.1e}, bit-identical "
                     f"{gs.get('bit_identical')}, warn_only {eqs.get('deterministic_fallback')} | {'통과' if gs.get('ok') else '실패'} |")
    if e and e.get("gates"):
        L.append(f"| E-0 | GNN3R2 metrics 재현 최대 차 {max(e['gates']['E-0']['max_abs'].values()):.1e} (≤ 1e-12) | "
                 f"{'통과' if e['gates']['E-0']['ok'] else 'STOP'} |")
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pushed", default=None)
    args = ap.parse_args()
    R = C.RES
    s0, cp, p = C.read_json(C.S0_JSON), read_or(C.COPY_JSON, {"files": []}), C.read_json(C.P_REPORT)
    pr = read_or(C.PREREG_JSON, {"sha256": {}})
    r0, eqs = read_or(C.R0_CHECK, {}), read_or(C.EQ_SELFTEST, {})
    c, e = read_or(R / "C_report.json", {}), read_or(R / "E_report.json", {})
    units = csv_or(R / "C_units.csv")
    figs = read_or(R / "figures" / "F_report.json", {})
    figs_ok = bool(figs) and all((R / "figures" / f"{f}.{x}").is_file() for f in figs.get("made", []) for x in ("pdf", "png", "csv"))
    head = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    try:
        prereg.gate()
        g_ok = True
    except SystemExit:
        g_ok = False
    complete = bool(c.get("all_pass") and e.get("all_pass") and units is not None)
    ug = c.get("unit_gates", {})
    stopped = sorted(set(p.get("arms_stopped") or []) | {a for a in C.ARMS if c and a not in c.get("arms", [])}
                     | set(c.get("stopped_arms") or []))
    want = {"AP": 5, "EQ": 5, "LC": 45}

    def arm_row(a):
        u = units[units.arm == a] if units is not None else pd.DataFrame()
        if a in stopped or len(u) == 0:
            return f"| {a} 학습 | 중단 | 8절 참조 |"
        ok = len(u) == want[a] and bool(u.gates_ok.all())
        failed = sorted(u[~u.gates_ok.astype(bool)].name) if not u.gates_ok.all() else []
        return f"| {a} 학습 | {'통과' if ok else 'STOP'} | unit {len(u)}/{want[a]}, gate {'모두 통과' if not failed else '실패 ' + str(failed)} |"
    L = ["# IMP3 실행 보고 — GNN3 성능을 올릴 수 있는 세 가지 방법을 각각 시험", "",
         f"- 지시서 `docs/specs/IMP3.md` · 브랜치 `imp3` · 결과 commit `{head[:8]}`" + (f" · push한 HEAD `{args.pushed}`" if args.pushed else ""),
         f"- scratch `{C.IM}` (unit, 추가 짝 표), 결과 `analysis/imp3/results/`, manifest `results/imp3.json`, 사전 등록 `results/PREREG_IMP3.md`",
         "- 기준: GNN3R2 CV 예측(반응 8,594, 짝 8,344, test 짝 8,175), 같은 core 5-fold 분할, 같은 채점 코드(`gnn3.metrics`). "
         "한 번에 하나씩만 바꾼 arm 세 개: AP(학습 짝), EQ(원자 층), LC(학습 core 수).", "",
         "## 1. 단계별 판정", "", "| 단계 | 판정 | 비고 |", "|---|---|---|",
         f"| 1 시작 조건 | {'통과' if s0['all_pass'] else 'STOP'} | 1-1 … 1-10 |",
         f"| P 짝·분할 표 | {'통과' if p.get('all_pass') else ('STOP' if not p['gates']['P-1']['ok'] else 'arm 중단 ' + str(p.get('arms_stopped')))} | "
         f"P-1 … P-7; 묶음 {p['gates'].get('P-2', {}).get('n_groups_all')}, 기대값 일치 {p['gates'].get('P-2', {}).get('matches_expected')} |",
         f"| G 사전 등록 | {'통과' if g_ok else 'STOP'} | commit 뒤 학습, 등록 sha256 {len(pr['sha256'])}개 = 현재 파일 |",
         f"| R0 재현 검사 | {r0.get('verdict', '없음')} | R0-2 max abs Δyhat {r0.get('R0-2', {}).get('max_abs_yhat', float('nan')):.2e} kcal/mol, "
         f"GPU {r0.get('environment', {}).get('gpu', '?')} |",
         arm_row("AP"), arm_row("EQ"), arm_row("LC"),
         f"| C 모으기 | {'통과' if c.get('all_pass') else ('없음' if not c else 'STOP')} | C-1 … C-3, unit {c.get('n_units', 0)}개, arm {c.get('arms')} |",
         f"| E 평가·비교 | {'통과' if e.get('all_pass') else ('없음' if not e else 'STOP')} | "
         + (f"E-0 (GNN3R2 metrics 재현, 최대 차 {max(e['gates']['E-0']['max_abs'].values()):.1e})" if e.get("gates") else "") + " |",
         f"| F 그림 | {'통과' if figs_ok else ('없음' if not figs else 'STOP')} | {len(figs.get('made', []))}개 × PDF·PNG·CSV |", ""]
    if not complete:
        L += ["## 2. 중단", "", f"- C/E 결과가 없거나 통과하지 않았다: C {c.get('failed') or ('없음' if not c else 'ok')}, "
              f"E {e.get('failed') or ('없음' if not e else 'ok')}. 지시서 11절의 전체 중단 또는 미완료 상태다.", "",
              "## 6. gate 값", "", "| gate | 값 | 판정 |", "|---|---|---|"] + gate_rows(p, r0, eqs, ug, e)
        L += ["", "## 7. 결정 요약 (`results/DECISIONS.md`)", "", "| # | 상황 | 고른 것 |", "|---|---|---|"]
        L += [f"| {r[0]} | {r[1]} | {r[3]} |" for r in decisions_rows()]
        L += ["", "## 8. 중단한 arm", ""] + ([f"- {a}" for a in stopped] or ["- 없음."]) + [""]
        C.write_atomic(R / "RUN_REPORT_IMP3.md", "\n".join(L) + "\n")
        print(f"wrote {R / 'RUN_REPORT_IMP3.md'} (stop report, {len(L)} lines)")
        return 0
    prim = pd.read_csv(R / "E_primary.csv")
    sec = pd.read_csv(R / "E_secondary.csv")
    met = pd.read_csv(R / "E_metrics.csv")
    rank = pd.read_csv(R / "E_rank.csv")
    cost = pd.read_csv(R / "E_cost.csv")
    lc = pd.read_csv(R / "E_lc.csv") if e["lc_models"] else pd.DataFrame()
    lcf = C.read_json(R / "E_lc_fit.json")
    arms_run, arms_all = e["arms"], ["AP", "EQ"]
    # 2. primary
    L += ["## 2. 주 비교 (사전 등록, P_main · 위치 all)", "",
          "| arm | 타깃 | MAE GNN3 | MAE arm | d = arm − GNN3 (95 % CI) | p | Holm p | 판정 |", "|---|---|---|---|---|---|---|---|"]
    for r in prim.itertuples():
        L.append(f"| {r.arm} | {r.target} | {f3(r.mae_gnn3)} | {f3(r.mae_arm)} | {r.d:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                 f"{r.p:.3g} | {r.p_holm:.3g} | {r.verdict} |")
    L.append("")
    for a in arms_all:
        if a in arms_run:
            L.append(f"- **{a} 판정: {e['arm_verdicts'][a]}** (barrier가 개선이고 나머지 세 채널에 악화가 없으면 채택 후보).")
        else:
            L.append(f"- **{a}: 중단**(8절).")
    if len(prim):
        L += ["", f"- n = {n(prim.n.iloc[0])} 기준 짝, core {prim.n_cores.iloc[0]}개. core bootstrap {C.BOOT_N}번, seed {C.BOOT_SEED}. "
              "Holm은 arm마다 타깃 4개. d < 0이면 arm이 낮다.", ""]
    # 3. learning curve
    L += ["## 3. 학습 곡선 (사전 등록, P_main · 위치 all)", ""]
    if len(lc):
        L += ["| 비율 | core 수 | 짝 수 | " + " | ".join(C.CHANNELS) + " |", "|---|---|---|" + "---|" * 4]
        for pp in [*C.LC_FRACS, 100]:
            cells = []
            for t in C.CHANNELS:
                m = lc[(lc.target == t) & (lc.frac_pct == pp) & (lc.rep == "mean")].iloc[0]
                cells.append(f"{m.mae:.3f}" + (f" [{m.mae_min:.3f}, {m.mae_max:.3f}]" if pp < 100 else ""))
            m0 = lc[(lc.target == "barrier") & (lc.frac_pct == pp) & (lc.rep == "mean")].iloc[0]
            L.append(f"| {pp} % | {m0.n_cores:.1f} | {m0.n_pairs:,.0f} | " + " | ".join(cells) + " |")
        L += ["", "| 타깃 | β (log–log 기울기) | R² | d75 (반복 0, 1, 2; CI가 0을 안 포함하면 *) | 판정 | core 2배 외삽 MAE |", "|---|---|---|---|---|---|"]
        for t in C.CHANNELS:
            f = lcf["targets"][t]
            d75 = ", ".join(f"{x['d75']:+.3f}{'*' if x['decreasing_rep'] else ''}" for x in f["d75"])
            L.append(f"| {t} | {f['beta']:.3f} | {f['r2']:.3f} | {d75} | {f['verdict']} | {f['extrapolation_2x']['mae']:.3f} |")
        L += ["", "- 25–75 %는 반복 3개의 평균 [최소, 최대]; 100 % = GNN3R2 CV. d75 = MAE(LC75_r) − MAE(GNN3), core bootstrap 95 % CI. "
              "판정(barrier 기준): 반복 3개 중 2개 이상이 d75 > 0이고 CI가 0을 포함하지 않으면 \"아직 내려가는 중\". "
              "**외삽값은 외삽이며 측정값이 아니다.**", ""]
    else:
        L += ["- LC 중단(8절).", ""]
    # 4. secondary
    L += ["## 4. 보조 비교 (설명용)", ""]
    z = sec[(sec.comparison == "zero predictor") & sec.model.isin(["GNN3"] + arms_run)]
    L += ["**0 예측 대비 개선율** (P_main; 1 − MAE / MAE(0))", "", "| 부분 | 타깃 | MAE(0) | " + " | ".join(["GNN3"] + arms_run) + " |",
          "|---|---|---|" + "---|" * (1 + len(arms_run))]
    for (sub, t), g in z.groupby(["subset", "target"], sort=False):
        gg = g.set_index("model")
        L.append(f"| {sub} | {t} | {f3(gg.mae_versus.iloc[0])} | " + " | ".join(f"{f3(gg.loc[m, 'mae_model'])} ({100 * gg.loc[m, 'improvement_rate']:.1f} %)"
                                                                               for m in ["GNN3"] + arms_run) + " |")
    sl = sec[sec.comparison == "shrinkage slope"]
    L += ["", "**수축 기울기** (P_main, y에 대한 yhat의 OLS 기울기; 1이면 수축 없음)", "", "| 타깃 | " + " | ".join(["GNN3"] + arms_run) + " |",
          "|---|" + "---|" * (1 + len(arms_run))]
    for t in C.CHANNELS:
        gg = sl[sl.target == t].set_index("model")
        L.append(f"| {t} | " + " | ".join(f3(gg.loc[m, "slope"]) for m in ["GNN3"] + arms_run) + " |")
    sa = met[met.model.isin(["GNN3"] + arms_run) & (met.eval_set == "P_main") & (met.pos == "all")]
    L += ["", "**Pearson r · 부호 정확도** (P_main all; 부호는 |y| ≥ 1 kcal/mol 짝)", "", "| 타깃 | " + " | ".join(f"{m} r / 부호" for m in ["GNN3"] + arms_run) + " |",
          "|---|" + "---|" * (1 + len(arms_run))]
    for t in C.CHANNELS:
        gg = sa[sa.target == t].set_index("model")
        L.append(f"| {t} | " + " | ".join(f"{f3(gg.loc[m, 'r'])} / {f3(gg.loc[m, 'sign_acc'])}" for m in ["GNN3"] + arms_run) + " |")
    L += ["", "**계열 안 장벽 순위** (`M.ranking_table`, P_sens_ref)", "", "| 범위 | 모델 | 계열 수 | top-1 (무작위) | top-3 (무작위) | Spearman 중앙값 |",
          "|---|---|---|---|---|---|"]
    for r in rank.itertuples():
        L.append(f"| {r.scope} | {r.model} | {r.n_families} | {f3(r.lowest_top1)} ({f3(r.lowest_top1_random)}) | "
                 f"{f3(r.lowest_top3)} ({f3(r.lowest_top3_random)}) | {f3(r.spearman_median)} |")
    s1 = sec[sec.comparison.str.endswith("vs GNN3")]
    L += ["", "**arm 대 GNN3, 집합·부분별** (설명용; Holm은 각 행 묶음의 타깃 4개 안에서, 방향은 주 비교와 같은 규칙으로 읽은 것이며 등록된 판정이 아니다)", "",
          "| arm | 집합 | 부분 | 타깃 | n | MAE GNN3 | MAE arm | d (95 % CI) | Holm p | 방향 (설명용) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s1.itertuples():
        L.append(f"| {r.model} | {r.eval_set} | {r.subset} | {r.target} | {n(r.n)} | {f3(r.mae_versus)} | {f3(r.mae_model)} | "
                 f"{r.d:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.p_holm:.3g} | {r.verdict} |")
    # 5. cost
    pcols = [c_ for c_ in CELLS if f"n_parameters_{c_}" in cost.columns]
    L += ["", "## 5. 계산 비용", "", "| arm | 모델 | unit 수 | wall 합(h) | fit 합(h) | 고른 칸 | best_epoch | "
          + " | ".join(f"가중치 {c_}" for c_ in pcols) + " | " + " | ".join(f"초/epoch {c_}" for c_ in pcols) + " |",
          "|---|---|---|---|---|---|---|" + "---|" * (2 * len(pcols))]
    for r in cost.itertuples():
        L.append(f"| {r.arm} | {r.model} | {r.n_units} | {r.wall_hours_total:.1f} | {r.fit_hours_total:.1f} | {r.chosen_cells} | {r.best_epochs} | "
                 + " | ".join(n(getattr(r, f"n_parameters_{c_}")) for c_ in pcols) + " | "
                 + " | ".join(f"{getattr(r, f'sec_per_epoch_{c_}'):.1f}" for c_ in pcols) + " |")
    L += ["", f"- GPU: {c['gpus']}. 초/epoch는 튜닝 fit(inner_train)의 평균, AP는 epoch당 step이 2배. unit별 값은 `results/C_units.csv`.", ""]
    # 6. gates
    L += ["## 6. gate 값", "", "| gate | 값 | 판정 |", "|---|---|---|"] + gate_rows(p, r0, eqs, ug, e)
    # 7. decisions
    L += ["", "## 7. 결정 요약 (`results/DECISIONS.md`)", ""]
    rows = decisions_rows()
    if rows:
        L += ["| # | 상황 | 고른 것 |", "|---|---|---|"] + [f"| {r[0]} | {r[1]} | {r[3]} |" for r in rows]
    # 8. stopped arms
    L += ["", "## 8. 중단한 arm", ""]
    if stopped:
        for a in stopped:
            why = [u for u, v in ug.items() if v["arm"] == a and not v["ok"]]
            if a in (p.get("arms_stopped") or []):
                L.append(f"- {a}: Phase P의 gate 실패 ({[g for g in p['failed'] if p['gates'][g].get('arm') == a]}).")
            elif why:
                L.append(f"- {a}: unit gate 실패 {why}.")
            else:                                                  # excluded from collect: read the unit gate files directly
                failed = []
                for name in C.unit_names(a):
                    g = read_or(C.UNITS / f"{name}.gates.json")
                    if g is not None and not g.get("ok", True):
                        errors = [str(v.get("error", k)) for k, v in g.get("gates", {}).items() if isinstance(v, dict) and not v.get("ok", True)]
                        failed.append(f"{name} ({'; '.join(errors)[:120]})")
                L.append(f"- {a}: collect에서 제외(`--arms {','.join(c['arms'])}`). unit gate 실패: " + ("; ".join(failed) if failed else "없음")
                         + ". 사유는 DECISIONS.md(DEC-18, DEC-20).")
    else:
        L.append("- 없음.")
    L += ["", "## 9. 그림 (`results/figures/`)", ""] + [f"- `{f}` — {d}" for f, d in FIGS.items() if f in figs.get("made", [])] + [""]
    C.write_atomic(R / "RUN_REPORT_IMP3.md", "\n".join(L) + "\n")
    files = sorted(set(q for d in {R, C.RES_FIXED} for q in d.rglob("*") if q.is_file() and q.name != "imp3.json"))
    man = dict(spec="docs/specs/IMP3.md", branch="imp3", results_commit=head, pushed=args.pushed, written=time.strftime("%Y-%m-%d %H:%M:%S"),
               roots=dict(imp3=str(C.IM), results="analysis/imp3/results"),
               inputs={str(q): C.sha256(q) for q in (C.PAIRS, C.S_FOLDS, C.S_SPLITS, C.LABEL_REPORT, C.GNN3_METRICS, C.X182, C.P_REACTIONS)
                       + tuple(C.SPLIT_DIR / f"T1__f{k}.json" for k in range(5)) + tuple(C.GNN3_CV / f"gnn3_fold{k}.parquet" for k in range(5))},
               code={str(q.relative_to(C.REPO)): C.sha256(q) for q in sorted(C.HERE.glob("*.py")) + sorted((C.HERE / "jobs").glob("*"))},
               results={str(q.relative_to(C.REPO)) if str(q).startswith(str(C.REPO)) else str(q): C.sha256(q) for q in files},
               scratch_outputs={str(q): C.sha256(q) for q in [C.ap_pairs_path(k) for k in range(5)] if q.is_file()},
               versions=dict(s0=s0["checks"]["1-9"], environment_r0=r0.get("environment")),
               slurm_jobs=dict(S0=s0.get("slurm_job"), P=p.get("slurm_job"), R0=r0.get("slurm_job"), C=c.get("slurm_job"),
                               E=e.get("slurm_job"), units=sorted(set(units.slurm_job.astype(str))), report=os.environ.get("SLURM_JOB_ID")),
               arm_verdicts=e["arm_verdicts"], lc_verdicts=e["lc_verdicts"], primary=prim.to_dict("records"), stopped_arms=stopped)
    C.write_json(R / "imp3.json", man)
    print(f"wrote {R / 'RUN_REPORT_IMP3.md'} ({len(L)} lines) and {R / 'imp3.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
