#!/usr/bin/env python3
"""ABL3 Phase R (docs/specs/ABL3.md 10-2, 10-3): results/RUN_REPORT_ABL3.md (Korean) and the manifest results/abl3.json.
Copy of analysis/imp3/report.py with the sections of ABL3.

    python report.py [--pushed <sha>]       PYENV=reactot (jobs/py.slurm, submitted from analysis/abl3), after figures.py

Reads only results/ (S0, COPY, P, prereg, R0, self-test, X, C, E, figures) and DECISIONS.md. --pushed records the HEAD that
was pushed. When the C / E outputs do not exist or a stop gate failed (spec 11), only the stage table, the gate values, the
decisions and the stop reason are written. No individual compound is named anywhere, so no structure drawing is needed (DEC-16).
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
import ab_common as C  # noqa: E402
import prereg  # noqa: E402

FIGS = {"fig1_ablation": "타깃 4개 small multiples: arm마다 B0 대비 상대 차 r과 95 % CI(가로 막대), 0 % 실선, +5 % 점선, B0S · GNN3R2 행 포함",
        "fig2_structure": "S 묶음: x = 고른 칸의 가중치 수(log, fold 평균), y = P_main MAE(95 % CI); G, A0G, A, B0; 타깃 4개",
        "fig3_consistency": "arm마다 X-1 반대칭 위반과 X-2 이행성 위반(평균, log 축, 바닥 1e-9)"}
CELLS = ["0x64", "0x128", "4x64", "4x128", "6x64", "6x128"]


def n(v) -> str:
    return f"{int(v):,}"


def f3(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.3f}"


def pct(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * float(v):+.1f} %"


def sci(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.1e}"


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


def changed(arm: str) -> str:
    return C.ARM_CONFIG[arm]["changed"] if arm in C.ARM_CONFIG else "이전 모델(기준 짝 + 4출력), 재학습 없음"


def gate_rows(p, r0, st, ug, x, c, e):
    L = []
    if p:
        pg = p["gates"]
        fam = p["families"]
        L += [f"| P-1 | fold별 (학습 반응, test 반응) { {k: (v['n_train'], v['n_test']) for k, v in pg['P-1']['per_fold'].items()} }, 합집합 {C.N_REACTIONS:,} | {'통과' if pg['P-1']['ok'] else 'STOP'} |",
              f"| P-2 | (학습 pool, test pool) { {k: (v['n_train_pool'], v['n_test_pool']) for k, v in pg['P-2']['per_fold'].items()} }; 계열 {fam['n_families']}, 전체 짝 {fam['n_all_pairs']:,} | 보고 (기대값 일치 {pg['P-2']['matches_expected']}) |",
              f"| P-3 | test pool의 ref 짝 { {k: v['n_test_pairs_with_ref'] for k, v in pg['P-3']['per_fold'].items()} }, in_P_main { {k: v['n_in_P_main'] for k, v in pg['P-3']['per_fold'].items()} } | {'통과' if pg['P-3']['ok'] else 'STOP'} |",
              f"| P-4 | 타깃 × ref_sign 대 channel_truth max abs 차 {max(max(v['max_abs_train'], v['max_abs_test']) for v in pg['P-4']['per_fold'].values()):.1e} (≤ 1e-9) | {'통과' if pg['P-4']['ok'] else 'STOP'} |",
              f"| P-5 | 같은 core {all(v['same_core'] for v in pg['P-5']['per_fold'].values())}, inner 걸친 행 {sum(v['crossing_rows'] for v in pg['P-5']['per_fold'].values())}, 중복 {sum(v['duplicates'] for v in pg['P-5']['per_fold'].values())} | {'통과' if pg['P-5']['ok'] else 'STOP'} |"]
    if r0:
        L += [f"| R0-1 | 고른 칸 {r0['R0-1']['chosen']['cell']}, best_epoch {r0['R0-1']['chosen']['best_epoch']} (GNN3R2 {r0['R0-1']['gnn3r2']['cell']}, {r0['R0-1']['gnn3r2']['best_epoch']}) | {'통과' if r0['R0-1']['ok'] else '불일치'} |",
              f"| R0-2 | max abs Δyhat {r0['R0-2']['max_abs_yhat']:.2e}, max abs Δsd {r0['R0-2']['max_abs_seed_sd']:.2e} (≤ 1e-6) | {'통과' if r0['R0-2']['ok'] else '실패 → R0-3'} |",
              f"| R0-3 | MAE 차 { {t: round(v['diff'], 5) for t, v in r0['R0-3']['mae'].items()} } (≤ 0.005) | {'통과' if r0['R0-3']['ok'] else 'STOP'} |",
              f"| R0 GPU | {r0.get('environment', {}).get('gpu')} (GNN3R2: {r0.get('gnn3r2_environment', {}).get('gpu')}) | 판정 {r0.get('verdict')} |"]
    if st:
        ck = st["checks"]
        c1 = {a: sci(v["anti_max"]) for a, v in ck["C-1"]["per_arm"].items()}
        c4 = {a: sci(v["max_change"]) for a, v in ck["C-4"]["per_arm"].items() if "max_change" in v}
        c4_control = {k: sci(v) for k, v in ck["C-4"]["per_arm"]["B0_control"].items() if k != "ok"}
        c6 = {a: sci(v["anti_max"]) for a, v in ck["C-6"]["per_arm"].items()}
        L += [f"| C-1 | 반대칭 max {c1} (≤ 1e-9) | {'통과' if ck['C-1']['ok'] else '실패'} |",
              f"| C-2 | DIFF 이행성 max {ck['C-2']['max_abs']:.1e} | {'통과' if ck['C-2']['ok'] else '실패'} |",
              f"| C-3 | SumBarrier 합 차 {ck['C-3']['max_abs']:.1e}, scale 전 forward 오류 {ck['C-3']['forward_before_scale_raises']} | {'통과' if ck['C-3']['ok'] else '실패'} |",
              f"| C-4 | 불변 max 변화 {c4}; B0 대조 {c4_control} | {'통과' if ck['C-4']['ok'] else '실패'} |",
              f"| C-5 | 순서 같음 {ck['C-5']['reference']['same_order']} / {ck['C-5']['pool']['same_order']}, 뒤집힌 짝 {ck['C-5']['reference']['n_reversed_without_swap']} / {ck['C-5']['pool']['n_reversed_without_swap']} | {'통과' if ck['C-5']['ok'] else '실패'} |",
              f"| C-6 | PLAIN 비반대칭 {c6} (≥ 1e-6) | {'통과' if ck['C-6']['ok'] else '실패'} |",
              f"| C-7 | predict_pairs_fast 대 forward max { max(v['max_abs'] for v in ck['C-7']['per_arm'].values()):.1e} | {'통과' if ck['C-7']['ok'] else '실패'} |",
              f"| C-8 | pool scale 차 {ck['C-8']['max_abs']:.1e} (≤ 1e-12) | {'통과' if ck['C-8']['ok'] else '실패'} |"]
    for a in C.ARMS:
        us = [u for u, v in ug.items() if v["arm"] == a]
        if not us:
            continue
        for k in ("A-1", "A-2", "A-3", "A-4", "A-div", "training"):
            vals = [ug[u]["gates"][k] for u in us if k in ug[u]["gates"]]
            if not vals:
                continue
            ok = all(v.get("ok") for v in vals)
            if k == "A-div":
                n_div = sum(v.get("n", 0) for v in vals)
                if n_div == 0:
                    continue
                extra = f"발산한 튜닝 칸 {n_div}개 (val = ∞로 제외): " + "; ".join(f"{u}: {', '.join(ug[u]['gates'][k].get('cells', []))}" for u in us if ug[u]["gates"].get(k, {}).get("n"))
            elif k == "A-1":
                extra = f"누출 {all(v.get('leak_ok') for v in vals)}, 유한 {all(v.get('finite') for v in vals)}, 최종 pool = 표 전체 {all(v.get('final_pool_is_whole_table') for v in vals)}"
            elif k == "A-2":
                extra = f"M-1 최대 {max(v.get('m1_max', 0) for v in vals):.1e} kcal/mol" + ("" if vals[0].get("required") else " (기록만)")
            elif k == "A-3":
                extra = f"max abs |barrier − Σ| {max(v.get('max_abs', 0) for v in vals):.1e}" + ("" if vals[0].get("required") else " (기록만)")
            elif k == "A-4":
                extra = f"행 수 {[v.get('n_rows') for v in vals]}"
            else:
                extra = "; ".join(str(v.get("error", ""))[:80] for v in vals)
            L.append(f"| {k} ({a}) | unit {len(vals)}개 {extra} | {'통과' if ok else 'STOP'} |")
    if x and isinstance(x.get("arms"), dict):
        for a, rec in x["arms"].items():
            L.append(f"| X-1 · X-2 ({a}) | 반대칭 평균 {rec['x1']['anti']['mean']:.1e} 최대 {rec['x1']['anti']['max']:.1e}, 자기 {rec['x1']['self']['max']:.1e}; "
                     f"이행성 평균 {rec['x2']['mean']:.1e} 최대 {rec['x2']['max']:.1e}; 0이어야 함 X-1 {rec['expect_zero']['x1']} X-2 {rec['expect_zero']['x2']} | "
                     f"{'통과' if rec['x1_ok'] and rec['x2_ok'] else '구현 오류'} |")
    if c and c.get("gates"):
        g = c["gates"]
        L += [f"| C-1 (모으기) | 짝 집합 · fold = GNN3R2 (8,175): 실패 모델 {g['C-1']['failed_models'] or '없음'} | {'통과' if g['C-1']['ok'] else 'STOP'} |",
              f"| C-2 (모으기) | y 대 channel_truth max {max(g['C-2']['per_model'].values()):.1e} (≤ 1e-9) | {'통과' if g['C-2']['ok'] else 'STOP'} |",
              f"| C-3 (모으기) | NaN 없음 {g['C-3']['finite_fam']} / {g['C-3']['finite_ref']} | {'통과' if g['C-3']['ok'] else 'STOP'} |"]
    if e and e.get("gates"):
        L.append(f"| E-0 | GNN3R2 metrics 재현 최대 차 {max(e['gates']['E-0']['max_abs'].values()):.1e} (≤ 1e-12) | {'통과' if e['gates']['E-0']['ok'] else 'STOP'} |")
    return L


def interpretation(verdicts: dict, prim: pd.DataFrame) -> list[str]:
    """9-3: the sentences whose condition holds under the arm verdicts (REF 'arm이 낫다' = any REF target verdict)."""
    out = []
    for arms, wanted, sentence in C.INTERPRETATION:
        arm_list, want_list = arms.split("|"), wanted.split("|")
        if any(a not in verdicts for a in arm_list):
            continue
        if wanted == "arm이 낫다":
            rows = prim[(prim.arm == arm_list[0]) & (prim.verdict == "arm이 낫다")]
            if len(rows):
                out.append(f"- **{arms}**: {sentence} — " + ", ".join(f"{r.target} r = {pct(r.r)} [{pct(r.r_lo)}, {pct(r.r_hi)}]" for r in rows.itertuples()))
            continue
        if all(verdicts[a] == w for a, w in zip(arm_list, want_list)):
            condition = " · ".join(f"{a} “{w}”" for a, w in zip(arm_list, want_list))
            out.append(f"- **{condition}**: {sentence}")
    return out or ["- 해석 표의 조건에 맞는 행이 없다(모든 arm이 \"B0가 필요\"이고 REF에 \"arm이 낫다\"가 없음): 바꾼 부품마다 B0의 정확도가 떨어진다."]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pushed", default=None)
    args = ap.parse_args()
    R = C.RES
    s0, cp, p = read_or(C.S0_JSON, {}), read_or(C.COPY_JSON, {"files": []}), read_or(C.P_REPORT, {})
    pr = read_or(C.PREREG_JSON, {"sha256": {}})
    r0, st = read_or(C.R0_CHECK, {}), read_or(C.SELFTEST, {})
    x, c, e = read_or(C.X_REPORT, {}), read_or(R / "C_report.json", {}), read_or(R / "E_report.json", {})
    if not isinstance(x.get("arms"), dict):                   # the units-missing X record carries arms_requested, not arms
        x["arms"] = {}
    units = csv_or(R / "C_units.csv")
    figs = read_or(R / "figures" / "F_report.json", {})
    figs_ok = bool(figs) and all((R / "figures" / f"{f}.{ext}").is_file() for f in figs.get("made", []) for ext in ("pdf", "png", "csv"))
    head = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    try:
        prereg.gate()
        g_ok = True
    except SystemExit:
        g_ok = False
    complete = bool(c.get("arms") and e.get("all_pass") and units is not None and not c.get("stop"))
    ug = c.get("unit_gates", {})
    stopped = dict(c.get("stopped_arms") or {})
    for a in C.ARMS:
        if c and a not in (c.get("arms") or []) and a not in stopped:
            stopped[a] = ["collect에서 제외 또는 unit 없음"]
    wobble = bool(e.get("seed_wobble"))

    def arm_row(a):
        u = units[units.arm == a] if units is not None else pd.DataFrame()
        if a in stopped or len(u) == 0:
            return f"| {a} 학습 | {'중단' if c else '없음'} | {changed(a)}; {'8절 참조' if c else '아직 모으지 않음'} |"
        ok = len(u) == 5 and bool(u.gates_ok.all())
        failed = sorted(u[~u.gates_ok.astype(bool)].name) if not u.gates_ok.all() else []
        return f"| {a} 학습 | {'통과' if ok else 'STOP'} | {changed(a)}; unit {len(u)}/5, gate {'모두 통과' if not failed else '실패 ' + str(failed)} |"
    L = ["# ABL3 실행 보고 — 기준 없는 3출력 모델(B0)과 부품을 하나씩 바꾼 ablation", ""]
    if wobble:
        b0s = e.get("b0s_r", {})
        L += [f"> **seed만 바꿔도 5 % 넘게 흔들린다.** B0S의 r 95 % 구간: " + ", ".join(f"{t} [{pct(v['r_lo'])}, {pct(v['r_hi'])}]" for t, v in b0s.items())
              + ". 아래 arm 판정에는 \"판정 보류\"를 함께 표시한다(9-2).", ""]
    L += [f"- 지시서 `docs/specs/ABL3.md` · 브랜치 `abl3` · 결과 commit `{head[:8]}`" + (f" · push한 HEAD `{args.pushed}`" if args.pushed else ""),
          f"- scratch `{C.AB}` (unit, pool 표, C_fam), 결과 `analysis/abl3/results/`, manifest `results/abl3.json`, 사전 등록 `results/PREREG_ABL3.md`",
          "- B0 = 같은 계열 안 모든 짝으로 학습 + 출력 3개(strain, inter, solv; barrier = 합) + loss B안(4열 L1) + GNN3 구조. "
          "arm 11개는 B0에서 하나씩만 바꾼다. 참고 행 GNN3R2 = 이전 모델(기준 짝 + 4출력)의 CV 예측. 평가는 모두 P_main(H 기준 짝 6,978개, 44 core), 채점 코드 `gnn3.metrics`.", "",
          "## 1. 단계별 판정", "", "| 단계 | 판정 | 비고 |", "|---|---|---|",
          f"| 1 시작 조건 | {'통과' if s0.get('all_pass') else ('STOP' if s0 else '없음')} | 1-1 … 1-8 |",
          f"| P pool 표 | {'통과' if p and not p.get('stop') else ('STOP' if p else '없음')} | P-1 … P-5; 계열 {p.get('families', {}).get('n_families')}, 전체 짝 {p.get('families', {}).get('n_all_pairs')}, 기대값 일치 {p.get('gates', {}).get('P-2', {}).get('matches_expected')} |",
          f"| G 사전 등록 | {'통과' if g_ok else 'STOP'} | 등록 sha256 {len(pr['sha256'])}개 = 현재 파일 |",
          f"| R0 재현 검사 | {r0.get('verdict', '없음')} | R0-2 max abs Δyhat {r0.get('R0-2', {}).get('max_abs_yhat', float('nan')):.2e} kcal/mol, GPU {r0.get('environment', {}).get('gpu', '?')} |",
          f"| 자체 검사 C-1 … C-8 | {'통과' if st.get('all_pass') else ('실패 ' + str(st.get('failed')) if st else '없음')} | CPU float64 |"]
    L += [arm_row(a) for a in C.ARMS]
    L += [f"| X 일관성 | {'통과' if x.get('all_pass') else ('없음' if not x else '구현 오류 ' + str(x.get('implementation_errors')))} | arm {list((x.get('arms') or {}).keys())} |",
          f"| C 모으기 | {'통과' if c.get('all_pass') else ('없음' if not c else ('STOP' if c.get('stop') else 'arm 중단 ' + str(list(c.get('stopped_arms') or {}))))} | unit {c.get('n_units', 0)}개, arm {c.get('arms')} |",
          f"| E 평가·비교 | {'통과' if e.get('all_pass') else ('없음' if not e else 'STOP')} | " + (f"E-0 최대 차 {max(e['gates']['E-0']['max_abs'].values()):.1e}" if e.get("gates") else "") + " |",
          f"| F 그림 | {'통과' if figs_ok else ('없음' if not figs else 'STOP')} | {len(figs.get('made', []))}개 × PDF·PNG·CSV |", ""]
    if not complete:
        L += ["## 2. 중단 · 미완료", "", f"- C/E 결과가 없거나 통과하지 않았다: C {c.get('failed') or ('없음' if not c else 'ok')} (stop {c.get('stop')}), "
              f"E {e.get('failed') or ('없음' if not e else 'ok')}.", "", "## 6. gate 값", "", "| gate | 값 | 판정 |", "|---|---|---|"] + gate_rows(p, r0, st, ug, x, c, e)
        L += ["", "## 7. 결정 요약 (`results/DECISIONS.md`)", "", "| # | 상황 | 고른 것 |", "|---|---|---|"] + [f"| {r[0]} | {r[1]} | {r[3]} |" for r in decisions_rows()]
        L += ["", "## 8. 중단한 arm", ""] + ([f"- {a}: {why}" for a, why in stopped.items()] or ["- 없음."]) + [""]
        C.write_atomic(R / "RUN_REPORT_ABL3.md", "\n".join(L) + "\n")
        print(f"wrote {R / 'RUN_REPORT_ABL3.md'} (stop report, {len(L)} lines)")
        return 0
    prim = pd.read_csv(R / "E_primary.csv")
    sec = pd.read_csv(R / "E_secondary.csv")
    met = pd.read_csv(R / "E_metrics.csv")
    rank = pd.read_csv(R / "E_rank.csv")
    cost = pd.read_csv(R / "E_cost.csv")
    cons = csv_or(R / "E_consistency.csv")
    ablations = e["ablations"]
    verdicts = e["arm_verdicts"]
    # 2. B0 performance
    g_vs = sec[sec.comparison == "GNN3R2 vs B0"]
    tfam = sec[sec.comparison == "B0 T_fam MAE"].set_index("target")
    L += ["## 2. B0 성능 (GNN3R2와 나란히)", "", "| 집합 | 타깃 | n | MAE B0 | MAE GNN3R2 | GNN3R2 − B0 (95 % CI) | r (95 % CI) |", "|---|---|---|---|---|---|---|"]
    for (st_, sub), g in g_vs.groupby(["eval_set", "subset"], sort=False):
        for r in g.itertuples():
            L.append(f"| {st_} {sub} | {r.target} | {n(r.n)} | {f3(r.mae_versus)} | {f3(r.mae_model)} | {r.d:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {pct(r.r)} [{pct(r.r_lo)}, {pct(r.r_hi)}] |")
    L += ["", "| T_fam (계열 안 모든 test 짝) | 타깃 | n | MAE B0 (95 % CI) | MAE(0 예측) |", "|---|---|---|---|---|"]
    for t in C.CHANNELS:
        r = tfam.loc[t]
        L.append(f"| T_fam | {t} | {n(r.n)} | {f3(r.mae_model)} [{f3(r.ci_lo)}, {f3(r.ci_hi)}] | {f3(r.mae_zero)} |")
    L += ["", "- r = (MAE(GNN3R2) − MAE(B0)) / MAE(B0); 양수면 B0가 낮다. GNN3R2 행은 참고이며 판정을 붙이지 않는다. T_fam은 큰 계열이 짝 수로 더 무겁게 들어간다.", ""]
    # 3. primary
    L += ["## 3. 주 비교 (사전 등록, P_main · 위치 all, 기준 = B0)", "",
          "| arm | 무엇을 바꿨나 | 타깃 | MAE B0 | MAE arm | d = arm − B0 (95 % CI) | r (95 % CI) | Holm p | 타깃 판정 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in prim.itertuples():
        L.append(f"| {r.arm} | {r.changed} | {r.target} | {f3(r.mae_b0)} | {f3(r.mae_arm)} | {r.d:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                 f"{pct(r.r)} [{pct(r.r_lo)}, {pct(r.r_hi)}] | {r.p_holm:.3g} | {r.verdict} |")
    L += ["", "| arm | 무엇을 바꿨나 | arm 판정 | r 상한 최대 |", "|---|---|---|---|"]
    for a in ablations:
        rows = prim[prim.arm == a]
        L.append(f"| {a} | {changed(a)} | **{rows.arm_verdict_shown.iloc[0]}** | {pct(rows.r_hi.max())} |")
    n_main = f"{n(prim.n.iloc[0])} 기준 짝, core {prim.n_cores.iloc[0]}개" if len(prim) else f"{C.P_MAIN_N:,} 기준 짝, core {C.P_MAIN_CORES}개 (비교할 arm 없음)"
    L += ["", f"- n = {n_main}. core bootstrap {C.BOOT_N}번, seed {C.BOOT_SEED}. Holm은 arm마다 타깃 4개. "
          f"타깃 판정: d > 0 ∧ Holm p < 0.05 \"B0가 낫다\", d < 0 ∧ Holm p < 0.05 \"arm이 낫다\", 그 밖 \"차이 없음\". "
          f"arm 판정: 타깃 4개 모두 r 상한 ≤ +{100 * C.EQUIVALENT_MARGIN:.0f} % → \"동등\"(B0를 이 arm으로 바꿔도 된다), 그 밖 \"B0가 필요\".", ""]
    # 4. interpretation
    L += ["## 4. 해석 (9-3 표에 대입)", ""] + interpretation(verdicts, prim) + [""]
    # 5. secondary
    L += ["## 5. 보조 표 (설명용)", ""]
    tf = sec[(sec.comparison.str.endswith("vs B0")) & (sec.eval_set == "T_fam")]
    L += ["**T_fam — 계열 안 모든 test 짝에서 arm 대 B0** (core bootstrap; 큰 계열이 짝 수로 더 무겁게 들어감)", "",
          "| arm | 타깃 | n | MAE B0 | MAE arm | d (95 % CI) | r (95 % CI) | Holm p | 방향 (설명용) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in tf.itertuples():
        L.append(f"| {r.model} | {r.target} | {n(r.n)} | {f3(r.mae_versus)} | {f3(r.mae_model)} | {r.d:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                 f"{pct(r.r)} [{pct(r.r_lo)}, {pct(r.r_hi)}] | {r.p_holm:.3g} | {r.direction} |")
    if cons is not None and len(cons):
        ca = cons[cons.target == "all"]
        L += ["", "**X-1 반대칭 위반 · X-2 이행성 위반** (test 반응, kcal/mol; 최종 5개 평균)", "",
              "| arm | 무엇을 바꿨나 | X-1 평균 | X-1 p95 | X-1 최대 | f(a,a) 최대 | X-2 평균 | X-2 p95 | X-2 최대 | 0이어야 함 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in ca.itertuples():
            zero = ("X-1 " if r.expect_zero_x1 else "") + ("X-2" if r.expect_zero_x2 else "")
            L.append(f"| {r.arm} | {r.changed} | {sci(r.anti_mean)} | {sci(r.anti_p95)} | {sci(r.anti_max)} | {sci(r.self_max)} | {sci(r.trans_mean)} | {sci(r.trans_p95)} | {sci(r.trans_max)} | {zero or '—'} |")
    pos = sec[(sec.comparison.str.endswith("vs B0")) & (sec.eval_set == "P_main") & sec.subset.isin(["p", "m", "o", "direct"])]
    L += ["", "**위치별 (P_main p / m / o / direct), arm 대 B0** (Holm은 각 행 묶음의 타깃 4개 안; 방향은 설명용)", "",
          "| arm | 위치 | 타깃 | n | MAE B0 | MAE arm | d (95 % CI) | Holm p | 방향 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in pos.itertuples():
        L.append(f"| {r.model} | {r.subset} | {r.target} | {n(r.n)} | {f3(r.mae_versus)} | {f3(r.mae_model)} | {r.d:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.p_holm:.3g} | {r.direction} |")
    other = sec[(sec.comparison.str.endswith("vs B0")) & ((sec.eval_set == "test_all") | sec.subset.isin(["R1", "R2"]))]
    L += ["", "**test_all · series · anchor, arm 대 B0**", "", "| arm | 집합 | 부분 | 타깃 | n | MAE B0 | MAE arm | d (95 % CI) | Holm p | 방향 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in other.itertuples():
        L.append(f"| {r.model} | {r.eval_set} | {r.subset} | {r.target} | {n(r.n)} | {f3(r.mae_versus)} | {f3(r.mae_model)} | {r.d:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.p_holm:.3g} | {r.direction} |")
    models = ["B0"] + ablations + [C.REFERENCE_MODEL]
    z = sec[(sec.comparison == "zero predictor") & (sec.subset == "all")]
    L += ["", "**0 예측 대비 개선율** (P_main all; 1 − MAE / MAE(0))", "", "| 타깃 | MAE(0) | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for t in C.CHANNELS:
        gg = z[z.target == t].set_index("model")
        L.append(f"| {t} | {f3(gg.mae_versus.iloc[0])} | " + " | ".join(f"{f3(gg.loc[m, 'mae_model'])} ({100 * gg.loc[m, 'improvement_rate']:.1f} %)" if m in gg.index else "" for m in models) + " |")
    sl = sec[sec.comparison == "shrinkage slope"]
    L += ["", "**수축 기울기** (P_main, y에 대한 yhat의 OLS 기울기; 1이면 수축 없음)", "", "| 타깃 | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for t in C.CHANNELS:
        gg = sl[sl.target == t].set_index("model")
        L.append(f"| {t} | " + " | ".join(f3(gg.loc[m, "slope"]) if m in gg.index else "" for m in models) + " |")
    sa = met[(met.eval_set == "P_main") & (met.pos == "all")]
    L += ["", "**Pearson r · 부호 정확도** (P_main all; 부호는 |y| ≥ 1 kcal/mol 짝)", "", "| 타깃 | " + " | ".join(f"{m} r / 부호" for m in models) + " |", "|---|" + "---|" * len(models)]
    for t in C.CHANNELS:
        gg = sa[sa.target == t].set_index("model")
        L.append(f"| {t} | " + " | ".join(f"{f3(gg.loc[m, 'r'])} / {f3(gg.loc[m, 'sign_acc'])}" if m in gg.index else "" for m in models) + " |")
    L += ["", "**계열 안 장벽 순위** (`M.ranking_table`, P_sens_ref, para)", "", "| 모델 | 계열 수 | top-1 (무작위) | top-3 (무작위) | Spearman 중앙값 |", "|---|---|---|---|---|"]
    for r in rank[rank.scope == "para"].itertuples():
        L.append(f"| {r.model} | {r.n_families} | {f3(r.lowest_top1)} ({f3(r.lowest_top1_random)}) | {f3(r.lowest_top3)} ({f3(r.lowest_top3_random)}) | {f3(r.spearman_median)} |")
    pcols = [c_ for c_ in CELLS if f"n_parameters_{c_}" in cost.columns]
    L += ["", "**가중치 수와 계산 비용**", "", "| arm | 무엇을 바꿨나 | unit 수 | wall 합(h) | fit 합(h) | 고른 칸 | best_epoch | 가중치(고른 칸, fold 평균) | "
          + " | ".join(f"초/epoch {c_}" for c_ in pcols) + " |", "|---|---|---|---|---|---|---|---|" + "---|" * len(pcols)]
    for r in cost.itertuples():
        L.append(f"| {r.arm} | {changed(r.arm)} | {r.n_units} | {r.wall_hours_total:.1f} | {r.fit_hours_total:.1f} | {r.chosen_cells} | {r.best_epochs} | {n(r.n_parameters_chosen_mean)} | "
                 + " | ".join("" if pd.isna(getattr(r, f"sec_per_epoch_{c_}")) else f"{getattr(r, f'sec_per_epoch_{c_}'):.1f}" for c_ in pcols) + " |")
    L += ["", f"- GPU: {c.get('gpus')}. 초/epoch는 튜닝 fit의 평균(pool arm은 검증 V_fam 예측 포함). unit별 값은 `results/C_units.csv`.", ""]
    # 6. gates
    L += ["## 6. gate 값", "", "| gate | 값 | 판정 |", "|---|---|---|"] + gate_rows(p, r0, st, ug, x, c, e)
    L += ["", "## 7. 결정 요약 (`results/DECISIONS.md`)", ""]
    rows = decisions_rows()
    if rows:
        L += ["| # | 상황 | 고른 것 |", "|---|---|---|"] + [f"| {r[0]} | {r[1]} | {r[3]} |" for r in rows]
    L += ["", "## 8. 중단한 arm", ""] + ([f"- {a}: {why}" for a, why in stopped.items()] or ["- 없음."])
    L += ["", "## 9. 그림 (`results/figures/`)", ""] + [f"- `{f}` — {d}" for f, d in FIGS.items() if f in figs.get("made", [])] + [""]
    C.write_atomic(R / "RUN_REPORT_ABL3.md", "\n".join(L) + "\n")
    files = sorted(set(q for d in {R, C.RES_FIXED} for q in d.rglob("*") if q.is_file() and q.name != "abl3.json"))
    man = dict(spec="docs/specs/ABL3.md", branch="abl3", results_commit=head, pushed=args.pushed, written=time.strftime("%Y-%m-%d %H:%M:%S"),
               roots=dict(abl3=str(C.AB), results="analysis/abl3/results"),
               inputs={str(q): C.sha256(q) for q in (C.PAIRS, C.S_FOLDS, C.S_SPLITS, C.LABEL_REPORT, C.GNN3_METRICS, C.X182, C.P_REACTIONS)
                       + tuple(C.SPLIT_DIR / f"T1__f{k}.json" for k in range(5)) + tuple(C.GNN3_CV / f"gnn3_fold{k}.parquet" for k in range(5))},
               code={str(q.relative_to(C.REPO)): C.sha256(q) for q in sorted(C.HERE.glob("*.py")) + sorted((C.HERE / "jobs").glob("*"))},
               results={str(q.relative_to(C.REPO)) if str(q).startswith(str(C.REPO)) else str(q): C.sha256(q) for q in files},
               scratch_outputs={str(q): C.sha256(q) for q in C.p_outputs() if q.is_file() and not str(q).startswith(str(C.REPO))},
               c_fam=c.get("c_fam"), versions=dict(s0=s0.get("checks", {}).get("1-7"), environment_r0=r0.get("environment")),
               slurm_jobs=dict(S0=s0.get("slurm_job"), P=p.get("slurm_job"), R0=r0.get("slurm_job"), selftest=st.get("slurm_job"), X=x.get("slurm_job"),
                               C=c.get("slurm_job"), E=e.get("slurm_job"), units=sorted(set(units.slurm_job.astype(str))), report=os.environ.get("SLURM_JOB_ID")),
               arm_verdicts=verdicts, seed_wobble=wobble, primary=prim.to_dict("records"), stopped_arms=stopped)
    C.write_json(R / "abl3.json", man)
    print(f"wrote {R / 'RUN_REPORT_ABL3.md'} ({len(L)} lines) and {R / 'abl3.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
