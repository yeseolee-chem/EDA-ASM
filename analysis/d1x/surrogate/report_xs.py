#!/usr/bin/env python3
"""report_xs.py — D1XS results/REPORT_D1XS.md (docs/specs/D1XS.md 11-6, 13-4), Korean, tables.

    python report_xs.py primary      # reactot: funnel, D-33 table, primary analysis + sensitivity, new-pair share, limits
    python report_xs.py crossfit     # adds the section "교차 평가(보조)" (swap and crossfit tables)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
WT = HERE.parents[2]
TARGETS = ("barrier", "strain", "inter", "solv")
MARK = "<!-- crossfit -->"


def rj(p):
    return json.loads(Path(p).read_text())


def table(head, rows):
    out = ["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return out


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def analysis_tables(name: str, s: dict) -> list:
    L = [f"분석 `{name}`: 평가 행 {s['n_rows']}, core {s['n_cores']}, λ {', '.join(s['lams'])}", ""]
    L += table(["λ"] + list(TARGETS), [[lam] + [f3(s["MAE"][lam][t]) for t in TARGETS] for lam in s["lams"]])
    t = s["lam0_vs_additive"]
    L += ["", "λ = 0 대 가산 모델 (HH 앵커가 있는 행; ΔMAE = λ0 − 가산, core cluster bootstrap 95 %)", ""]
    L += table(["대상", "n", "MAE λ0", "MAE 가산", "ΔMAE", "95 % 구간", "p", "p (Holm)"],
               [[k, t[k]["n"], f3(t[k]["MAE_surrogate"]), f3(t[k]["MAE_additive"]), f"{t[k]['dMAE']:+.3f}",
                 f"[{t[k]['ci_lo']:+.3f}, {t[k]['ci_hi']:+.3f}]", f"{t[k]['p']:.4f}", f"{t[k].get('p_holm', float('nan')):.4f}"
                 if "p_holm" in t[k] else "–"] for k in TARGETS])
    if s.get("vs_lam0"):
        L += ["", "λ > 0 대 λ = 0 (ΔMAE = λ − λ0)", ""]
        rows = []
        for lam, v in s["vs_lam0"].items():
            for k in TARGETS:
                rows.append([lam, k, f"{v[k]['dMAE']:+.3f}", f"[{v[k]['ci_lo']:+.3f}, {v[k]['ci_hi']:+.3f}]", f"{v[k]['p']:.4f}",
                             f"{v[k]['p_holm']:.4f}" if "p_holm" in v[k] else "–"])
        L += table(["λ", "대상", "ΔMAE", "95 % 구간", "p", "p (Holm)"], rows)
    if "decision" in s:
        d = s["decision"]
        L += ["", f"**판정 (barrier, λ = {d['lam']} 대 λ = 0):** 95 % 상한 < 0 → {d['ci_upper_below_0']}, "
                  f"|ΔMAE| ≥ 2σ_seed ({2 * d['sigma_seed_used']:.3f}) → {d['size_at_least_2_sigma_seed']} ⇒ "
                  f"**{'개선' if d['improved'] else '개선 아님'}** (σ_seed = max(0.022, 반복 SD × √2) = {d['sigma_seed_used']:.3f}; "
                  f"반복에서 {f3(s['sigma_seed']['from_repeats'])}, 반복 {s['sigma_seed']['n_repeats']}개)"]
    if "page_trend_barrier" in s:
        p = s["page_trend_barrier"]
        L += ["", f"Page 추세 검정 (barrier, 열 {', '.join(p['columns'])}): L = {p['L']:.0f}, p = {p['p']:.4g}"]
    c = s.get("conformal_halfwidth_barrier", {})
    L += ["", "90 % split-conformal 반폭 (barrier, kcal/mol): " + ", ".join(f"λ {k} {f3(v)}" for k, v in c.items())]
    return L


def git(*a):
    return subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip()


def cmd_primary() -> int:
    P0, Q, P = rj(RES / "P0_status.json"), rj(RES / "Q_report.json"), rj(RES / "P_report.json")
    S, S1 = rj(RES / "primary" / "summary.json"), rj(RES / "primary_min1" / "summary.json")
    G = rj(RES / "G_add.json")
    T = pd.read_csv(RES / "T_skipped.csv")
    C = pd.read_csv(RES / "P_counts.csv")
    Fn = pd.read_csv(RES / "Q_funnel.csv")
    lp = rj(RES / "L_prep_primary.json")
    L = ["# REPORT_D1XS — D1X 안쪽칸 surrogate: 주 분석", "",
         f"생성 {time.strftime('%F %T')} · 지시서 `docs/specs/D1XS.md` · 브랜치 `d1x` · 보고서 작성 시 HEAD `{git('rev-parse', '--short', 'HEAD')}`",
         f"· Phase A commit `{(RES / 'A_commit.txt').read_text().split(':')[1].split()[0][:8]}` (D1X 라벨 값을 열기 전)", ""]
    L += ["## 1. 행 깔때기", "", f"첫 제출 {P0['n_tasks']}행, 끝남 {P0['n_finished']}, 분류 "
          + ", ".join(f"{k} {v}" for k, v in P0["classes"].items()) + ". TX400949는 사용자 지시로 중단(D-30c, pipeline).", ""]
    L += ["**D-33: 보충 생략** (`T_skipped.csv`)", ""]
    L += table(["쌍극자", "n_d", "ok_d", "t_d", "ok 비율", "부족분", "k_d (내지 않음)"],
               [[r.dipole, r.n_d, r.ok_d, r.t_d, r.ok_ratio, r.shortfall, r.k_d] for r in T.itertuples()])
    L += ["", "Phase G: 12-17 이후 ok 2행 G2 성공(D-34, add1), G-1 통과 (기존 234 토큰 목록 sha256 "
          f"`{G['G1']['listing_sha256'][:8]}`). Phase Q(D-32) 필터 결과 (처음 걸린 필터 기준):", ""]
    piv = Fn[Fn.stage.isin(["ok", "Q-3", "Q-4", "Q-5", "Q-6", "Q-7", "Q-8/Q-9 (P-4, no axis anchor left)"])]
    rows = []
    for (dp, sp), g in piv.groupby(["dipole", "split"], sort=True):
        g = g.set_index("stage")
        rows.append([dp, sp] + [int(g.at[s, "remaining"]) for s in ["ok", "Q-3", "Q-4", "Q-5", "Q-6", "Q-7",
                                                                       "Q-8/Q-9 (P-4, no axis anchor left)"]])
    L += table(["쌍극자", "split", "ok", "Q-3", "Q-4", "Q-5", "Q-6", "Q-7", "P-4 앵커 ≥ 1"], rows)
    x = Q["X"]
    L += ["", f"QV-1/2/3 통과. 처음 걸린 필터: {x['first_fail']}; Q-5 빠짐: {x['q5_missing']}; P-4 짝 {x['p4']['n_pairs']}개 v2 "
          f"{x['p4']['v2']}, mismatch로 버린 앵커 {len(x['p4']['mismatch'])}.", ""]
    L += ["자격 행·평가 행 (9절)", ""]
    L += table(list(C.columns), C.values.tolist())
    info = P["directions"]
    L += ["", "Add 집합: " + "; ".join(f"{d} n = {v['n_eligible']}, λ {', '.join(v['lams'])}" for d, v in info.items()), ""]
    L += ["## 2. 주 분석 (primary: train 행을 더하고 eval 행을 평가)", ""] + analysis_tables("primary", S["primary"])
    L += ["", "### 민감도 (축 앵커 1개 이상, `--min-anchors 1`)", ""] + analysis_tables("primary_min1", S1["primary"])
    L += ["", "## 3. 새 짝의 비중", "",
          "학습 짝 추출은 균일하므로 한 epoch에서 안쪽칸 짝이 뽑히는 기대 비율 = 새 짝 수 / 전체 짝 수.", ""]
    rows = []
    for ens, v in lp["ensembles"].items():
        n_new = v["n_anchor_pairs"]
        rows.append([ens, v["n_add"], n_new, v["L1"]["n_pairs"], f"{n_new / v['L1']['n_pairs']:.4%}"])
    L += table(["앙상블", "Add 행", "새 짝", "전체 짝", "비율"], rows)
    L += ["", "## 4. 한계", "",
          "- 결측이 무작위가 아닐 수 있다: ok 비율이 쌍극자마다 다르다(carbonyl ylide 0.51, azomethine ylide 0.69; 1절).",
          "- 쌍극자 치우침: 평가 행과 Add 행 수가 쌍극자마다 다르다(1절 표).",
          "- 보충 생략(D-33): azomethine ylide 14행, carbonyl ylide 30행이 목표에 못 미친다.",
          "- 평가 행 수가 적어 core cluster bootstrap 구간이 넓다.", "", MARK, ""]
    (RES / "REPORT_D1XS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def cmd_crossfit() -> int:
    rep = (RES / "REPORT_D1XS.md").read_text()
    head = rep.split(MARK)[0]
    C = rj(RES / "crossfit" / "summary.json")
    C1 = rj(RES / "crossfit_min1" / "summary.json")
    L = [MARK, "", "## 5. 교차 평가 (보조, D-31 (2))", "",
         "보조 앙상블(swap: eval 행을 더하고 train 행을 평가)은 주 분석 결과를 commit·push한 뒤에만 학습했다. "
         "crossfit은 두 방향을 합친 것이다(두 방향에 모두 있는 λ만). **주 분석의 결론은 이 결과로 바뀌지 않는다.**", ""]
    for name in ("swap", "crossfit"):
        if name in C:
            L += [f"### {name}", ""] + analysis_tables(name, C[name]) + [""]
    for name in ("swap", "crossfit"):
        if name in C1:
            L += [f"### {name} (민감도, 앵커 1개 이상)", ""] + analysis_tables(f"{name}_min1", C1[name]) + [""]
    (RES / "REPORT_D1XS.md").write_text(head + "\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["primary"]:
        sys.exit(cmd_primary())
    if a == ["crossfit"]:
        sys.exit(cmd_crossfit())
    raise SystemExit(__doc__)
