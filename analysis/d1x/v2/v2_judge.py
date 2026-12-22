#!/usr/bin/env python3
"""v2_judge.py - D1XV2 (docs/specs/D1XV2.md 8): non-additivity of the new rows and the registered test.

    python v2_judge.py selftest   # the same calculation on the 94 v1 rows; must give the registered v1 values
    python v2_judge.py run        # after Phase C: results/V_na.csv, results/V_verdict.json

NA_c = E_c(X,Y) - E_c(X,H) - E_c(H,Y) + E_c(H,H) for c = strain, inter, solv, barrier (kcal/mol).
E(X,Y): labels_d1x_3ch.parquet; the three D1 references: analysis/espb/results/P_reactions.csv, by the rxn ids fixed in
rows_v2.csv before any new label existed. Runs in reactot. Exit 3 = STOP.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import x_common as C  # noqa: E402

CH = ("strain", "inter", "solv", "barrier")
B, SEED = 10000, 20261222
MIN_CORES = 5
RULE_NA = {"near": -6.16, "far": -1.18}                      # mean barrier NA of the 94 v1 rows; frozen prediction
V1 = dict(n_near=55, n_far=39, D=-5.14, lo=-6.47, hi=-3.41, cores=10)
RULE = {
    "가까운 쪽 / 먼 쪽": "생성물에서 두 아릴 고리 사이의 최단 결합 수. 골격 A, B, C는 3이면 가까움, 4면 멂. 골격 D는 4면 가까움, 5면 멂 (rows_v2.csv의 side)",
    "비가산성": "NA = E(X,Y) - E(X,H) - E(H,Y) + E(H,H). 주 판정은 장벽 NA",
    "주 판정": "새 행만 쓴다. D = core(쌍극자/골격) 안에서 (가까운 쪽 평균 - 먼 쪽 평균)을 n1 n2/(n1+n2)로 가중 평균. "
             "core를 복원 추출한 bootstrap 10,000회(seed 20261222)의 95 % 구간 [L, U]",
    "판정 기준": "U < 0이면 '확인', L > 0이면 '반대', 그 밖은 '불분명'. 두 쪽이 다 있는 core가 5개 미만이면 '불분명'",
    "빼는 행": "ok가 아닌 행, 그리고 D1과 같이 flag_short_forming 또는 flag_regio_ambiguous인 ok 행",
    "보조 (판정에 쓰지 않음)": "채널별 D, 골격 D를 뺀 D, 같은 칸의 가까운 쪽 - 먼 쪽 (v1 행과 짝), 더하기 예측과 장벽 순서가 뒤집힌 칸 수, 규칙 예측의 MAE",
    "규칙이 미리 내는 예측": "가까운 쪽 NA = -6.16, 먼 쪽 NA = -1.18 kcal/mol (v1 94행의 평균)",
    "모델 비교 (다음 지시서)": "아래 고정한 가중치의 망 5개 평균으로 새 행의 NA를 예측해 MAE와 상관계수를 규칙 예측과 비교한다. "
                      "이 가중치는 새 라벨로 다시 학습하거나 고르지 않는다",
}


def d1_table():
    return pd.read_csv(C.REPO / "analysis" / "espb" / "results" / "P_reactions.csv",
                       usecols=["rxn_id", *CH], float_precision="round_trip").set_index("rxn_id")


def na_table(ids, side, core, anchors, labels, D1):
    """One row per id: E, additive value and NA for the four values. anchors = [(XH, HY, HH), ...] rxn ids."""
    out = []
    for j, s, k, (xh, hy, hh) in zip(ids, side, core, anchors):
        rec = dict(job_id=j, side=s, core=k)
        for c in CH:
            add = D1.at[xh, c] + D1.at[hy, c] - D1.at[hh, c]
            rec[f"E_{c}"], rec[f"add_{c}"], rec[f"NA_{c}"] = labels.at[j, c], add, labels.at[j, c] - add
        out.append(rec)
    return pd.DataFrame(out)


def interval(num, wt):
    """Weighted mean of per-core values num/wt with a core bootstrap: (estimate, L, U, cores used)."""
    num, wt = np.asarray(num, float), np.asarray(wt, float)
    if not (wt > 0).any():
        return dict(D=None, lo=None, hi=None, cores=0)
    W = np.random.default_rng(SEED).multinomial(len(wt), [1 / len(wt)] * len(wt), size=B)
    den = W @ wt
    keep = den > 0
    lo, hi = np.percentile((W @ num)[keep] / den[keep], [2.5, 97.5])
    return dict(D=float(num.sum() / wt.sum()), lo=float(lo), hi=float(hi), cores=int((wt > 0).sum()))


def near_minus_far(T, col="NA_barrier"):
    num, wt = [], []
    for _, g in T.groupby("core"):
        a, b = g.loc[g.side == "near", col], g.loc[g.side == "far", col]
        w = len(a) * len(b) / (len(a) + len(b))
        wt.append(w)
        num.append(w * (a.mean() - b.mean()) if w else 0.0)
    return interval(num, wt)


def verdict(r):
    if r["D"] is None or r["cores"] < MIN_CORES:
        return "불분명"
    return "확인" if r["hi"] < 0 else "반대" if r["lo"] > 0 else "불분명"


def v1_rows():
    R = pd.read_csv(HERE / "rows_v2.csv")
    R = R[R.v1_rxn_XH.notna()]
    L = pd.read_parquet(HERE.parent / "results" / "labels_d1x_3ch.parquet").set_index("job_id")
    other = {"near": "far", "far": "near"}
    anc = [tuple(int(x) for x in t) for t in R[["v1_rxn_XH", "v1_rxn_HY", "v1_rxn_HH"]].itertuples(index=False)]
    return na_table(R.v1_job_id, [other[s] for s in R.side], R.dipole + "/" + R.skeleton, anc, L, d1_table())


def selftest():
    T = v1_rows()
    r = near_minus_far(T)
    m = T.groupby("side").NA_barrier.mean()
    got = dict(n_near=int((T.side == "near").sum()), n_far=int((T.side == "far").sum()), mean_near=round(m["near"], 2),
               mean_far=round(m["far"], 2), **{k: round(v, 2) for k, v in r.items()})
    ok = (got["n_near"], got["n_far"], got["cores"]) == (V1["n_near"], V1["n_far"], V1["cores"]) \
        and all(abs(got[k] - V1[k]) <= 0.05 for k in ("D", "lo", "hi")) \
        and abs(got["mean_near"] - RULE_NA["near"]) <= 0.01 and abs(got["mean_far"] - RULE_NA["far"]) <= 0.01
    if not ok:
        print("STOP: selftest", got, "registered", V1, RULE_NA)
        raise SystemExit(3)
    return got


def run():
    ref = selftest()
    R = pd.read_csv(HERE / "rows_v2.csv").set_index("job_id", drop=False)
    L = pd.read_parquet(C.RES / "labels_d1x_3ch.parquet").set_index("job_id")
    rec = {r["job_id"]: r for r in json.loads((C.RES / "labels_d1x.json").read_text())}
    if set(L.index) != set(rec) or not set(L.index) <= set(R.job_id):
        print("STOP: labels_d1x.json / labels_d1x_3ch.parquet / rows_v2.csv do not match")
        return 3
    flagged = [j for j in L.index if any((rec[j].get("flags") or {}).get(f) for f in ("flag_short_forming", "flag_regio_ambiguous"))]
    use = R[R.job_id.isin(set(L.index) - set(flagged))]
    anc = [tuple(int(x) for x in t) for t in use[["rxn_XH", "rxn_HY", "rxn_HH"]].itertuples(index=False)]
    T = na_table(use.job_id, use.side, use.dipole + "/" + use.skeleton, anc, L, d1_table())
    T["v1_job_id"] = list(use.v1_job_id)
    main = near_minus_far(T)
    # secondary: report only
    chan = {c: near_minus_far(T, f"NA_{c}") for c in ("strain", "inter", "solv")}
    no_d = near_minus_far(T[~T.core.str.endswith("/D")])
    P = T.merge(v1_rows(), left_on="v1_job_id", right_on="job_id", suffixes=("", "_v1"))
    sgn = np.where(P.side == "near", 1.0, -1.0)
    P["d_NA"] = sgn * (P.NA_barrier - P.NA_barrier_v1)       # near minus far in the same cell
    P["gap_dft"] = sgn * (P.E_barrier - P.E_barrier_v1)
    P["gap_add"] = sgn * (P.add_barrier - P.add_barrier_v1)
    g = P.groupby("core").d_NA
    pair = dict(n_cells=len(P), **interval(g.sum(), g.size()))
    flip = dict(n_cells=len(P), order_changed=int((np.sign(P.gap_dft) != np.sign(P.gap_add)).sum()),
                near_lower_dft=int((P.gap_dft < 0).sum()), near_lower_additive=int((P.gap_add < 0).sum()),
                note="칸마다 방향별 TS 하나씩만 비교한 전자 에너지 장벽이다. 선택성 비율이 아니다")
    pred = T.side.map(RULE_NA)
    mae = dict(rule=float((T.NA_barrier - pred).abs().mean()), additive=float(T.NA_barrier.abs().mean()))
    st = pd.read_csv(C.RES / "d1x_status.csv", dtype=str, keep_default_na=False)
    st["side"] = st.job_id.map(R.side)
    st["ok"] = st["class"] == "ok"
    done = {k: v.groupby("dipole").ok.agg(["sum", "size"]).to_dict("index") for k, v in st.groupby("side")}
    s = T.groupby("side").NA_barrier.agg(["size", "mean", "median", "std"]).to_dict("index")
    out = dict(spec="docs/specs/D1XV2.md 8", verdict=verdict(main), main=main, by_side=s, v1_reference=ref, channels=chan,
               without_skeleton_D=no_d, same_cell=pair, order=flip, mae_barrier_NA=mae, n_flagged=len(flagged), flagged=flagged,
               ok_by_side_dipole=done, B=B, seed=SEED)
    C.write_atomic(C.RES / "V_na.csv", lambda p: T.to_csv(p, index=False))
    C.write_json(C.RES / "V_verdict.json", out)
    f = lambda r: "없음" if r["D"] is None else f"{r['D']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] (core {r['cores']}개)"  # noqa: E731
    print("새 행 NA:", {k: (int(v["size"]), round(v["mean"], 2)) for k, v in s.items()})
    print("주 판정: 가까운 쪽 - 먼 쪽 =", f(main), "->", out["verdict"], "| v1:", ref["D"], [ref["lo"], ref["hi"]])
    print("채널별(보고만):", {k: f(v) for k, v in chan.items()})
    print("골격 D 제외:", f(no_d), "| 같은 칸 짝:", f(pair), f"n {len(P)}")
    print("장벽 순서가 더하기 예측과 다른 칸:", flip["order_changed"], "/", len(P), "| 규칙 MAE", round(mae["rule"], 2), "더하기 MAE", round(mae["additive"], 2))
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        print("selftest ok", json.dumps(selftest()))
        sys.exit(0)
    sys.exit(run())
