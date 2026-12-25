#!/usr/bin/env python3
"""rc_judge.py - D1XRC (docs/specs/D1XRC.md 6): does the label method give the measured near:far ratio?

    python rc_judge.py selftest   # values known before the run + the gap formula on a pair that is already labelled
    python rc_judge.py run        # after collect.py final: results/RC_verdict.json (registered rule)
    python rc_judge.py extra      # report only: free-energy term, solvent of the experiment, D3 part -> results/RC_extra.json

gap = E_AB(near TS) - E_AB(far TS) in kcal/mol at the label level. Both directions start from the same two reactants, so
their energies cancel. gap < 0: the near side is favoured. Runs in reactot. Exit 3 = STOP.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import x_common as C  # noqa: E402

KCAL, RGAS, T0 = 627.5094740631, 1.987204259e-3, 298.15
CH = ("strain", "inter", "solv", "barrier")
SHIFT = -4.36                      # near - far NA of the new clean rows: ez/results/H1_clean.json, primary_clean
HALF = 2.18                        # half of it
BOUND = 1.74                       # R3: near < 5 % at 298.15 K, RT ln(95/5)
NAME = {"R1": "페닐 아자이드 + 페닐아세틸렌", "R2": "4-나이트로페닐 아자이드 + 4-메틸페닐아세틸렌",
        "R3": "4-클로로벤조나이트릴 옥사이드 + 페닐아세틸렌"}
KNOWN_SUM = {"R1": -0.14, "R2": -0.51, "R3": 3.80}
PAIR = ("TX046385", "TX046386", -1.93)                     # near, far, gap of the stored barriers (v1 / v2 labels)
OK, LOW, HIGH, MID, FAIL = "맞힘", "가까운 쪽을 너무 낮게 봄", "먼 쪽을 너무 낮게 봄", "가름 못 함", "계산 실패"
V_ALL, V_LOW, V_ELSE = "세 반응 모두 맞힘", "가까운 쪽을 너무 낮게 보는 반응이 있음", "정하지 못함"
RULE = {
    "재는 값": "차이 = E(가까운 쪽 전이상태) - E(먼 쪽 전이상태). 라벨과 같은 수준의 전자 에너지(kcal/mol). 음수면 가까운 쪽이 유리하다",
    "실험값": "R1, R2는 실험 비율에서 -RT ln(가까운 쪽 / 먼 쪽), 110 °C. R3은 먼 쪽만 나왔으므로 1.74 이상(가까운 쪽 5 % 미만, 25 °C)으로 놓는다",
    "R1, R2의 판정": "|차이 - 실험값| <= 2.18이면 '맞힘'. 차이가 실험값보다 2.18 넘게 낮으면 '가까운 쪽을 너무 낮게 봄', 넘게 높으면 '먼 쪽을 너무 낮게 봄'. "
                "2.18은 라벨에서 본 가까운 쪽과 먼 쪽의 차이 -4.36(H1_clean.json, primary_clean)의 절반이다",
    "R3의 판정": "차이 >= 1.74면 '맞힘', 차이 <= 0이면 '가까운 쪽을 너무 낮게 봄', 그 사이는 '가름 못 함'",
    "계산 실패": "두 전이상태 가운데 하나라도 ok 라벨이 없거나 flag_short_forming / flag_regio_ambiguous가 붙으면 '계산 실패'. 다른 반응으로 채우지 않는다",
    "전체 결론": "하나라도 '가까운 쪽을 너무 낮게 봄'이면 그 이름 그대로 결론으로 쓴다. 아니고 셋 다 '맞힘'이면 '세 반응 모두 맞힘'. 그 밖은 '정하지 못함'",
    "나이트론": "세 반응에 나이트론이 없다. 어느 결론이 나와도 나이트론 + 알켄은 직접 확인되지 않은 채로 남는다",
    "판정에 쓰지 않는 값": "채널 셋의 차이, 자유 에너지 항, 실험 용매, D3 항은 보고만 한다",
}


def rows():
    return pd.read_csv(HERE / "rows_rc.csv")


def d1_table():
    return pd.read_csv(C.REPO / "analysis" / "espb" / "results" / "P_reactions.csv",
                       usecols=["rxn_id", *CH], float_precision="round_trip").set_index("rxn_id")


def ratio(gap, T):
    """share of the near product in % for a gap in kcal/mol at T"""
    return 100 / (1 + math.exp(gap / (RGAS * T)))


def known():
    """[{reaction, name, T, exp_gap, exp_text, gap_sum, gap_sum_shift, sum_channels}]: everything known before the run.
    (X,H) and (H,H) are the same D1 rows in both directions, so the D1 sum gives gap = E(H,Y) near - E(H,Y) far."""
    D1, out = d1_table(), []
    for r, g in rows().groupby("reaction"):
        n, f = g[g.side == "near"].iloc[0], g[g.side == "far"].iloc[0]
        T = float(n.T_K)
        ch = {c: float(D1.at[n.rxn_HY, c] - D1.at[f.rxn_HY, c]) for c in CH}
        if r == "R3":
            e, text = None, f">= +{BOUND} (가까운 쪽 5 % 미만)"
        else:
            e = -RGAS * T * math.log(float(n.near_pct) / float(n.far_pct))
            text = f"{e:+.2f} ({n.near_pct}:{n.far_pct})"
        out.append(dict(reaction=r, name=NAME[r], near=n.job_id, far=f.job_id, T_K=T, solvent=n.solvent, exp_gap=e, exp_text=text,
                        gap_sum=ch["barrier"], gap_sum_shift=ch["barrier"] + SHIFT, sum_channels=ch, source=n.source))
    return out


def gap_of(near, far):
    return (float(near["e_ab_eh"]) - float(far["e_ab_eh"])) * KCAL


def call(reaction, gap, exp_gap):
    if gap is None:
        return FAIL
    if reaction == "R3":
        return OK if gap >= BOUND else LOW if gap <= 0 else MID
    d = gap - exp_gap
    return OK if abs(d) <= HALF else LOW if d < 0 else HIGH


def overall(calls):
    return V_LOW if LOW in calls else V_ALL if all(c == OK for c in calls) else V_ELSE


def selftest():
    K = known()
    bad = [r["reaction"] for r in K if abs(r["gap_sum"] - KNOWN_SUM[r["reaction"]]) > 0.011]
    lab = {}
    for d in ("results", "v2/results"):
        lab.update({r["job_id"]: r for r in json.loads((HERE.parent / d / "labels_d1x.json").read_text()) if r["job_id"] in PAIR[:2]})
    n, f = lab[PAIR[0]], lab[PAIR[1]]
    g, b = gap_of(n, f), float(n["barrier_kcal"]) - float(f["barrier_kcal"])
    if bad or abs(g - PAIR[2]) > 0.011 or abs(g - b) > 0.05:
        print("STOP: selftest", bad, g, b)
        raise SystemExit(3)
    return dict(reactions=K, labelled_pair=dict(near=PAIR[0], far=PAIR[1], gap=g, gap_barrier=b))


def run():
    K = selftest()["reactions"]
    lab = {r["job_id"]: r for r in json.loads((C.RES / "labels_d1x.json").read_text())}
    ch3 = pd.read_parquet(C.RES / "labels_d1x_3ch.parquet").set_index("job_id")
    st = pd.read_csv(C.RES / "d1x_status.csv", dtype=str, keep_default_na=False).set_index("job_id")
    out = []
    for r in K:
        n, f = lab.get(r["near"]), lab.get(r["far"])
        why = [f"{j}: {st.at[j, 'class'] if j in st.index else 'no status'}" for j, x in ((r["near"], n), (r["far"], f)) if x is None]
        why += [f"{x['job_id']}: {k}" for x in (n, f) if x for k in ("flag_short_forming", "flag_regio_ambiguous") if (x.get("flags") or {}).get(k)]
        gap = None if why else gap_of(n, f)
        rec = {**r, "gap": gap, "call": call(r["reaction"], gap, r["exp_gap"]), "failed": why}
        if gap is not None:
            db = float(n["barrier_kcal"]) - float(f["barrier_kcal"])
            rec.update(near_pct=ratio(gap, r["T_K"]), minus_exp=None if r["exp_gap"] is None else gap - r["exp_gap"],
                       minus_sum=gap - r["gap_sum"], gap_barrier=db, reference_note=None if abs(db - gap) <= 0.05 else "기준 반응물이 두 방향에서 다르다",
                       channels={c: float(ch3.at[r["near"], c] - ch3.at[r["far"], c]) for c in CH},
                       forming_A={s: [float(x["formed_d1"]), float(x["formed_d2"])] for s, x in (("near", n), ("far", f))})
        out.append(rec)
    v = dict(spec="docs/specs/D1XRC.md 6", verdict=overall([r["call"] for r in out]), reactions=out, shift=SHIFT, half=HALF, bound=BOUND, rule=RULE)
    C.write_json(C.RES / "RC_verdict.json", v)
    show(out)
    print("전체 결론:", v["verdict"])
    return 0


def show(out):
    print("| 반응 | DFT 차이 | 실험 | D1 합 | 합 + 라벨 차이 | DFT의 가까운 쪽 % | 판정 |")
    print("|---|---|---|---|---|---|---|")
    for r in out:
        g = r["gap"]
        print(f"| {r['name']} | {'없음' if g is None else f'{g:+.2f}'} | {r['exp_text']} | {r['gap_sum']:+.2f} | {r['gap_sum_shift']:+.2f} | "
              f"{'' if g is None else round(r['near_pct'], 1)} | {r['call']}{'' if not r['failed'] else ' (' + '; '.join(r['failed']) + ')'} |")


def orca(path):
    """(final energy, D3 term, dielectric constant) of a normally terminated ORCA output, else None."""
    t = path.read_text(errors="replace") if path.is_file() else ""
    if "ORCA TERMINATED NORMALLY" not in t:
        return None
    last = lambda rx: (lambda m: float(m[-1]) if m else None)(re.findall(rx, t, re.M))  # noqa: E731
    return dict(e=last(r"^FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)"), d3=last(r"^Dispersion correction\s+(-?\d+\.\d+)"),
                eps=last(r"^\s*Epsilon\s+\.+\s+(\d+\.\d+)"))


def extra():
    """Report only. free energy: autodE's thermal terms of the two TS (B3LYP/def2-SVP, 298.15 K), H and S kept constant up to T."""
    V, out = C.read_json(C.RES / "RC_verdict.json"), []
    for r in V["reactions"]:
        if r["gap"] is None:
            continue
        rec, pair = dict(reaction=r["reaction"], gap=r["gap"], T_K=r["T_K"], solvent=r["solvent"], missing=[]), (r["near"], r["far"])
        ts = [C.XS / "jobs" / j / "ts_result.json" for j in pair]
        try:
            a, b = [C.read_json(p)["ts"] for p in ts]
            dh, dg = [(a[k] - b[k]) * KCAL for k in ("h_cont_eh", "g_cont_eh")]
            rec["gap_free_energy"] = r["gap"] + dh - r["T_K"] / T0 * (dh - dg)
            rec["thermal_298K"] = dg
        except (OSError, KeyError, TypeError) as e:
            rec["missing"].append(f"thermal: {type(e).__name__}")
        s = [orca(C.XWORK / "SOLV" / f"{j}.out") for j in pair]
        if all(s) and all(x["e"] is not None for x in s):
            rec["gap_in_solvent"] = (s[0]["e"] - s[1]["e"]) * KCAL
            rec["epsilon"] = [x["eps"] for x in s]
            if all(x["d3"] is not None for x in s):
                rec["d3_part"] = (s[0]["d3"] - s[1]["d3"]) * KCAL
                rec["gap_without_d3"] = r["gap"] - rec["d3_part"]
        else:
            rec["missing"].append("solvent single point")
        out.append(rec)
    C.write_json(C.RES / "RC_extra.json", dict(note="보고만 한다. 판정에 쓰지 않는다", reactions=out))
    print("| 반응 | DFT 차이 | 실험 온도의 자유 에너지 | 실험 용매 | D3 항의 몫 | D3를 뺀 값 | 빠진 것 |")
    print("|---|---|---|---|---|---|---|")
    f = lambda v: "" if v is None else f"{v:+.2f}"  # noqa: E731
    for r in out:
        print(f"| {NAME[r['reaction']]} | {f(r['gap'])} | " + " | ".join(f(r.get(k)) for k in ("gap_free_energy", "gap_in_solvent", "d3_part", "gap_without_d3"))
              + f" | {', '.join(r['missing'])} |")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        print("selftest ok", json.dumps(selftest(), ensure_ascii=False))
        sys.exit(0)
    sys.exit({"run": run, "extra": extra}[sys.argv[1]]())
