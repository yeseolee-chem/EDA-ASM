#!/usr/bin/env python3
"""report.py — D1X Phase W (docs/specs/D1X.md 10): results/RUN_REPORT_D1X.md (Korean, tables, D1 RUN_REPORT order),
results/figures/struct_*.png (RDKit structure drawings of the example reactions) and results/d1x.json (sha256 manifest).

    python report.py [--pushed <sha>]      # reactot (rdkit drawing, pyarrow)
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

FIG = C.RES / "figures"
FINAL = ("ok", "no_ts", "gate_ts", "stereo_mismatch", "ref_fail", "gate_label", "engine_abnormal", "infra_fail", "pipeline")


def rj(name, default=None):
    p = C.RES / name
    return C.read_json(p) if p.is_file() else default


def git(*a):
    return subprocess.run(["git", "-C", str(C.REPO), *a], capture_output=True, text=True).stdout.strip()


def table(head, rows):
    L = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    L += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return L


def q(xs):
    xs = sorted(abs(float(x)) for x in xs)
    if not xs:
        return "–", "–"
    return f"{statistics.median(xs):.2e}", f"{max(xs):.2e}"


def draw_examples(labels, n=3):
    from rdkit import Chem
    from rdkit.Chem import Draw, rdChemReactions
    FIG.mkdir(parents=True, exist_ok=True)
    out = []
    seen = set()
    for r in sorted(labels, key=lambda x: x["job_id"]):
        if r["dipole"] in seen:
            continue
        seen.add(r["dipole"])
        rxn = rdChemReactions.ReactionFromSmarts(r["rxn_smiles"], useSmiles=True)
        img = Draw.ReactionToImage(rxn, subImgSize=(300, 220))
        p = FIG / f"struct_{r['job_id']}.png"
        img.save(p)
        out.append((r, p))
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pushed", default=None)
    a = ap.parse_args()
    S0, N, N5, EXP = rj("S0_start.json", {}), rj("N_report.json", {}), rj("N5_report.json", {}), C.read_json(C.XWORK / "N_explore" / "explore_summary.json")
    K, R, CR, RT = rj("K_report.json", {}), rj("R_report.json", {}), rj("C_report.json", {}), rj("runtree_check.json", {})
    plan = C.read_json(C.XWORK / "S" / "plan.json")
    topup = rj("T_topup.json", [])
    labels = json.load(open(C.RES / "labels_d1x.json")) if (C.RES / "labels_d1x.json").is_file() else []
    st = list(csv.DictReader(open(C.RES / "d1x_status.csv"))) if (C.RES / "d1x_status.csv").is_file() else []
    sub_log = C.XWORK / "M" / "submissions.tsv"
    subs = [l.split("\t") for l in sub_log.read_text().splitlines()] if sub_log.is_file() else []
    jids = sorted({s[5].split(";")[0] for s in subs if len(s) > 5 and s[4] == "0"})
    core_h = sum(float(r["core_h"] or 0) for r in st)
    t_first = subs[0][0] if subs else "–"
    L = ["# RUN_REPORT_D1X — 내부(양쪽 동시 치환) 반응 무작위 표본의 D1 방식 라벨", "",
         f"생성 {time.strftime('%F %T')} · 지시서 `docs/specs/D1X.md` · 브랜치 `d1x`", ""]
    # 1
    L += ["## 1. 실행 요약", ""]
    L += table(["항목", "값"], [
        ["commit (보고서 작성 시 HEAD)", f"`{git('rev-parse', 'HEAD')[:12]}`"],
        ["push한 HEAD", f"`{a.pushed}`" if a.pushed else "(push 뒤 다시 적음)"],
        ["$XRUN 수정", f"경로만 {len(RT.get('edits_applied', {}))}개 파일 + 새 파일 (results/RUN_TREE_DIFF.patch); 고정 블록 바이트 동일 {RT.get('frozen_text_equal')}"],
        ["기간", f"첫 worker 제출 {t_first} – 보고서 {time.strftime('%F %T')}"],
        ["제출 행", f"{len(st)} (첫 제출 {plan['first_submit']}, 보충 {len(st) - plan['first_submit']})"],
        ["SLURM worker 잡", f"{len(jids)}개"],
        ["사용 코어시간 (행별 timing.tsv + sp_coreh 합)", f"{core_h:,.0f}"]])
    # 2
    L += ["", "## 2. 내부 목록 (Phase N)", ""]
    L += table(["항목", "값"], [
        ["cell", f"{N.get('cells', 0):,} (지시서 128,000)"], ["행", f"{N.get('rows', 0):,}"],
        ["N-1 D1 재현", f"{EXP['n1_cells_ok']:,}/{EXP['n_cells']:,} cell, {EXP['n1_rows_ok']:,}/{EXP['n_rows_d1']:,}행"],
        ["N-2 / N-3 / N-4", " / ".join("통과" if v["ok"] else "실패" for v in N.get("gates", {}).values())],
        ["N-5 입체 확인 단위 시험", f"{'통과' if N5.get('ok') else '실패'} ({N5.get('n_rows')}행, {N5.get('n_groups')}묶음)"]])
    L += ["", "쌍극자별 내부 행 수", ""]
    L += table(["쌍극자", "행", "cell"], [[d, f"{N['rows_by_dipole'].get(d, 0):,}", f"{N['cells_by_dipole'].get(d, 0):,}"] for d in C.DIPOLE_INDEX])
    # 3
    L += ["", "## 3. 표본 (Phase S·T)", ""]
    okd = Counter(r["dipole"] for r in st if r["class"] == "ok")
    subd = Counter(r["dipole"] for r in st)
    L += table(["쌍극자", "N_d", "n_d", "t_d", "상한", "보충 회차", "누적 제출", "ok", "부족분"],
               [[d, f"{plan['N_d'][d]:,}", plan["n_d"][d], plan["t_d"][d], plan["cap_d"][d],
                 sum(1 for e in topup if e.get("dipoles", {}).get(d, {}).get("k", 0) > 0), subd[d], okd[d],
                 max(0, plan["t_d"][d] - okd[d])] for d in C.DIPOLE_INDEX])
    ts_p = HERE / "surrogate" / "results" / "T_skipped.csv"     # docs/specs/D1XS.md 7 (D-33)
    if ts_p.is_file():
        ts = list(csv.DictReader(open(ts_p)))
        L += ["", "**D-33: 보충 생략.** 사용자 결정(2026-12-17)으로 Phase T(5-3 보충)를 하지 않았다. 표본은 첫 제출 350행뿐이다. "
                  "아래 k_d는 5-3 규칙이었다면 냈을 보충 행 수다 (`analysis/d1x/surrogate/results/T_skipped.csv`).", ""]
        L += table(["쌍극자", "n_d", "끝남", "ok_d", "t_d", "ok 비율", "부족분", "k_d (내지 않음)"],
                   [[r["dipole"], r["n_d"], r["finished_d"], r["ok_d"], r["t_d"], r["ok_ratio"], r["shortfall"], r["k_d"]]
                    for r in ts])
    # 4
    L += ["", "## 4. 분류", ""]
    c = Counter(r["class"] for r in st)
    L += table(["분류", "건수"], [[k, c.get(k, 0)] for k in FINAL] + [["(진행 중·대기)", sum(v for k, v in c.items() if k not in FINAL)]])
    L += ["", "쌍극자별 ok 비율 (D1 같은 20개 core와 나란히)", ""]
    rows = []
    for d in C.DIPOLE_INDEX:
        f = [r for r in st if r["dipole"] == d and r["class"] in FINAL]
        rows.append([d, len(f), sum(r["class"] == "ok" for r in f), f"{sum(r['class'] == 'ok' for r in f) / len(f):.2f}" if f else "–", C.D1_OK_20[d]])
    L += table(["쌍극자", "끝남", "ok", "ok 비율", "D1 (같은 core)"], rows)
    for name, key in (("골격", "skeleton"), ("부착 (R1/R2)", "attach")):
        cc = Counter((r[key], r["class"] == "ok") for r in st if r["class"] in FINAL)
        ks = sorted({k for k, _ in cc})
        L += ["", f"{name}별", ""] + table([name, "ok", "끝남"], [[k, cc[(k, True)], cc[(k, True)] + cc[(k, False)]] for k in ks])
    # 5
    L += ["", "## 5. 게이트 잔차 (ok 행, |값| kcal/mol)", ""]
    L += table(["항목", "중앙값", "최대"], [[k, *q([x[k] for x in labels if k in x])] for k in
               ("identity_residual_kcal", "bond_reference_residual_kcal", "eda_sum_minus_bond_kcal", "channel_closure_residual_kcal")])
    gl = [r for r in st if r["class"] == "gate_label"]
    L += ["", f"- 라벨 게이트 탈락: {len(gl)}건" + ("".join(f"\n  - {r['job_id']}: {r['reason'][:120]}" for r in gl[:20]))]
    # 6
    L += ["", "## 6. 기준 구조 (Phase R)", ""]
    if R:
        L += table(["항목", "값"], [["조각 중 D1 cr2 key와 일치", f"{R['n_fragments_in_d1']}/{R['n_fragments']} ({R['frac_in_d1']:.1%})"],
                                   ["조각 1 (쌍극자) D1 / own", f"{R['by_frag']['1']['in_d1'] if '1' in R['by_frag'] else R['by_frag'][1]['in_d1']} / {R['by_frag']['1']['own'] if '1' in R['by_frag'] else R['by_frag'][1]['own']}"],
                                   ["조각 2 (쌍극자친화체) D1 / own", f"{R['by_frag']['2']['in_d1'] if '2' in R['by_frag'] else R['by_frag'][2]['in_d1']} / {R['by_frag']['2']['own'] if '2' in R['by_frag'] else R['by_frag'][2]['own']}"],
                                   ["두 조각 모두 D1 key", R["rows_both_in_d1"]],
                                   ["R-5 이 run 기준 − D1 E_min (kcal/mol)", json.dumps(R.get("own_minus_emin_kcal", {}))],
                                   ["R-5 0.5 kcal/mol 넘게 낮은 행", R["n_low"]],
                                   ["R-G1 / R-G2", " / ".join("통과" if v["ok"] else "실패" for v in R["gates"].values())]])
    # 7
    L += ["", "## 7. 평가용·학습용 분할", "", "**평가용(eval) 행은 앞으로 학습·튜닝·모델 선택에 쓰지 않는다.**", ""]
    if CR.get("split_by_skeleton"):
        L += table(["쌍극자", "core", "eval", "train"], [[x["dipole"], x["core"], x.get("eval", 0), x.get("train", 0)] for x in CR["split_by_skeleton"]])
    # 8
    L += ["", "## 8. 순환 꼭짓점 (HH, XH, HY가 D1 cr2 ok로 있는 비율, cell 단위)", ""]
    cy = CR.get("cycle", {})
    L += table(["범위", "네 꼭짓점 모두"], [["전체", f"{cy.get('all4', 0) or 0:.1%}"], ["eval", f"{cy.get('all4_eval', 0) or 0:.1%}"],
                                        ["train", f"{cy.get('all4_train', 0) or 0:.1%}"]])
    L += ["", f"- 빠진 꼭짓점 행 수: {cy.get('missing', {})}"]
    # 9
    L += ["", "## 9. 재실행·중간 점검", ""]
    rt = (C.XRUN / "RETRIES.md").read_text().count("\n  사유:") if (C.XRUN / "RETRIES.md").is_file() else 0
    L += [f"- §9.3 1회 재실행: {rt}건 (`$XRUN/RETRIES.md`)"]
    st_i = C.XRUN / "results" / "INTERIM_state.json"
    for e in (json.loads(st_i.read_text()) if st_i.is_file() else []):
        L.append(f"- 중간 점검 {e['k']} (끝난 {e.get('finished')}행, 문턱 {e.get('threshold')}): " + ("; ".join(e.get("hits") or []) or "해당 없음"))
    L += [f"- K-1 재현: {'통과' if K.get('K-1', {}).get('ok') else '실패/미실시'}; K-2 smoke: {'통과' if K.get('K-2', {}).get('ok') else '실패/미실시'}"]
    # 10
    L += ["", "## 10. 한계", "",
          "- 실패는 무작위가 아닐 수 있다: ok 비율이 쌍극자·골격·치환기 조합에 따라 다르면(4절) ok 행은 내부 전체를 고르게 대표하지 않는다.",
          "- 목표에 못 미친 쌍극자: " + (", ".join(f"{d} {max(0, plan['t_d'][d] - okd[d])}행 부족" for d in C.DIPOLE_INDEX if okd[d] < plan["t_d"][d]) or "없음") + ".",
          "- D1이 거울상 쌍 중 어느 쪽을 `product_smiles`로 적었는지는 DECISIONS D-18의 규칙으로 정했다. 에너지는 거울상끼리 같다."]
    ex = draw_examples(labels) if labels else []
    if ex:
        L += ["", "## 예시 반응 구조식", ""]
        for r, p in ex:
            L += [f"![{r['job_id']}](figures/{p.name})", "", f"`{r['job_id']}` {r['dipole']} · {r['X_R1']}/{r['X_R2']} · barrier {float(r['barrier_kcal']):.2f} kcal/mol", ""]
    C.write_atomic(C.RES / "RUN_REPORT_D1X.md", "\n".join(L) + "\n")
    files = sorted(p for p in C.RES.rglob("*") if p.is_file() and p.name != "d1x.json")
    man = dict(at=time.strftime("%F %T"), head=git("rev-parse", "HEAD"), pushed=a.pushed,
               results={str(p.relative_to(C.RES)): C.sha256(p) for p in files},
               code={str(p.relative_to(C.REPO)): C.sha256(p) for p in sorted(HERE.rglob("*")) if p.is_file() and "results" not in p.parts},
               inputs={"d1_manifest.csv": C.D1_MANIFEST_SHA, "interior_manifest.csv": N.get("sha256", {}).get("interior_manifest.csv")},
               scratch=dict(XRUN=str(C.XRUN), XS=str(C.XS)), versions=dict(rdkit_N=N.get("rdkit"), s0=S0.get("checks", {}).get("1-4", {}).get("versions")),
               slurm_worker_jobs=jids)
    C.write_json(C.RES / "d1x.json", man)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
