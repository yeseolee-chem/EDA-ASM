#!/usr/bin/env python3
"""report_x.py — D1XG2 Phase F summary and W report (docs/specs/D1XG2.md 8-9, route X-1). reactot env.

    python report_x.py [--pushed <sha>]   # results/F_summary.json (spec F_report content), results/artifacts.json
                                          # (paths + sha256 of the uncommitted outputs), results/REPORT_D1XG2.md
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l_x as L  # noqa: E402

XG, RES, C = L.XG, L.RES, L.C
DIPS = list(C.DIPOLE_INDEX)
JOBS = dict(L="1148983 (rerun 1149280)", F1_prep="1148987", S="1149030", S_check="1149272 (STOP: checker bug) -> 1149281",
            G="1149310-1149315 (6 x 64 cores, 16 x 4; first try 1149273-74 / 1149282-86 cancelled before start)",
            G_report="1149623", M="1149624", F1="1149031", F1_compare="1149073 / 1149111", F2="1149715")


def rj(p, d=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else d


def git(*a):
    return subprocess.run(["git", "-C", str(L.C.REPO), *a], capture_output=True, text=True).stdout.strip()


def table(head, rows):
    out = ["| " + " | ".join(map(str, head)) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return out


def tokens_listing_sha(d):
    names = sorted(p.name for p in Path(d).glob("*.npz"))
    h = hashlib.sha256()
    for n in names:
        h.update(f"{n} {L.sha(Path(d) / n)}\n".encode())
    return len(names), h.hexdigest()


def f_summary():
    st = list(csv.DictReader(open(RES / "G_status.csv")))
    import pandas as pd
    x = pd.read_parquet(XG / "X182_d1x_g2.parquet", columns=["rxn_id"])
    xok = set(int(r) for r in x.rxn_id)
    q = {int(r["rxn_id"]): r for r in csv.DictReader(open(RES / "fu2_lf" / "Q_manifest.csv"))}
    t = {int(r["rxn_id"]): r for r in csv.DictReader(open(RES / "fu2_lf" / "T_manifest.csv"))}
    use_col = "use" if q and "use" in next(iter(q.values())) else None
    by = {}
    drops = []
    for d in DIPS:
        s = [r for r in st if r["dipole"] == d]
        ok = [int(r["meta_rxn_id"]) for r in s if r["g2_status"] == "ok"]
        by[d] = dict(targets=len(s), g2_ok=len(ok), x182=sum(r in xok for r in ok),
                     q_use=sum(r in q and (use_col is None or str(q[r][use_col]) in ("True", "1")) for r in ok),
                     tokens=sum(r in t for r in ok))
        for r in s:
            rid = int(r["meta_rxn_id"])
            if r["g2_status"] != "ok":
                drops.append(dict(meta_rxn_id=rid, job_id=r["job_id"], dipole=d, stage="G2", reason=r["reason"]))
            elif rid not in xok:
                drops.append(dict(meta_rxn_id=rid, job_id=r["job_id"], dipole=d, stage="X182", reason="not F_ok"))
            elif rid not in t:
                drops.append(dict(meta_rxn_id=rid, job_id=r["job_id"], dipole=d, stage="token", reason="no token"))
    fr, qr, tr, tc = (rj(RES / "F_report.json", {}), rj(RES / "fu2_lf" / "Q_report.json", {}),
                      rj(RES / "fu2_lf" / "T_report.json", {}), rj(RES / "T_lf_check.json", {}))
    rep = dict(spec="docs/specs/D1XG2.md 8 F-2 (route X-1)", written=time.strftime("%F %T"), n_targets=len(st),
               n_g2_ok=sum(r["g2_status"] == "ok" for r in st), n_x182=fr.get("n_feat"), n_q_use=qr.get("n_use"),
               n_q_fail=qr.get("n_qa_fail"), n_tokens=tr.get("n_reactions"), by_dipole=by, dropped=drops,
               drop_stages=dict(Counter(dr["stage"] for dr in drops)), F_stop=fr.get("stop"), Q_stop=qr.get("stop"),
               T_stop=tr.get("stop"), T_lf_check=(tc.get("tokens") or {}).get("checks"),
               pairs_missing_atoms_note="T_report pairs_missing_atoms counts the D1PAIR pair list, which has no D1X "
                                        "reaction: every pair is 'missing' by construction (not a gate)")
    L.write_json(RES / "F_summary.json", rep)
    return rep


def artifacts():
    files = {"X182_d1x_g2.parquet": XG / "X182_d1x_g2.parquet", "labels_lf.json": XG / "labels_lf.json",
             "input_meta_lf.csv": XG / "input_meta_lf.csv", "d1x_g2_manifest.csv": XG / "inputs" / "d1x_g2_manifest.csv",
             "xtb_features_g1_lf.parquet": XG / "F" / "xtb" / "xtb_features_g1_lf.parquet",
             "xtb_features_ext_g1_lf.parquet": XG / "F" / "xtb" / "xtb_features_ext_g1_lf.parquet"}
    out = {k: dict(path=str(p), sha256=L.sha(p)) for k, p in files.items() if p.is_file()}
    n, h = tokens_listing_sha(XG / "fu2" / "tokens")
    out["tokens"] = dict(path=str(XG / "fu2" / "tokens"), n_npz=n, listing_sha256=h,
                         listing_rule="sha256 of '<name> <sha256>\\n' lines, names sorted")
    out["g2lf_final"] = dict(path=str(XG / "g2lf_final"), n_done=sum(1 for _ in (XG / "g2lf_final").glob("*/.done")),
                             n_fail=sum(1 for d in (XG / "g2lf_final").iterdir() if d.is_dir() and any(d.glob(".fail_*"))))
    out["jobs"] = dict(path=str(XG / "jobs"), note="g2_deploy keep_small copies (+ inputs.tar.gz of every .inp)")
    L.write_json(RES / "artifacts.json", out)
    return out


DECISIONS = [
    ("X-1", "G2와 토큰을 D1G2 라벨 경로 대신 D1-G2R 라벨 없는(lf) 경로로 만든다: `analysis/deploy/g2_deploy.py`(autodE 1.4.5, "
            "XTB2 ALPB(water), `finalize_lf`) → `m_x.py`(= `meta_lf`) → `feat_lf` / `tokens_lf`.",
     "모델(pairgnn-share 84e9ce4)의 `T_manifest.csv`가 D1-G2R lf 토큰 목록과 바이트 동일(sha256 f424d12d…, 8,617행 전부 같음)하고, "
     "D1G2 라벨 경로 토큰(`analysis/d1_g2/results/F_tokens_manifest.csv`)과는 다르다. 또 `$G2`(/gpfs/tmp_cpu2/yeseo1ee/d1_g2)는 "
     "2026-11-13 D1-G2R Phase D에서 지워져 지시서의 template·F-1 입력이 없다. lf 경로는 D1X DFT 라벨 파일을 전혀 열지 않는다. "
     "그래서 L-3~L-5(DFT 구조 복사, 에너지를 가린 라벨, 라벨 A_idx)는 필요 없어 하지 않았다."),
    ("X-2", "`$XG/inputs/d1x_g2_manifest.csv` = 대상 행의 `d1x_manifest.csv`를 그대로 쓰되 `kind`만 D1X → D1.",
     "`g2_deploy.check_manifest`가 kind D1만 받는다. D1 pilot 코드는 kind로 D0 행만 가른다. 나머지 열이 같은지 l_x.py가 확인했다."),
    ("X-3", "F / T는 D1-G2R D-5 허용오차(GATE_E_EH 1e-4, TOL_DIP_AU 1e-2)로: `site_g2r`, `f_preflight`를 analysis/d1x/g2로 복사(경로 하나만 수정).",
     "모델 토큰이 이 허용오차로 만들어졌다. 모든 F/T 잡 시작 때 세 인터프리터에서 값을 확인했다(results/F_tol)."),
    ("X-4", "F-1 통과 = sha256 같음, 또는 모든 배열이 같음(정수 정확히, 실수 ≤ 1e-6, D1-G2R T-R 허용치).",
     "5행 중 4행은 sha256까지 같고 1행(1001667)은 glob 한 값이 6.3e-10 달라 파일 sha256이 다르다."),
    ("X-5", "TS template은 `$G2R/ts_templates`(0개 파일)를 복사해 빈 상태로 시작.",
     "D1G2가 쌓은 template은 `$G2`와 함께 지워졌다. autodE가 실행 중 template을 쌓아 끝에 279개가 됐다. D1G2 상태와는 다르다."),
    ("X-6", "F-1 실행의 `T_lf_check` elements / d_in STOP은 해당 없음으로 둔다.",
     "T_report의 원소 목록은 그 실행에 나온 원소로 만들어진다(5행 = H, C, N, O). 토큰 npz는 원자번호 Z만 담고, 9원소 one-hot은 학습 때 "
     "고정 목록으로 만든다. D1X 234행 실행(F-2)에서는 9원소, d_in 29로 통과했다."),
    ("X-7", "G는 64코어 잡 6개(16반응 × 4코어).",
     "사용자 지시 '최대 계산 노드 사용'. cpu2 QOS `cpu2_limit`가 잡당 노드 64코어로 막아 120코어 잡(1149282–86)은 "
     "QOSMaxCpuPerNode로 시작할 수 없어 취소하고 다시 냈다."),
    ("X-8", "대상 = Phase L 재실행 시점(12-17 11:21)의 ok 267행.",
     "사용자 지시 '끝난 것 포함'. 그때 D1X는 346/350행이 끝났고 4행이 계산 중이었다. 남은 행은 이 지시서 범위 밖이며, "
     "끝나면 같은 명령(L → g2_deploy pool → m_x → F/T)으로 이어 붙일 수 있다(모두 이미 끝난 행은 건너뜀)."),
]


def report(pushed=None):
    Lr, S, G, F1p, F1c = (rj(RES / f) for f in ("L_report.json", "S_report.json", "G_report.json", "F1_prep.json",
                                                 "F1_check.json"))
    M, FS, A = rj(RES / "M_report.json"), f_summary(), artifacts()
    tc_tok = (rj(RES / "tokcheck" / "T_lf_check.json", {}).get("tokens") or {})
    o = [f"# REPORT_D1XG2 — D1X 안쪽칸 ok 행의 G2(xTB) 구조와 토큰", "",
         f"작성 {time.strftime('%F %T')} · 지시서 `docs/specs/D1XG2.md` · 브랜치 `d1x` · 경로 X-1(D1-G2R 라벨 없는 경로)", ""]
    o += ["## 1. 실행 요약", ""]
    o += table(["항목", "값"], [
        ["시작 commit", "`34ef1a9b`"], ["W-1 commit", "`ac879dda`"], ["보고서 작성 시 HEAD", f"`{git('rev-parse', '--short', 'HEAD')}`"],
        ["push한 HEAD", f"`{pushed}`" if pushed else "(push 뒤 다시 적음)"],
        ["기간", "2026-12-17 08:20 (Phase 0) – " + time.strftime("%F %H:%M")],
        ["G2 코어시간 (267행, g2_deploy 기록)", f"{G['core_h']['total']} (평균 {G['core_h']['mean']}, 중앙값 {G['core_h']['median']})"],
        ["F / T 코어시간", "234행에 1분 미만(32코어, F 41 s, T 22 s)"],
        ["TS template", f"`$G2R/ts_templates` 0개 복사 → 끝 {G['ts_templates']['n_files']}개 (X-5)"],
        ["pairgnn-share", "`$XG/pairgnn-share` = GitHub clone, 84e9ce4 checkout (클러스터 사본은 9af924b만 있음; upstream_data 동일)"]])
    o += ["", "잡: " + "; ".join(f"{k} {v}" for k, v in JOBS.items()), ""]
    o += ["## 2. 지시서와 다르게 한 것 (모두 추천 옵션)", ""]
    o += table(["#", "결정", "이유"], [[a, b, c] for a, b, c in DECISIONS])
    o += ["", "## 3. 대상", ""]
    o += table(["class (D1X 350행, 12-17 11:21)", "행"], sorted(Lr["classes"].items(), key=lambda kv: -kv[1]))
    o += [""]
    o += table(["쌍극자", "제출", "끝남", "ok = 대상"], [[d, v["submitted"], v["finished"], v["ok"]] for d, v in Lr["by_dipole"].items()])
    o += ["", f"대상 {Lr['n_targets']}행 (`results/targets_g2.csv`, 쌍극자별 π_d 순서). 라벨 값은 읽지 않았다(`label_values_read: false`).", ""]
    o += ["## 4. G2", ""]
    o += table(["쌍극자", "대상", "ok", "실패", "ok 비율", "D1G2 ok 비율"],
               [[d, v["n"], v["ok"], v["fail"], v["ok_frac"], v["d1g2_ok_frac"]] for d, v in G["by_dipole"].items()])
    o += ["", "D1G2 비율은 라벨 순서 맞춤(remap, `.fail_order`)이 있는 D1G2 finalize 기준이다. X-1의 `finalize_lf`는 맞춤이 없어 "
              "remapped는 모두 False이고 순서 실패가 없다. 골격별:", ""]
    o += table(["쌍극자/골격", "대상", "ok", "실패"], [[k, v["n"], v["ok"], v["fail"]] for k, v in G["by_dipole_skeleton"].items()])
    o += ["", "실패 이유:", ""]
    o += table(["이유", "행"], list(G["fail_reasons"].items()))
    o += ["", f"smoke(5행, 쌍극자별 첫 행): ok 4, 실패 1(TX186453 TS 못 찾음). ORCA 입력 {S['n_orca_inputs']}개 모두 `XTB2 ALPB(water)`, "
              f"xtb scan 입력 2개는 DFT 단어 없음. G2 ts.xyz 원소 순서 = D1X DFT ts.xyz 원소 순서(ok 4행, 참고).", ""]
    o += ["## 5. 토큰", ""]
    o += ["**F-1 재현 검사 (D1 5행, X-4)**", ""]
    o += table(["rxn_id", "sha256 = pairgnn-share", "배열 최대 차"],
               [[r["rxn_id"], r["sha_equal_pairgnn"], max((v for v in r["max_abs_diff"].values() if isinstance(v, (int, float))), default=0)]
                for r in F1c["rows"]])
    o += ["", f"판정: {'통과' if not F1c['stop'] else 'STOP'} (sha256 전부 같음 {F1c['all_sha256_equal']}, 1e-6 이내 {F1c['arrays_within_tol']}). "
              f"tokcheck의 `T_lf_check` elements/d_in STOP은 X-6.", ""]
    o += ["**F-2 D1X 토큰**", ""]
    o += table(["쌍극자", "대상", "G2 ok", "X182", "Q use", "토큰"],
               [[d, v["targets"], v["g2_ok"], v["x182"], v["q_use"], v["tokens"]] for d, v in FS["by_dipole"].items()])
    o += ["", f"합계: 대상 {FS['n_targets']}, G2 ok {FS['n_g2_ok']}, X182 {FS['n_x182']}, Q use {FS['n_q_use']} (Q-a 실패 "
              f"{FS['n_q_fail']}), 토큰 {FS['n_tokens']}. 탈락 단계: {FS['drop_stages']}. T_lf_check: {FS['T_lf_check']}.",
          f"label-free 기록(M): {M['n_records']}건, 문제 {M['n_problems']}, 전하 ≠ 0 {M['n_charge_nonzero']}, 14개 DFT 키 NaN 왕복 {M.get('nan_roundtrip_ok')}.",
          f"`T_report.pairs_missing_atoms`는 D1PAIR 쌍 목록 기준이라 D1X에서는 전부 누락으로 나온다(게이트 아님).", ""]
    o += ["## 6. 산출물 (commit하지 않음)", ""]
    o += table(["파일", "경로", "sha256 / 개수"],
               [[k, v["path"], v.get("sha256") or (f"{v.get('n_npz')}개, 목록 {v.get('listing_sha256')}" if "n_npz" in v
                                                   else f"done {v.get('n_done', '')} fail {v.get('n_fail', '')}")]
                for k, v in A.items()])
    o += ["", "## 7. 남은 것", "",
          "- D1X에서 12-17 11:21에 아직 계산 중이던 4행과 실패한 행들은 이 지시서 범위 밖이다. 끝난 ok 행은 같은 명령으로 이어 붙일 수 있다(X-8).",
          "- G2 실패 33행은 토큰이 없다(이유는 4절).", "- 학습·분할·평가는 하지 않았다(지시서 범위 밖).", ""]
    (RES / "REPORT_D1XG2.md").write_text("\n".join(o) + "\n")
    print("\n".join(o))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    pushed = a[1] if a[:1] == ["--pushed"] and len(a) == 2 else None
    sys.exit(report(pushed))
