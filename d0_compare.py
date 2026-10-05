#!/usr/bin/env python3
"""d0_compare.py — 파일럿 판정 P2 (SPEC_D1_RUN §8.3).

파일럿의 D0_replay 두 행(C0020, C0105)을 매니페스트의 `d0_*` 기준값과 대조한다.
타깃 9개가 전부 0.1 kcal/mol 안이면 통과.

  python d0_compare.py                          # config 의 scratch 에서 라벨을 찾는다
  python d0_compare.py --jobs-dir /path/jobs
  python d0_compare.py --tol 0.1 --json P2.json

── 이 검사가 왜 중요한가 ─────────────────────────────────────────────
매니페스트의 기준값은 **FRAG 문자열에 SMD(water) 를 넣고** 다시 계산한 값이다.
같은 반응을 FRAG 에 CPCM 만 넣고 돌린 D0 캠페인 결과와 비교하면 이렇게 갈린다
(2026-10-03 실측, b3lyp_eda_bundle/work/labels_all.json 대조):

    항목         기준(SMD)    D0 실측(CPCM)    차이
    d1, d2       같음         같음             0
    disp, cds    같음         같음             0
    barrier      같음         같음             ~1e-4
    elst         -48.31       -36.17          -12.1     ← 약 -12 kcal/mol
    cpcm          -6.23       -12.08           +5.9     ← 부호까지 뒤집힌다
    oi           -49.92       -49.01           -0.9
    pauli_dft     87.73        87.24           +0.5

즉 G1~G3 항등식은 양쪽 다 통과하지만 **채널 값은 다르다**. P2 는 그 차이를 잡는
유일한 수치 검사다. elst 가 +12 쯤 어긋나고 cpcm 의 부호가 반대면, 원인을 찾을 것은
입력 문자열이다 (`method_lines.py`) — 계산이 아니다.
"""
from __future__ import annotations

import argparse, csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 매니페스트 열 → 라벨에서 찾을 이름들 (저장소 assemble.py 의 철자를 모르므로 여러 개 받는다)
TARGETS = [
    ("d0_barrier_kcal", ("barrier", "barrier_kcal", "ea_kcal", "e_act_kcal")),
    ("d0_d1_kcal",      ("d1", "d1_kcal", "strain1_kcal")),
    ("d0_d2_kcal",      ("d2", "d2_kcal", "strain2_kcal")),
    ("d0_elst_dft",     ("elst", "elst_dft", "elst_kcal")),
    ("d0_pauli_dft",    ("pauli_dft", "pauli", "pauli_kcal")),
    ("d0_oi_dft",       ("oi", "oi_dft", "orb", "oi_kcal")),
    ("d0_disp_dft",     ("disp", "disp_dft", "disp_kcal")),
    ("d0_cpcm_dft",     ("cpcm", "cpcm_dft", "cpcm_kcal")),
    ("d0_cds_dft",      ("cds", "cds_dft", "smd_cds", "cds_kcal")),
]


def dig(obj, names: tuple[str, ...]):
    """라벨 dict 에서 이름 후보를 찾는다. 한 겹 아래 (channels/asm/eda) 까지 본다."""
    if not isinstance(obj, dict):
        return None
    for n in names:
        if n in obj and isinstance(obj[n], (int, float)):
            return float(obj[n])
    for sub in ("channels", "asm", "eda", "eda_dft", "values", "kcal"):
        v = obj.get(sub)
        if isinstance(v, dict):
            got = dig(v, names)
            if got is not None:
                return got
    return None


def compare(job: str, man_row: dict, label: dict, tol: float) -> dict:
    rows, worst, missing = [], 0.0, []
    for col, names in TARGETS:
        raw = (man_row.get(col) or "").strip()
        if not raw:
            missing.append(col)
            continue
        ref = float(raw)
        got = dig(label, names)
        if got is None:
            rows.append({"target": col, "ref": ref, "got": None, "diff": None, "ok": False})
            missing.append(f"{col}(라벨에 없음: {'/'.join(names)})")
            continue
        d = got - ref
        worst = max(worst, abs(d))
        rows.append({"target": col, "ref": ref, "got": got, "diff": d, "ok": abs(d) <= tol})
    ok = bool(rows) and all(r["ok"] for r in rows) and not missing
    return {"job_id": job, "ok": ok, "max_abs_diff": worst, "tol": tol,
            "missing": missing, "rows": rows}


def diagnose(res: dict) -> list[str]:
    """어긋난 모양을 보고 원인을 지목한다."""
    out = []
    by = {r["target"]: r for r in res["rows"] if r["diff"] is not None}
    elst = by.get("d0_elst_dft"); cpcm = by.get("d0_cpcm_dft")
    clean = [t for t in ("d0_d1_kcal", "d0_d2_kcal", "d0_disp_dft", "d0_cds_dft")
             if t in by and abs(by[t]["diff"]) <= res["tol"]]
    if elst and abs(elst["diff"]) > 5 and cpcm and cpcm["got"] * cpcm["ref"] < 0:
        out.append("elst 가 크게 어긋나고 cpcm 의 부호가 반대다 → FRAG 문자열에 SMD(water) 가 "
                   "빠졌을 때의 바로 그 모양이다. `python method_lines.py <job 폴더>` 를 먼저 볼 것.")
    if len(clean) == 4 and not res["ok"]:
        out.append("d1·d2·disp·cds 는 맞는다 → 기하와 조각 나누기는 같다. 틀어진 것은 용매 처리뿐이다.")
    if all(abs(r["diff"]) > res["tol"] for r in by.values()):
        out.append("타깃 전부가 어긋난다 → 기하(TS/relaxed)나 조각 배정이 D0 와 다를 수 있다. "
                   "d0_rel1_file / d0_rel2_file / d0_alt_used 를 맞춰 쓰고 있는지 볼 것.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config_run.yaml"))
    ap.add_argument("--manifest", default=str(HERE / "pilot_manifest.csv"))
    ap.add_argument("--jobs-dir", default=None, help="기본값은 config 의 scratch/jobs")
    ap.add_argument("--tol", type=float, default=0.1, help="kcal/mol (스펙 §8.3 P2)")
    ap.add_argument("--json", default=None, help="결과를 쓸 경로")
    a = ap.parse_args()

    jobs = Path(a.jobs_dir) if a.jobs_dir else None
    if jobs is None:
        try:
            import yaml
            jobs = Path(yaml.safe_load(open(a.config))["scratch"]) / "jobs"
        except Exception as e:
            print(f"config 를 못 읽었다 ({e}). --jobs-dir 로 직접 줄 것.", file=sys.stderr)
            return 2

    man = [r for r in csv.DictReader(open(a.manifest)) if r.get("kind") == "D0_replay"]
    if not man:
        print("매니페스트에 D0_replay 행이 없다.", file=sys.stderr)
        return 2

    results, n_ok, n_done = [], 0, 0
    for m in man:
        job = m["job_id"]; jd = jobs / job
        lp = jd / "label.json"
        if not lp.is_file():
            print(f"\n{job}: label.json 이 없다 ({lp}) — 아직 안 끝났거나 탈락했다.")
            results.append({"job_id": job, "ok": False, "missing": ["label.json"], "rows": []})
            continue
        n_done += 1
        res = compare(job, m, json.loads(lp.read_text()), a.tol)
        results.append(res)
        n_ok += res["ok"]

        print(f"\n{job}  (D0 rxn_id {m.get('d0_rxn_id','?')})  "
              f"{'통과' if res['ok'] else '탈락'}   최대 |차이| {res['max_abs_diff']:.4f} kcal/mol")
        print(f"  {'타깃':<18}{'기준(SMD)':>13}{'D1 결과':>13}{'차이':>11}")
        for r in res["rows"]:
            g = f"{r['got']:>13.4f}" if r["got"] is not None else f"{'없음':>13}"
            d = f"{r['diff']:>11.4f}" if r["diff"] is not None else f"{'-':>11}"
            print(f"  {r['target']:<18}{r['ref']:>13.4f}{g}{d}  {'' if r['ok'] else '←'}")
        for line in res["missing"]:
            print(f"  빠짐: {line}")
        for line in diagnose(res):
            print(f"  ! {line}")

    verdict = (n_done == len(man)) and (n_ok == len(man))
    print(f"\n=== P2 {'통과' if verdict else '탈락'} — {n_ok}/{len(man)} 행, 허용 {a.tol} kcal/mol ===")
    if not verdict and n_done < len(man):
        print("    (끝나지 않은 행이 있다. 파일럿이 다 돌고 다시 볼 것.)")

    if a.json:
        Path(a.json).write_text(json.dumps(
            {"gate": "P2", "tol": a.tol, "pass": verdict, "n_ok": n_ok,
             "n_rows": len(man), "results": results}, indent=1, ensure_ascii=False))
        print(f"    썼다: {a.json}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
