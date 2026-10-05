#!/usr/bin/env python3
"""tasks_all.csv — 11,596행 전부를 한 번에 (2026-10-05 사용자 결정: SPEC_D1_FIX1 §8 의 "1단계만"과 §9 의 보류를 덮어쓴다).

  python make_tasks_all.py           # tasks_all.csv 를 쓴다 (rdkit 필요: 원자 수)
  python make_tasks_all.py --check   # 다시 계산하지 않고 형식만 본다 (rdkit 없이): 행 = tasks.csv − 제외, pred_h > 0, 큰 것부터

열: tasks.csv 의 열 + pred_h (행 하나를 KNL 8코어로 돌릴 때의 예상 벽시계, 시간 — 추정, ±50%)
  pred_h = (C − S)/8 + S/8 × (1/6.3 + 0.1)
    C = 0.18 × (원자 수)^1.8      FIX1 §1: 파일럿 성공 7건 맞춤, 행당 점유 코어시간 (8코어, EDA 1코어)
    S = 6.8 × (원자 수/14)^2.07   파일럿 sp 단계 점유 코어시간 (7점 맞춤)
    EDA 8프로세스: KNL 8프로세스 속도 6.3배 (results/HW_REPORT.md), 조각 단독 4개는 EDA 시간의 약 10%
순서: pred_h 큰 것부터 (같으면 tasks.csv 순서) — worker 의 칸들이 가장 오래 걸릴 것부터 잡고(LPT) 남은 시간에 맞는 것만 잡는다.
제외: T02935 (파일럿 잡에서 도는 중 — FIX1 §2, 끝까지 둔다). 끝난 파일럿 행은 목록에 남지만 done 표시로 건너뛴다.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXCLUDE = {"T02935"}


def pred_h(n_atoms: int) -> float:
    c = 0.18 * n_atoms ** 1.8
    s = 6.8 * (n_atoms / 14) ** 2.07
    return (c - s) / 8 + s / 8 * (1 / 6.3 + 0.1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(HERE / "tasks.csv"))
    ap.add_argument("--manifest", default=str(HERE / "d1_manifest.csv"))
    ap.add_argument("--out", default=str(HERE / "tasks_all.csv"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rd = csv.DictReader(open(a.tasks)); cols = list(rd.fieldnames or []); T = [t for t in rd if t["job_id"] not in EXCLUDE]
    if a.check:
        p = Path(a.out)
        if not p.is_file():
            print("tasks_all.csv 없음"); return 1
        R = list(csv.DictReader(open(p)))
        ids_ok = sorted(r["task_id"] for r in R) == sorted(t["task_id"] for t in T)
        pr = [float(r.get("pred_h") or 0) for r in R]
        same = all({k: r[k] for k in cols} == t for r, t in zip(sorted(R, key=lambda r: r["task_id"]), sorted(T, key=lambda t: t["task_id"])))
        ok = ids_ok and same and all(x > 0 for x in pr) and pr == sorted(pr, reverse=True)
        print(f"tasks_all.csv: {len(R):,}행 · " + ("tasks.csv − T02935 와 같고 pred_h 큰 것부터" if ok else "형식이 다르다"))
        return 0 if ok else 1
    from rdkit import Chem
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    out = []
    for i, t in enumerate(T):
        n = Chem.AddHs(Chem.MolFromSmiles(man[t["job_id"]]["product_smiles"])).GetNumAtoms()
        out.append((-round(pred_h(n), 2), i, dict(t, pred_h=f"{pred_h(n):.2f}")))
    out.sort()
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols + ["pred_h"], lineterminator="\n"); w.writeheader(); w.writerows(r for _, _, r in out)
    tmp = Path(a.out + ".tmp"); tmp.write_text(buf.getvalue()); tmp.replace(a.out)
    tot = sum(-p for p, _, _ in out)
    print(f"썼다: {a.out} · {len(out):,}행 · pred_h 합 {tot:,.0f} (KNL 8코어 칸시간) · 최대 {-out[0][0]:.1f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
