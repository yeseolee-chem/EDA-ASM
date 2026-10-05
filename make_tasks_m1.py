#!/usr/bin/env python3
"""SPEC_D1_FIX1 §8 · §9 — 본실험 1단계 작업 목록 tasks_m1.csv 를 tasks.csv 에서 만든다 (번들의 tasks.csv 는 고치지 않는다).

  python make_tasks_m1.py            # tasks_m1.csv 를 쓰고 우선순위별 행 수를 출력
  python make_tasks_m1.py --check    # 쓰지 않고 기존 tasks_m1.csv 가 같은 내용인지만 본다

담는 행: 매니페스트 stage == 1 (2,956행) 중 파일럿에서 돌린 카르보닐 일라이드 2행(T02894, T02935)을 뺀 것.
  (그 2행은 파일럿 결과를 그대로 쓴다 — FIX1 §2. 나머지 파일럿 1단계 행은 목록에 남지만 이미 끝나 있어 다시 계산하지 않는다.)
우선순위 (priority 열; worker 는 파일 순서대로 잡으므로 우선순위 순으로 적는다)
  0  탐침 3행: T02373 · T02565 · T02741
  1  카르보닐 일라이드가 아닌 1단계 행 (2,362행)
  2  카르보닐 일라이드 중 골격 A, Ap, AppE, AppZ, B, Bp, C, Cp (탐침 제외 427행)
  3  카르보닐 일라이드 중 골격 D, Dp, DppC, DppT (파일럿 2행 제외 162행)
우선순위 안에서는 무거운 원자 수가 큰 것부터 (같으면 tasks.csv 순서): 모두 한꺼번에 도는 세대에서 비슷한 크기가
같은 노드에 모여 노드가 가장 느린 반응을 기다리는 시간이 줄고, 가장 오래 걸릴 반응이 가장 먼저 시작한다.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBES = ("T02373", "T02565", "T02741")
PILOT_CY = ("T02894", "T02935")
G2 = {"A", "Ap", "AppE", "AppZ", "B", "Bp", "C", "Cp"}
G3 = {"D", "Dp", "DppC", "DppT"}
EXPECT = {0: 3, 1: 2362, 2: 427, 3: 162}


def build(tasks_path: Path, manifest_path: Path) -> tuple[list[str], list[dict], dict[int, int]]:
    man = {r["job_id"]: r for r in csv.DictReader(open(manifest_path))}
    rd = csv.DictReader(open(tasks_path))
    cols = list(rd.fieldnames or [])
    out: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: []}
    for t in rd:
        m = man[t["job_id"]]
        if m["stage"] != "1" or t["job_id"] in PILOT_CY:
            continue
        if t["job_id"] in PROBES:
            p = 0
        elif m["dipole"] != "carbonyl ylide":
            p = 1
        elif m["skeleton"] in G2:
            p = 2
        elif m["skeleton"] in G3:
            p = 3
        else:
            raise SystemExit(f"{t['job_id']}: 카르보닐 일라이드인데 골격 {m['skeleton']} 이 어느 묶음에도 없다")
        out[p].append(dict(t, priority=str(p)))
    nh = lambda r: int(man[r["job_id"]]["n_heavy"])
    rows = [r for p in sorted(out) for r in sorted(out[p], key=lambda r: -nh(r))]   # sorted 는 안정 정렬 → 같으면 원래 순서
    counts = {p: len(v) for p, v in out.items()}
    return cols, rows, counts


def render(cols: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(HERE / "tasks.csv"))
    ap.add_argument("--manifest", default=str(HERE / "d1_manifest.csv"))
    ap.add_argument("--out", default=str(HERE / "tasks_m1.csv"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--held", default=str(HERE / "tasks_held.csv"), help="§9 보류 판정이 옮긴 행 (있으면 목록에서 뺀다)")
    a = ap.parse_args()
    cols, rows, counts = build(Path(a.tasks), Path(a.manifest))
    held = {t["task_id"] for t in csv.DictReader(open(a.held))} if Path(a.held).is_file() else set()
    if held:                                   # FIX1 §9: 보류한 행은 tasks_held.csv 로 옮겨졌다
        print(f"보류(tasks_held.csv) {len(held)}행은 목록에서 뺀다")
        rows = [r for r in rows if r["task_id"] not in held]
    text = render(cols, rows)
    print("우선순위별 행 수: " + " · ".join(f"{p}: {n:,}" for p, n in sorted(counts.items())) + f" · 합 {len(rows):,}")
    bad = [p for p, n in EXPECT.items() if counts.get(p) != n]
    if bad:
        print(f"⚠ FIX1 §9 의 행 수와 다르다: 우선순위 {bad} (기대 {EXPECT})"); return 1
    if a.check:
        same = Path(a.out).is_file() and Path(a.out).read_text() == text
        print("tasks_m1.csv: " + ("같다" if same else "다르다 또는 없다")); return 0 if same else 1
    tmp = Path(a.out + ".tmp"); tmp.write_text(text); tmp.replace(a.out)
    print(f"썼다: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
