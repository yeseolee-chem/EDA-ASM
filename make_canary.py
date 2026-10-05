#!/usr/bin/env python3
"""make_canary.py — 카나리아(시범) 작업 목록. 결정적이다: 같은 입력이면 늘 같은 32건.

파일럿이 재지 못한 범위를 일부러 넣는다.
  - 크기 4구간 (n_heavy ≤14 · 15–19 · 20–24 · 25–30) × 쌍극자 5종 = 20칸에서 각 1건
    (구간 × 쌍극자마다 우선순위가 가장 앞선 것) — 파일럿은 크기 9–18 뿐이었다
  - 구간마다 3건 더: Si 포함 1, 입체 형제(n_siblings ≥ 2) 1, 아직 없는 골격 1 → 모두 32건
  - 파일럿 D1 10행은 뺀다 (진행 중일 수 있고, 이미 재고 있다)
출력: canary_tasks.csv (tasks.csv 와 같은 형식의 부분집합)
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = {"T00019", "T00836", "T00879", "T01165", "T01206", "T01914", "T01916", "T02894", "T02935", "T10385"}
BINS = ((0, 14), (15, 19), (20, 24), (25, 30))
PER_BIN = 4

tasks = list(csv.DictReader(open(HERE / "tasks.csv")))
man = {r["job_id"]: r for r in csv.DictReader(open(HERE / "d1_manifest.csv"))}
fields = list(tasks[0].keys())


def si(j):
    return "Si" in man[j]["mapped_smiles"]


def sib(j):
    v = man[j].get("n_siblings", "")
    return v.isdigit() and int(v) >= 2


DIPOLES = sorted({m["dipole"] for m in man.values()})
EXTRA_PER_BIN = 3
pick = []
for lo, hi in BINS:
    pool = [t for t in tasks if t["job_id"] not in PILOT and lo <= int(man[t["job_id"]]["n_heavy"]) <= hi]
    chosen = []
    for d in DIPOLES:                                  # 구간 × 쌍극자마다 우선순위가 가장 앞선 1건
        t = next((t for t in pool if man[t["job_id"]]["dipole"] == d), None)
        if t:
            chosen.append(t)
    have_skel = {man[t["job_id"]]["skeleton_name"] for t in pick + chosen}
    extra = []
    for want in (si, sib):                             # Si 1건, 형제 1건
        t = next((t for t in pool if want(t["job_id"]) and t not in chosen + extra), None)
        if t:
            extra.append(t)
    for t in pool:                                     # 아직 없는 골격
        if len(extra) >= EXTRA_PER_BIN:
            break
        sk = man[t["job_id"]]["skeleton_name"]
        if sk not in have_skel and t not in chosen + extra:
            extra.append(t); have_skel.add(sk)
    for t in pool:                                     # 그래도 모자라면 우선순위 순
        if len(extra) >= EXTRA_PER_BIN:
            break
        if t not in chosen + extra:
            extra.append(t)
    pick += chosen + extra[:EXTRA_PER_BIN]

pick.sort(key=lambda t: tasks.index(t))           # 우선순위 순서 유지
with open(HERE / "canary_tasks.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(pick)

print(f"canary_tasks.csv: {len(pick)}건 (노드 2개 × 칸 16개로 돌린다)")
print(f"  {'task':7s} {'우선':>4s} {'n_heavy':>7s} {'Si':>3s} {'형제':>4s}  dipole / 골격 / 치환기")
for t in pick:
    m = man[t["job_id"]]
    print(f"  {t['task_id']:7s} {t['priority']:>4s} {m['n_heavy']:>7s} {'Si' if si(t['job_id']) else '':>3s} "
          f"{m['n_siblings']:>4s}  {m['dipole']} / {m['skeleton_name']} / {m['R1']},{m['R2']}")
print(f"  Si {sum(si(t['job_id']) for t in pick)}건 · 형제 {sum(sib(t['job_id']) for t in pick)}건 · "
      f"파일럿 행 {sum(t['job_id'] in PILOT for t in pick)}건 · 쌍극자 {len({man[t['job_id']]['dipole'] for t in pick})}종 · "
      f"골격 {len({man[t['job_id']]['skeleton_name'] for t in pick})}종")
