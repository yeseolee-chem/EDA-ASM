#!/usr/bin/env python3
"""monitor.py — D1X Phase M/T status on a compute node (D1 venv): counts, interim verdicts (spec 7-3), STOP file.

    python monitor.py            # writes $X/status/monitor.json (+ .md); exit 0

Spec 7-3 (DECISIONS D-12): D1 aggregate_run --interim writes INTERIM_k.md / INTERIM_state.json with its hits and appends
them to $Q/STOP_PENDING. Only these four rules stop the run: same-reason pipeline >= 3, label gate failures > 2 %,
infra_fail > 5 %, stereo_mismatch > 15 %. D1's ok-ratio rule is reported but never stops (spec: ok ratio is a result).
A hit of the four writes $XS/queue/STOP (new claims stop; running rows finish) and is reported.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

Q = C.XS / "queue"
OUT = C.X / "status"
STOP_PREFIX = ("같은 사유 pipeline", "라벨 게이트 탈락", "infra_fail", "입체 행 stereo_mismatch")
IGNORED_PREFIX = ("구간",)          # D1's interval ok-ratio rule


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(C.XRUN))
    import aggregate_run as AR
    cfg = AR.load_cfg(C.XRUN / "config_run.yaml")
    with open(C.XRUN / "d1x_tasks.csv", newline="") as f:
        tasks = [r["job_id"] for r in csv.DictReader(f)]
    rows = AR.collect(cfg, C.XRUN / "d1x_manifest.csv", Q, deep=False, ledger_dir=C.X / "home01" / "d1_ledger")
    by = {r["job_id"]: r for r in rows}
    sub = [by[j] for j in tasks if j in by]
    cls = Counter(r["class"] for r in sub)
    fin = [r for r in sub if r["class"] in AR.FINAL]
    per_d = {}
    for d in C.DIPOLE_INDEX:
        s = [r for r in sub if r["dipole"] == d]
        f = [r for r in s if r["class"] in AR.FINAL]
        per_d[d] = dict(submitted=len(s), finished=len(f), ok=sum(r["class"] == "ok" for r in f),
                        ok_frac=round(sum(r["class"] == "ok" for r in f) / len(f), 3) if f else None, d1_ok_20=C.D1_OK_20[d])
    hits_now = AR.stop_check(sub)
    stop_hits = [h for h in hits_now if h.startswith(STOP_PREFIX)]
    st_f = C.XRUN / "results" / "INTERIM_state.json"
    interim = json.loads(st_f.read_text()) if st_f.is_file() else []
    interim_stop = [h for e in interim for h in e.get("hits", []) if h.startswith(STOP_PREFIX)]
    wrote_stop = False
    if (stop_hits or interim_stop) and not (Q / "STOP").exists():
        (Q / "STOP").write_text(f"D1X 7-3 중간 점검 STOP ({time.strftime('%F %T')}):\n" + "\n".join(stop_hits or interim_stop) + "\n")
        wrote_stop = True
    core_h = sum(float(r["core_h"] or 0) for r in sub)
    rep = dict(at=time.strftime("%F %T"), n_tasks=len(tasks), classes=dict(cls), finished=len(fin),
               ok=cls.get("ok", 0), per_dipole=per_d, hits_now=hits_now, stop_hits=stop_hits,
               interim=[dict(k=e["k"], threshold=e.get("threshold"), finished=e.get("finished"), hits=e.get("hits")) for e in interim],
               stop_file=(Q / "STOP").read_text() if (Q / "STOP").exists() else None, wrote_stop=wrote_stop,
               stop_pending=(Q / "STOP_PENDING").read_text()[-2000:] if (Q / "STOP_PENDING").exists() else None,
               core_h_rows=round(core_h, 1),
               running=[r["job_id"] for r in sub if r["class"] == "running"],
               failed_reasons=Counter(f"{r['class']}: {r['reason'][:70]}" for r in fin if r["class"] != "ok").most_common(15))
    C.write_json(OUT / "monitor.json", rep)
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
