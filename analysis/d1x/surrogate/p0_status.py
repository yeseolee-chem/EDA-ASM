#!/usr/bin/env python3
"""p0_status.py — D1XS Phase 0 (docs/specs/D1XS.md 4-3, 4-4): row classes of the first submission and T_skipped.csv.

    python p0_status.py        # D1 venv (surrogate/jobs/p0.slurm), PYTHONDONTWRITEBYTECODE=1

4-3  class of every d1x_tasks.csv row exactly as D1XG2 l_x.py L-1: $XRUN aggregate_run.collect(cfg, d1x_manifest.csv, $XQ,
     deep=False, ledger); finished = class in aggregate_run.FINAL. Only the class is used (no label value is read).
     Any unfinished row -> per-dipole table in results/P0_status.json and exit 2 (report and end, no STOP).
4-4  results/T_skipped.csv per dipole: n_d, finished_d, ok_d, t_d (analysis/d1x/results/S_plan.json), ok ratio
     ok_d / finished_d, shortfall max(0, t_d - ok_d) and the D1X.md 5-3 top-up k_d = ceil(shortfall / max(ok ratio, 0.3))
     (0 without a shortfall). D33_values in P0_status.json is the D-33 "값:" text.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent                      # analysis/d1x/surrogate
sys.path.insert(0, str(HERE.parent))
import x_common as C  # noqa: E402

RES = HERE / "results"
XQ = C.XS / "queue"
XL = C.X / "home01" / "d1_ledger"


def main():
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise SystemExit("STOP: set PYTHONDONTWRITEBYTECODE=1 (aggregate_run imports must not write __pycache__ in $XRUN)")
    sys.path.insert(0, str(C.XRUN))
    import aggregate_run as AR
    cfg = AR.load_cfg(C.XRUN / "config_run.yaml")
    with open(C.XRUN / "d1x_tasks.csv", newline="") as f:
        tasks = [r["job_id"] for r in csv.DictReader(f)]
    rows = AR.collect(cfg, C.XRUN / "d1x_manifest.csv", XQ, deep=False, ledger_dir=XL)
    by = {r["job_id"]: r for r in rows}
    miss = [j for j in tasks if j not in by]
    if miss:
        raise SystemExit(f"STOP: {len(miss)} task rows not in aggregate_run.collect: {miss[:10]}")
    sub = [by[j] for j in tasks]
    plan = C.read_json(C.RES / "S_plan.json")
    per, tsk = {}, []
    for d in sorted(C.DIPOLE_INDEX, key=C.DIPOLE_INDEX.get):
        s = [r for r in sub if r["dipole"] == d]
        fin = [r for r in s if r["class"] in AR.FINAL]
        ok = sum(r["class"] == "ok" for r in fin)
        t = int(plan["t_d"][d])
        ratio = ok / len(fin) if fin else 0.0
        short = max(0, t - ok)
        k = math.ceil(short / max(ratio, 0.3)) if short > 0 else 0
        per[d] = dict(submitted=len(s), n_d_plan=int(plan["n_d"][d]), finished=len(fin), ok=ok,
                      open=sorted(r["job_id"] for r in s if r["class"] not in AR.FINAL),
                      classes=dict(Counter(r["class"] for r in s).most_common()))
        tsk.append(dict(dipole=d, n_d=len(s), finished_d=len(fin), ok_d=ok, t_d=t, ok_ratio=round(ratio, 4),
                        shortfall=short, k_d=k))
    open_rows = sorted(r["job_id"] for r in sub if r["class"] not in AR.FINAL)
    rep = dict(spec="docs/specs/D1XS.md 4-3, 4-4", written=time.strftime("%F %T"), host=os.uname().nodename,
               method="aggregate_run.collect(deep=False) on d1x_tasks.csv rows, as D1XG2 l_x.py L-1; class only",
               label_values_read=False, n_tasks=len(sub), n_finished=len(sub) - len(open_rows),
               classes=dict(Counter(r["class"] for r in sub).most_common()), open=open_rows, by_dipole=per,
               pipeline_rows={r["job_id"]: r.get("reason", "") for r in sub if r["class"] == "pipeline"},
               n_d_matches_plan=all(v["submitted"] == v["n_d_plan"] for v in per.values()))
    print(f"tasks {len(sub)} finished {rep['n_finished']} classes {rep['classes']}")
    for d, v in per.items():
        print(f"  {d:17s} submitted {v['submitted']:3d} finished {v['finished']:3d} ok {v['ok']:3d} open {v['open']}")
    if open_rows:
        C.write_json(RES / "P0_status.json", rep)
        print(f"4-3: {len(open_rows)} row(s) still running — report and end (no submission)")
        return 2
    cols = ["dipole", "n_d", "finished_d", "ok_d", "t_d", "ok_ratio", "shortfall", "k_d"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(tsk)
    C.write_atomic(RES / "T_skipped.csv", buf.getvalue())
    rep["T_skipped"] = tsk
    rep["D33_values"] = ", ".join(f"{r['dipole']} {r['ok_d']} / {r['t_d']} ({r['shortfall']}, {r['k_d']})" for r in tsk)
    C.write_json(RES / "P0_status.json", rep)
    print(buf.getvalue(), end="")
    print("D-33 values:", rep["D33_values"])
    print("pipeline rows:", rep["pipeline_rows"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
