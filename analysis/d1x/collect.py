#!/usr/bin/env python3
"""collect.py — D1X Phase C (docs/specs/D1X.md 9): labels, status, geometries, 3 channels, split, cycle vertices.

    python collect.py agg      # D1 venv: D1's own aggregate_run.py --final over the D1X queue -> $XWORK/C/agg
    (refs_cr.py run           # reactot: Phase R on $XWORK/C/agg/labels_d1.json)
    python collect.py final    # reactot: results/labels_d1x.json, d1x_status.csv, geometries_d1x.tar.gz,
                               #          labels_d1x_3ch.parquet (+ C-1), split_d1x.csv, cycle_availability.csv, C_report.json
"""
from __future__ import annotations

import csv
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

AGG = C.XWORK / "C" / "agg"
R_LABELS = C.XWORK / "R" / "labels_d1x_cr.json"
Q = C.XS / "queue"
GEO = C.XS / "geometries"
EXTRA = ("kind", "X_R1", "X_R2", "attach_R1", "attach_R2", "d1_cell_XH", "d1_cell_HY", "d1_cell_HH")
LABEL10 = ("d1_kcal", "d2_kcal", "elst_dft", "pauli_dft", "oi_dft", "disp_dft", "cpcm_dft", "cds_dft", "bsse_shift_kcal",
           "barrier_kcal")                                   # gnn3 LABEL_CHANNELS order via D1_TCOL (c_ghost = bsse_shift)
C1_N, C1_TOL = 50, 1e-9
SPLIT_NOTE = "# 평가용(eval) 행은 앞으로 학습·튜닝·모델 선택에 쓰지 않는다. (docs/specs/D1X.md 9-3; 순서 번호만으로 번갈아 배정)"
GEO_FILES = ("ts.xyz", "ref_dipole.xyz", "ref_dipolarophile.xyz", "product.xyz")


def cmd_agg():
    """D1 aggregate_run.py --final, unchanged, on the D1X manifest / queue (classification, gates, §10.3 siblings)."""
    AGG.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(C.XRUN / "aggregate_run.py"), "--final", "--config", str(C.XRUN / "config_run.yaml"),
           "--manifest", str(C.XRUN / "d1x_manifest.csv"), "--queue", str(Q), "--out", str(AGG),
           "--ledger", str(C.X / "home01" / "d1_ledger")]
    env = dict(os.environ, RUN_DIR=str(C.XRUN))
    p = subprocess.run(cmd, cwd=str(C.XRUN), env=env)
    return p.returncode


def c1_check(cr2=None):
    """C-1: the same channel function on 50 random D1 cr2 rows (P_reactions.csv job list, seed SEED) vs P_reactions.csv."""
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(C.REPO / "gnn3"))
    from gnn3.channels import labels_to_channels
    import refs_cr as RC
    if cr2 is None:
        cr2 = json.load(open(RC.dataset_dir() / "labels_d1_cr2.json"))
    P = pd.read_csv(C.REPO / "analysis" / "espb" / "results" / "P_reactions.csv", float_precision="round_trip")
    jobs = random.Random(C.SEED).sample(sorted(P.job_id), C1_N)
    by = {r["job_id"]: r for r in cr2}
    Y = labels_to_channels(np.array([[float(by[j][c]) for c in LABEL10] for j in jobs]))
    Pj = P.set_index("job_id").loc[jobs, ["strain", "inter", "solv", "barrier"]].to_numpy(float)
    return float(np.abs(Y - Pj).max()), jobs


def cmd_c1():
    mx, jobs = c1_check()
    out = dict(gate="C-1", ok=mx <= C1_TOL, max_abs=mx, n=C1_N, seed=C.SEED, jobs=jobs, tol=C1_TOL, when="pre-run check")
    C.write_json(C.RES / "C1_precheck.json", out)
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 3


def submitted():
    with open(C.XRUN / "d1x_tasks.csv", newline="") as f:
        return [r["job_id"] for r in csv.DictReader(f)]


def cmd_final():
    import numpy as np
    import pandas as pd
    t0 = time.time()
    sys.path.insert(0, str(C.REPO / "gnn3"))
    from gnn3.channels import labels_to_channels
    from gnn3.constants import LABEL_CHANNELS
    sys.path.insert(0, str(C.REPO / "analysis" / "d1_pair"))
    import d1pair_common as DP
    assert tuple(DP.D1_TCOL[t] for t in LABEL_CHANNELS) == LABEL10, "label -> column map differs from D1_TCOL"
    import refs_cr as RC
    ds = RC.dataset_dir()

    IM = pd.read_csv(C.RES / "interior_manifest.csv.gz", keep_default_na=False, dtype=str).set_index("job_id")
    sub = submitted()
    plan = C.read_json(C.XWORK / "S" / "plan.json")
    order = pd.read_csv(C.XWORK / "S" / "pi_order.csv.gz", dtype={"order_rank": int}).set_index("job_id")
    topup = C.read_json(C.RES / "T_topup.json") if (C.RES / "T_topup.json").is_file() else []
    batch = {}
    for d, n in plan["n_d"].items():
        for j in order[order.dipole == d].sort_values("order_rank").index[:n]:
            batch[j] = 1
    for e in topup:
        for j in e.get("added", []):
            batch[j] = e["batch"]

    # ---- 9-1 labels (R output) + status
    rows = json.load(open(R_LABELS))
    d1_ids = set(pd.read_csv(ds / "d1_manifest.csv", usecols=["job_id"]).job_id)
    cr2 = json.load(open(ds / "labels_d1_cr2.json"))
    cr2_keys = set(cr2[0])
    out = []
    for r in rows:
        m = IM.loc[r["job_id"]]
        rec = dict(r)
        for k in EXTRA:
            rec[k] = m[k]
        out.append(rec)
    out.sort(key=lambda x: x["job_id"])
    C.write_atomic(C.RES / "labels_d1x.json", json.dumps(out, indent=2, default=float))
    fields_missing = sorted(cr2_keys - set(out[0])) if out else []
    fields_extra = sorted(set(out[0]) - cr2_keys - set(EXTRA)) if out else []
    st = pd.read_csv(AGG / "d1_status.csv", keep_default_na=False, dtype=str)
    st = st[st.job_id.isin(set(sub))].copy()
    st["order_rank"] = [int(order.at[j, "order_rank"]) for j in st.job_id]
    st["batch"] = [batch.get(j, "") for j in st.job_id]
    C.write_atomic(C.RES / "d1x_status.csv", lambda p: st.to_csv(p, index=False))

    # ---- geometries: TS / product of the run, references = the unified ones (Phase R)
    tg = tarfile.open(ds / "geometries.tar.gz")
    members = {m.name: m for m in tg.getmembers()}
    n_geo = 0
    for r in out:
        j, cr = r["job_id"], r["cr"]
        d = GEO / j
        d.mkdir(parents=True, exist_ok=True)
        for f in ("ts.xyz", "product.xyz"):
            src = AGG / "geometries" / j / f
            C.write_atomic(d / f, src.read_text())
        for k, name in ((1, "ref_dipole.xyz"), (2, "ref_dipolarophile.xyz")):
            src = cr.get(f"src{k}")
            if src == "own":
                txt = (AGG / "geometries" / j / name).read_text()
            elif str(cr.get(f"ref{k}_xyz", "")).startswith("cr2_V_refs/"):
                txt = (ds / cr[f"ref{k}_xyz"]).read_text()
            else:
                txt = tg.extractfile(members[cr[f"ref{k}_xyz"]]).read().decode()
            C.write_atomic(d / name, txt)
        n_geo += 1

    def tar_geoms(p):
        with open(p, "wb") as fh:
            import gzip
            with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
                with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as t:
                    for j in sorted(r["job_id"] for r in out):
                        for f in sorted(GEO_FILES):
                            data = (GEO / j / f).read_bytes()
                            ti = tarfile.TarInfo(f"geometries/{j}/{f}")
                            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(data), 0, 0o644, 0, 0, "", ""
                            t.addfile(ti, io.BytesIO(data))
    C.write_atomic(C.RES / "geometries_d1x.tar.gz", tar_geoms)

    # ---- 9-2 three channels + C-1
    c1_max, c1_jobs = c1_check(cr2)
    X3 =labels_to_channels(np.array([[float(r[c]) for c in LABEL10] for r in out])) if out else np.zeros((0, 4))
    # ---- 9-3 split: per dipole, ok rows in pi_d order, alternately eval / train
    T = pd.DataFrame([dict(job_id=r["job_id"], dipole=r["dipole"], order_rank=int(order.at[r["job_id"], "order_rank"])) for r in out])
    T["split"] = ""
    for d, g in T.groupby("dipole"):
        idx = g.sort_values("order_rank").index
        T.loc[idx, "split"] = ["eval" if i % 2 == 0 else "train" for i in range(len(idx))]
    T = T.sort_values(["dipole", "order_rank"])
    C.write_atomic(C.RES / "split_d1x.csv", SPLIT_NOTE + "\n" + T[["job_id", "dipole", "order_rank", "split"]].to_csv(index=False))
    split = dict(zip(T.job_id, T.split))
    tab3 = pd.DataFrame([dict(job_id=r["job_id"], meta_rxn_id=int(IM.at[r["job_id"], "meta_rxn_id"]), dipole=r["dipole"],
                              core=f"{r['dipole']}/{IM.at[r['job_id'], 'skeleton']}", core_code=IM.at[r["job_id"], "core"],
                              X_R1=r["X_R1"], X_R2=r["X_R2"], attach_R1=r["attach_R1"], attach_R2=r["attach_R2"],
                              regio=IM.at[r["job_id"], "regio"], face=IM.at[r["job_id"], "face"],
                              stereo_index=int(IM.at[r["job_id"], "stereo_index"]), strain=x[0], inter=x[1], solv=x[2],
                              barrier=x[3], split=split[r["job_id"]]) for r, x in zip(out, X3)])
    C.write_atomic(C.RES / "labels_d1x_3ch.parquet", lambda p: tab3.to_parquet(p, index=False))
    # ---- 9-4 cycle vertices (cell level, D1 cr2 ok rows)
    ok_cells = Counter(r["cell_id"] for r in cr2)
    cyc = pd.DataFrame([dict(job_id=r["job_id"], dipole=r["dipole"], skeleton=IM.at[r["job_id"], "skeleton"], split=split[r["job_id"]],
                             cell_HH=r["d1_cell_HH"], n_HH=ok_cells.get(r["d1_cell_HH"], 0),
                             cell_XH=r["d1_cell_XH"], n_XH=ok_cells.get(r["d1_cell_XH"], 0),
                             cell_HY=r["d1_cell_HY"], n_HY=ok_cells.get(r["d1_cell_HY"], 0)) for r in out])
    if len(cyc):
        cyc["all4"] = (cyc.n_HH > 0) & (cyc.n_XH > 0) & (cyc.n_HY > 0)
    C.write_atomic(C.RES / "cycle_availability.csv", lambda p: cyc.to_csv(p, index=False))
    # ---- gates
    def gate_ok(v):                      # label.json gates: {name: bool} (s0_check_smoke.py reads them the same way)
        return bool(v.get("pass")) if isinstance(v, dict) else bool(v)
    gates_bad = [r["job_id"] for r in out if not r.get("gates") or not all(gate_ok(v) for v in r["gates"].values())]
    dup = [r["job_id"] for r in out if (r.get("flags") or {}).get("flag_duplicate_sibling")]
    c4_bad = sorted({r["job_id"] for r in out} - set(IM.index)) + sorted({r["job_id"] for r in out} & d1_ids)
    rep = dict(
        n_ok=len(out), n_submitted=len(sub), classes=dict(Counter(st["class"])),
        fields=dict(cr2_n=len(cr2_keys), missing_vs_cr2=fields_missing, extra_vs_cr2=fields_extra, extra_spec=list(EXTRA)),
        gates={"C-1": dict(ok=c1_max <= C1_TOL, max_abs=c1_max, n=C1_N, seed=C.SEED, jobs=c1_jobs, tol=C1_TOL),
               "C-2": dict(ok=not gates_bad and all(c == "ok" for c in st.loc[st.job_id.isin({r['job_id'] for r in out}), "class"]),
                           n_bad=len(gates_bad), bad=gates_bad[:30]),
               "C-3": dict(report_only=True, n_rows_duplicate_sibling=len(dup), rows=dup[:30]),
               "C-4": dict(ok=not c4_bad, bad=c4_bad[:30])},
        split=T.groupby(["dipole", "split"]).size().unstack(fill_value=0).to_dict() if len(T) else {},
        split_by_skeleton=pd.crosstab([tab3.dipole, tab3.core], tab3.split).reset_index().to_dict("records") if len(tab3) else [],
        cycle=dict(all4=float(cyc.all4.mean()) if len(cyc) else None,
                   all4_eval=float(cyc[cyc.split == "eval"].all4.mean()) if len(cyc) else None,
                   all4_train=float(cyc[cyc.split == "train"].all4.mean()) if len(cyc) else None,
                   missing=dict(HH=int((cyc.n_HH == 0).sum()), XH=int((cyc.n_XH == 0).sum()), HY=int((cyc.n_HY == 0).sum())) if len(cyc) else {}),
        n_geometries=n_geo,
        sha256={f: C.sha256(C.RES / f) for f in ("labels_d1x.json", "d1x_status.csv", "geometries_d1x.tar.gz", "labels_d1x_3ch.parquet",
                                                  "split_d1x.csv", "cycle_availability.csv")},
        wall_s=round(time.time() - t0, 1))
    rep["all_pass"] = all(g.get("ok", True) for g in rep["gates"].values())
    C.write_json(C.RES / "C_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("split_by_skeleton",)}, indent=1, default=str))
    return 0 if rep["all_pass"] else 3


if __name__ == "__main__":
    sys.exit({"agg": cmd_agg, "final": cmd_final, "c1": cmd_c1}[sys.argv[1]]())
